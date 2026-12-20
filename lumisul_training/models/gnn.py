"""Modern PyTorch Geometric 3D Molecular Graph Neural Network architectures."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    AttentionalAggregation,
    GATv2Conv,
    GINEConv,
    GraphNorm,
    MessagePassing,
    TransformerConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import to_dense_batch

from lumisul_training.models.dmpnn import DirectedMPNN


def _get_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"Unsupported activation '{name}'.")


class GaussianRBF(nn.Module):
    """Smooth SE(3)-invariant Gaussian radial basis expansion for interatomic distances."""

    def __init__(
        self,
        num_rbf: int = 16,
        cutoff_min: float = 0.0,
        cutoff_max: float = 6.0,
    ):
        super().__init__()
        self.num_rbf = int(num_rbf)
        centers = torch.linspace(float(cutoff_min), float(cutoff_max), self.num_rbf)
        step = (cutoff_max - cutoff_min) / max(1, self.num_rbf - 1)
        gamma = 1.0 / max(1e-6, step * step)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.reshape(-1, 1)
        diff = d - self.centers.unsqueeze(0)
        return torch.exp(-self.gamma * diff * diff)


class NodeNorm(nn.Module):
    """Unified wrapper supporting GraphNorm (batch-aware) and LayerNorm (batch-size-1 safe)."""

    def __init__(self, channels: int, norm_type: str = "graph"):
        super().__init__()
        self.norm_type = norm_type.lower()
        if self.norm_type == "graph":
            self.norm = GraphNorm(channels)
        elif self.norm_type == "layer":
            self.norm = nn.LayerNorm(channels)
        else:
            raise ValueError(f"Unsupported norm_type '{norm_type}'. Must be 'graph' or 'layer'.")

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.norm_type == "graph":
            return self.norm(x, batch)
        return self.norm(x)


class EdgeMPNNConv(MessagePassing):
    """Clean residual edge-conditioned MPNN layer using LayerNorm (safe for any graph/batch size)."""

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        dropout: float = 0.1,
        activation: str = "silu",
        aggr: str = "add",
    ):
        super().__init__(aggr=aggr)
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        act1 = _get_activation(activation)
        act2 = _get_activation(activation)

        msg_in = hidden_dim * 2 + edge_dim
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            act1,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            act2,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.update_mlp(torch.cat([x, torch.zeros_like(x)], dim=-1))
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if self.edge_dim > 0 and edge_attr.numel() > 0:
            inp = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:
            inp = torch.cat([x_i, x_j], dim=-1)
        return self.msg_mlp(inp)

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.update_mlp(torch.cat([x, aggr_out], dim=-1))


class GlobalSelfAttentionBlock(nn.Module):
    """Vectorized per-graph multi-head self-attention with SE(3)-invariant 3D spatial distance bias."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_spatial_bias: bool = True,
        num_spatial_rbf: int = 16,
        spatial_cutoff: float = 10.0,
    ):
        super().__init__()
        heads = max(1, int(num_heads))
        while hidden_dim % heads != 0:
            heads -= 1
        self.hidden_dim = int(hidden_dim)
        self.num_heads = heads
        self.head_dim = self.hidden_dim // heads
        self.scale = float(self.head_dim) ** -0.5
        self.use_spatial_bias = bool(use_spatial_bias)

        self.norm = nn.LayerNorm(self.hidden_dim)
        self.qkv_proj = nn.Linear(self.hidden_dim, self.hidden_dim * 3)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        if self.use_spatial_bias:
            self.spatial_rbf = GaussianRBF(
                num_rbf=num_spatial_rbf,
                cutoff_min=0.0,
                cutoff_max=spatial_cutoff,
            )
            self.spatial_bias_mlp = nn.Sequential(
                nn.Linear(num_spatial_rbf, heads * 2),
                nn.SiLU(),
                nn.Linear(heads * 2, heads),
            )
        else:
            self.spatial_rbf = None
            self.spatial_bias_mlp = None

    def forward(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_norm = self.norm(x)
        dense_x, mask = to_dense_batch(x_norm, batch)  # (B, N_max, D), (B, N_max)
        bsz, n_max, dim = dense_x.shape

        qkv = (
            self.qkv_proj(dense_x)
            .view(bsz, n_max, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N_max, head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N_max, N_max)

        if (
            self.use_spatial_bias
            and self.spatial_rbf is not None
            and self.spatial_bias_mlp is not None
            and pos is not None
        ):
            dense_pos, _ = to_dense_batch(pos, batch)  # (B, N_max, 3)
            # SE(3)-invariant pairwise 3D interatomic distance matrix
            pair_dist = torch.cdist(dense_pos, dense_pos, p=2.0)  # (B, N_max, N_max)
            rbf = self.spatial_rbf(pair_dist.reshape(-1)).view(bsz, n_max, n_max, -1)
            bias = self.spatial_bias_mlp(rbf).permute(0, 3, 1, 2)  # (B, H, N_max, N_max)
            scores = scores + bias

        key_mask = ~mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N_max)
        scores = scores.masked_fill(key_mask, -1e9)
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, v)  # (B, H, N_max, head_dim)
        context = context.transpose(1, 2).contiguous().view(bsz, n_max, dim)
        out = self.out_proj(context)[mask]
        return self.out_dropout(out)


class GraphBlock(nn.Module):
    """Single residual GNN layer supporting GINE, GATv2, TransformerConv, EdgeMPNN, and GraphGPS."""

    def __init__(
        self,
        backbone: str,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        activation: str = "silu",
        norm_type: str = "graph",
        use_spatial_bias: bool = True,
    ):
        super().__init__()
        self.backbone = backbone.lower()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = NodeNorm(hidden_dim, norm_type=norm_type)
        self.norm2 = NodeNorm(hidden_dim, norm_type=norm_type)

        heads = max(1, int(num_heads))
        while hidden_dim % heads != 0:
            heads -= 1
        self.heads = heads

        if self.backbone in ("gine", "gps"):
            gin_nn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                _get_activation(activation),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.local_conv = GINEConv(nn=gin_nn, edge_dim=hidden_dim, train_eps=True)
        elif self.backbone == "gatv2":
            self.local_conv = GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
                edge_dim=hidden_dim,
                residual=False,
            )
        elif self.backbone == "transformer":
            self.local_conv = TransformerConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
                edge_dim=hidden_dim,
                beta=True,
            )
        elif self.backbone == "mpnn":
            self.local_conv = EdgeMPNNConv(
                hidden_dim=hidden_dim,
                edge_dim=hidden_dim,
                dropout=dropout,
                activation=activation,
            )
        else:
            raise ValueError(f"Unsupported GNN backbone '{backbone}'.")

        self.global_attn = (
            GlobalSelfAttentionBlock(
                hidden_dim,
                num_heads=heads,
                dropout=dropout,
                use_spatial_bias=use_spatial_bias,
            )
            if self.backbone == "gps"
            else None
        )

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            _get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x, batch)
        local_out = self.local_conv(h, edge_index, edge_attr)
        local_out = self.dropout(local_out)

        if self.global_attn is not None:
            global_out = self.global_attn(x, batch, pos=pos)
            x = x + local_out + global_out
        else:
            x = x + local_out

        x = x + self.ffn(self.norm2(x, batch))
        return x


class MolecularGraphNet(nn.Module):
    """Unified modern 3D/Hybrid Molecular GNN supporting regression and classification."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        out_dim: int = 1,
        backbone: str = "gine",
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.15,
        activation: str = "silu",
        norm_type: str = "graph",
        readout: str = "mean_max_add",
        num_rbf: int = 16,
        rbf_cutoff: float = 6.0,
        rbf_cutoff_min: float = 0.0,
        use_jk: bool = True,
        use_virtual_node: bool = False,
        global_in_dim: int = 0,
        use_spatial_bias: bool = True,
    ):
        super().__init__()
        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = int(edge_in_dim)
        self.global_in_dim = int(global_in_dim)
        self.out_dim = int(out_dim)
        self.backbone = backbone.lower()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.readout = readout
        self.num_rbf = int(num_rbf)
        self.use_jk = bool(use_jk)
        self.use_spatial_bias = bool(use_spatial_bias)
        # GPS already includes all-to-all global self-attention; virtual node is for local backbones
        self.use_virtual_node = bool(use_virtual_node) and self.backbone != "gps"

        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            _get_activation(activation),
        )

        self.rbf = GaussianRBF(
            num_rbf=self.num_rbf,
            cutoff_min=float(rbf_cutoff_min),
            cutoff_max=float(rbf_cutoff),
        )
        raw_edge_dim = self.edge_in_dim + self.num_rbf
        self.edge_encoder = nn.Sequential(
            nn.Linear(raw_edge_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            _get_activation(activation),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        self.layers = nn.ModuleList(
            [
                GraphBlock(
                    backbone=self.backbone,
                    hidden_dim=self.hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    activation=activation,
                    norm_type=norm_type,
                    use_spatial_bias=self.use_spatial_bias,
                )
                for _ in range(self.num_layers)
            ]
        )

        if self.use_virtual_node:
            self.vn_emb = nn.Parameter(torch.zeros(1, self.hidden_dim))
            self.vn_mlps = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.hidden_dim, self.hidden_dim),
                        nn.LayerNorm(self.hidden_dim),
                        _get_activation(activation),
                        nn.Dropout(dropout),
                        nn.Linear(self.hidden_dim, self.hidden_dim),
                        nn.LayerNorm(self.hidden_dim),
                    )
                    for _ in range(max(0, self.num_layers - 1))
                ]
            )
        else:
            self.vn_emb = None
            self.vn_mlps = None

        if self.use_jk:
            # Learnable softmax layer aggregation across [h_0, h_1, ..., h_L]
            self.jk_weights = nn.Parameter(torch.zeros(self.num_layers + 1))
        else:
            self.jk_weights = None

        self.final_norm = NodeNorm(self.hidden_dim, norm_type=norm_type)

        if self.readout == "mean_max_add":
            pooled_dim = self.hidden_dim * 3
            self.att_pool = None
            self.pool_norms = nn.ModuleList(
                [nn.LayerNorm(self.hidden_dim) for _ in range(3)]
            )
        elif self.readout == "mean_max":
            pooled_dim = self.hidden_dim * 2
            self.att_pool = None
            self.pool_norms = nn.ModuleList(
                [nn.LayerNorm(self.hidden_dim) for _ in range(2)]
            )
        elif self.readout == "attention":
            pooled_dim = self.hidden_dim * 2
            self.att_pool = AttentionalAggregation(
                gate_nn=nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                    _get_activation(activation),
                    nn.Linear(self.hidden_dim // 2, 1),
                )
            )
            self.pool_norms = nn.ModuleList(
                [nn.LayerNorm(self.hidden_dim) for _ in range(2)]
            )
        else:
            raise ValueError(
                f"Unsupported readout '{self.readout}'. Choose 'mean_max_add', 'mean_max', or 'attention'."
            )

        if self.global_in_dim > 0:
            self.global_hidden = max(32, self.hidden_dim // 2)
            self.global_encoder = nn.Sequential(
                nn.Linear(self.global_in_dim, self.global_hidden),
                nn.LayerNorm(self.global_hidden),
                _get_activation(activation),
                nn.Dropout(dropout),
                nn.Linear(self.global_hidden, self.global_hidden),
                nn.LayerNorm(self.global_hidden),
                _get_activation(activation),
            )
            head_in_dim = pooled_dim + self.global_hidden
        else:
            self.global_hidden = 0
            self.global_encoder = None
            head_in_dim = pooled_dim

        head_hidden = max(32, self.hidden_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            _get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            _get_activation(activation),
            nn.Dropout(dropout * 0.5),
            nn.Linear(head_hidden, self.out_dim),
        )

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        edge_attr = getattr(data, "edge_attr", None)
        edge_dist = getattr(data, "edge_dist", None)
        pos = getattr(data, "pos", None)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = self.node_encoder(x)

        num_edges = edge_index.size(1)
        if num_edges > 0:
            if edge_dist is None or edge_dist.numel() == 0:
                rbf_feat = torch.zeros(num_edges, self.num_rbf, device=x.device, dtype=x.dtype)
            else:
                rbf_feat = self.rbf(edge_dist)
            if self.edge_in_dim > 0 and edge_attr is not None and edge_attr.numel() > 0:
                e_in = torch.cat([edge_attr, rbf_feat], dim=-1)
            else:
                e_in = rbf_feat
            e = self.edge_encoder(e_in)
        else:
            e = torch.zeros(0, self.hidden_dim, device=x.device, dtype=x.dtype)

        layer_outputs: list[torch.Tensor] = [h]
        vn: torch.Tensor | None = None
        if self.use_virtual_node and self.vn_emb is not None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            vn = self.vn_emb.expand(num_graphs, -1)

        for layer_idx, layer in enumerate(self.layers):
            if vn is not None:
                h = h + vn[batch]
            h = layer(h, edge_index, e, batch, pos=pos)
            layer_outputs.append(h)
            if (
                vn is not None
                and self.vn_mlps is not None
                and layer_idx < len(self.vn_mlps)
            ):
                vn = vn + self.vn_mlps[layer_idx](global_mean_pool(h, batch) + vn)

        if self.use_jk and self.jk_weights is not None and len(layer_outputs) > 1:
            weights = F.softmax(self.jk_weights, dim=0)
            stacked = torch.stack(layer_outputs, dim=0)  # (L+1, N, D)
            h = (stacked * weights.view(-1, 1, 1)).sum(dim=0)

        h = self.final_norm(h, batch)

        if self.readout == "mean_max_add":
            g = torch.cat(
                [
                    self.pool_norms[0](global_mean_pool(h, batch)),
                    self.pool_norms[1](global_max_pool(h, batch)),
                    self.pool_norms[2](global_add_pool(h, batch)),
                ],
                dim=-1,
            )
        elif self.readout == "mean_max":
            g = torch.cat(
                [
                    self.pool_norms[0](global_mean_pool(h, batch)),
                    self.pool_norms[1](global_max_pool(h, batch)),
                ],
                dim=-1,
            )
        else:
            assert self.att_pool is not None
            g = torch.cat(
                [
                    self.pool_norms[0](self.att_pool(h, batch)),
                    self.pool_norms[1](global_mean_pool(h, batch)),
                ],
                dim=-1,
            )

        if self.global_encoder is not None:
            u = getattr(data, "u", None)
            if u is not None and u.numel() > 0:
                u_2d = u.to(device=g.device, dtype=g.dtype).reshape(
                    g.size(0), self.global_in_dim
                )
                g_glob = self.global_encoder(u_2d)
            else:
                g_glob = torch.zeros(
                    g.size(0), self.global_hidden, device=g.device, dtype=g.dtype
                )
            g = torch.cat([g, g_glob], dim=-1)

        out = self.head(g)
        if self.out_dim == 1:
            return out.squeeze(-1)
        return out


def suggest_gnn_params(
    trial,
    allowed_backbones: list[str],
    n_train: int,
    use_virtual_node: bool = False,
    use_orbital_pooling: bool = True,
    dmpnn_search: str = "compact",
) -> dict[str, Any]:
    """Sample hyperparameters for ``MolecularGraphNet`` with a focused, sample-efficient search space."""
    batch_choices = [b for b in (16, 32, 64) if b <= max(16, n_train // 3)] or [
        min(16, max(4, n_train))
    ]
    backbone = trial.suggest_categorical("backbone", allowed_backbones)
    if backbone == "dmpnn":
        expanded = dmpnn_search == "expanded"
        widths = [32, 48, 64, 96, 128] if expanded else [32, 48, 64]
        if expanded:
            # Use the same batch choices on every fold, including folds with <96 rows.
            batch_choices = [8, 16, 32]
        dropout_bounds = (0.05, 0.35) if expanded else (0.10, 0.25)
        lr_bounds = (1e-4, 3e-3) if expanded else (4e-4, 2e-3)
        decay_bounds = (1e-6, 1e-2) if expanded else (1e-4, 5e-3)
        return {
            "backbone": backbone,
            "hidden_dim": trial.suggest_categorical("hidden_dim", widths),
            "num_layers": trial.suggest_int("num_layers", 2, 5 if expanded else 3),
            "dropout": trial.suggest_float("dropout", *dropout_bounds),
            "batch_size": trial.suggest_categorical("batch_size", batch_choices),
            "learning_rate": trial.suggest_float("learning_rate", *lr_bounds, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *decay_bounds, log=True),
            "use_orbital_pooling": use_orbital_pooling,
            "readout": "mean_max_orbital" if use_orbital_pooling else "mean_max",
        }
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 192, 256])

    params: dict[str, Any] = {
        "backbone": backbone,
        "hidden_dim": hidden_dim,
        "num_layers": trial.suggest_int("num_layers", 2, 5),
        "dropout": trial.suggest_float("dropout", 0.05, 0.40),
        "activation": "silu",
        "norm_type": trial.suggest_categorical("norm_type", ["graph", "layer"]),
        "readout": trial.suggest_categorical("readout", ["mean_max_add", "mean_max", "attention"]),
        "use_jk": True,
        "use_virtual_node": bool(use_virtual_node),
        "batch_size": trial.suggest_categorical("batch_size", batch_choices),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }

    if backbone in ("gatv2", "transformer", "gps"):
        head_choices = [h for h in (2, 4, 8) if hidden_dim % h == 0] or [1]
        params["num_heads"] = trial.suggest_categorical("num_heads", head_choices)
    else:
        params["num_heads"] = 4

    return params


def build_gnn_from_params(
    node_in_dim: int,
    edge_in_dim: int,
    out_dim: int,
    params: dict[str, Any],
    num_rbf: int = 16,
    rbf_cutoff: float = 6.0,
    rbf_cutoff_min: float = 0.0,
    global_in_dim: int = 0,
    use_spatial_bias: bool = True,
) -> MolecularGraphNet | DirectedMPNN:
    if params["backbone"] == "dmpnn":
        return DirectedMPNN(
            node_in_dim, edge_in_dim, out_dim, hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]), dropout=float(params["dropout"]),
            use_orbital_pooling=bool(params["use_orbital_pooling"]), global_in_dim=global_in_dim,
        )
    return MolecularGraphNet(
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        out_dim=out_dim,
        backbone=params["backbone"],
        hidden_dim=int(params["hidden_dim"]),
        num_layers=int(params["num_layers"]),
        num_heads=int(params.get("num_heads", 4)),
        dropout=float(params["dropout"]),
        activation=params.get("activation", "silu"),
        norm_type=params["norm_type"],
        readout=params["readout"],
        num_rbf=num_rbf,
        rbf_cutoff=rbf_cutoff,
        rbf_cutoff_min=rbf_cutoff_min,
        use_jk=bool(params.get("use_jk", True)),
        use_virtual_node=bool(params.get("use_virtual_node", False)),
        global_in_dim=int(global_in_dim),
        use_spatial_bias=bool(use_spatial_bias),
    )
