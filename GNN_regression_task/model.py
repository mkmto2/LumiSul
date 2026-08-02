import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, GATConv,
                                 global_mean_pool, global_max_pool, global_add_pool,
                                 MessagePassing)
from torch_geometric.utils import degree

from config import config


# ── MLPMessagePassing ────────────────────────────────────────────────────────

class MLPMessagePassing(MessagePassing):
    def __init__(self, node_dim: int, edge_dim: int, output_dim: int,
                 num_layers: int = 2, dropout: float = 0.1,
                 activation: str = 'relu', aggr: str = 'add'):
        super().__init__(aggr=aggr, node_dim=-2)

        self.in_feat_dim   = max(1, int(node_dim))
        self.edge_feat_dim = max(0, int(edge_dim))
        self.out_feat_dim  = max(1, int(output_dim))
        self.num_layers    = max(1, int(num_layers))
        self.dropout       = max(0.0, min(0.9, float(dropout)))

        act_map = {'relu': nn.ReLU(), 'gelu': nn.GELU(), 'leaky_relu': nn.LeakyReLU(0.1)}
        self.activation = act_map.get(activation, nn.ReLU())

        msg_in  = (self.in_feat_dim * 2 + self.edge_feat_dim
                   if self.edge_feat_dim > 0 else self.in_feat_dim * 2)
        
        layers = []
        curr_dim = msg_in
        for i in range(self.num_layers - 1):
            next_dim = max(self.out_feat_dim, curr_dim // 2)
            layers.append(nn.Linear(curr_dim, next_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(p=self.dropout))
            curr_dim = next_dim
        layers.append(nn.Linear(curr_dim, self.out_feat_dim))
        
        self.msg_mlp = nn.Sequential(*layers)

        update_layers = [
            nn.Linear(self.in_feat_dim + self.out_feat_dim, self.out_feat_dim),
            self.activation,
            nn.Dropout(p=self.dropout),
            nn.Linear(self.out_feat_dim, self.out_feat_dim)
        ]
        self.update_mlp = nn.Sequential(*update_layers)

    def forward(self, x, edge_index, edge_attr=None):
        try:
            return self.propagate(edge_index, x=x, edge_attr=edge_attr)
        except Exception as e:
            print(f"Propagate exception: {e}")
            return x

    def message(self, x_i, x_j, edge_attr):
        if edge_attr is not None and self.edge_feat_dim > 0 and edge_attr.numel() > 0:
            if edge_attr.size(0) != x_i.size(0):
                edge_attr = edge_attr.repeat_interleave(x_i.size(0) // edge_attr.size(0), dim=0)
            msg_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:
            msg_input = torch.cat([x_i, x_j], dim=-1)
        return self.msg_mlp(msg_input)

    def update(self, aggr_out, x):
        return self.update_mlp(torch.cat([x, aggr_out], dim=-1))


# ── GlobalAttentionLayer ───────────────────────────────────────────────────

class GlobalAttentionLayer(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.channels  = max(1, int(channels))
        self.num_heads = max(1, int(num_heads))
        self.dropout   = max(0.0, min(0.9, float(dropout)))

        self.q_proj = nn.Linear(self.channels, self.channels)
        self.k_proj = nn.Linear(self.channels, self.channels)
        self.v_proj = nn.Linear(self.channels, self.channels)
        self.out    = nn.Linear(self.channels, self.channels)

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            return x

        num_nodes = x.size(0)
        q = self.q_proj(x).view(num_nodes, self.num_heads, self.channels // self.num_heads)
        k = self.k_proj(x).view(num_nodes, self.num_heads, self.channels // self.num_heads)
        v = self.v_proj(x).view(num_nodes, self.num_heads, self.channels // self.num_heads)

        # Approximate implementation: utilize degree matrix mapping to form localized dense matrices
        deg      = degree(edge_index[0], num_nodes=num_nodes, dtype=x.dtype).view(-1, 1, 1)
        scores   = (q * k) / math.sqrt(self.channels // self.num_heads)
        attn     = F.softmax(scores, dim=-1)
        attn     = F.dropout(attn, p=self.dropout, training=self.training)
        
        out_feat = (attn * v * (deg + 1.0)).view(num_nodes, self.channels)
        return self.out(out_feat)


# ── EnhancedMolecularGNN ───────────────────────────────────────────────────

class EnhancedMolecularGNN(nn.Module):
    def __init__(self, node_feature_dim: int, edge_feature_dim: int,
                 hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.2,
                 gnn_type: str = 'GAT', num_heads: int = 8, activation: str = 'relu',
                 use_batch_norm: bool = True, use_residual: bool = True,
                 use_global_attention: bool = True, use_mlp_message_passing: bool = True,
                 global_attention_layers: int = 2):
        super().__init__()

        self.node_in_dim             = max(1, int(node_feature_dim))
        self.edge_in_dim             = max(0, int(edge_feature_dim))
        self.hidden_dim              = max(8, int(hidden_dim))
        self.num_layers              = max(1, int(num_layers))
        self.dropout                 = max(0.0, min(0.9, float(dropout)))
        self.gnn_type                = gnn_type
        self.num_heads               = max(1, int(num_heads))
        self.use_batch_norm          = bool(use_batch_norm)
        self.use_residual            = bool(use_residual)
        self.use_global_attention    = bool(use_global_attention)
        self.use_mlp_message_passing = bool(use_mlp_message_passing)
        self.ga_layers_count         = max(1, int(global_attention_layers))

        act_map = {
            'relu': nn.ReLU(), 'leaky_relu': nn.LeakyReLU(0.1),
            'elu': nn.ELU(), 'gelu': nn.GELU()
        }
        self.act_fn = act_map.get(activation.lower(), nn.ReLU())

        self.node_embedding = nn.Linear(self.node_in_dim, self.hidden_dim)

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(self.num_layers):
            if self.gnn_type == 'GAT':
                # Ensure hidden_dim is divisible by num_heads
                heads = self.num_heads
                if self.hidden_dim % heads != 0:
                    heads = 1
                conv = GATConv(self.hidden_dim, self.hidden_dim // heads,
                              heads=heads, dropout=self.dropout, concat=True)
            elif self.gnn_type == 'GCN':
                conv = GCNConv(self.hidden_dim, self.hidden_dim)
            else:  # MLP
                conv = GCNConv(self.hidden_dim, self.hidden_dim)

            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(self.hidden_dim))

        if self.use_mlp_message_passing:
            self.mlp_message_layers = nn.ModuleList([
                MLPMessagePassing(self.hidden_dim, self.edge_in_dim, self.hidden_dim,
                                  num_layers=2, dropout=self.dropout, activation=activation)
                for _ in range(max(1, self.num_layers // 2))
            ])

        if self.use_global_attention:
            self.global_attention_layers_list = nn.ModuleList([
                GlobalAttentionLayer(self.hidden_dim, num_heads=self.num_heads, dropout=self.dropout)
                for _ in range(self.ga_layers_count)
            ])
            self.global_att_bns = nn.ModuleList([
                nn.BatchNorm1d(self.hidden_dim) for _ in range(self.ga_layers_count)
            ])

        # Regression MLP Readout Architecture
        self.fc1 = nn.Linear(self.hidden_dim * 3, self.hidden_dim)
        self.bn_fc1 = nn.BatchNorm1d(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim // 2)
        self.bn_fc2 = nn.BatchNorm1d(self.hidden_dim // 2)
        self.fc3 = nn.Linear(self.hidden_dim // 2, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        if x is None or x.numel() == 0:
            raise ValueError("Input node features 'x' cannot be empty")

        x = self.node_embedding(x)
        x = self.act_fn(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # ── 1. GNN Backbone Layers ───────────────────────────────────────
        for i, conv in enumerate(self.convs):
            identity = x if self.use_residual else None
            try:
                if self.gnn_type == 'GAT':
                    x = conv(x, edge_index)
                else:
                    x = conv(x, edge_index)

                if self.use_batch_norm and x.size(0) > 1:
                    x = self.bns[i](x)

                x = self.act_fn(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

                if self.use_residual and identity is not None and identity.shape == x.shape:
                    x = x + identity
            except Exception as e:
                print(f"GNN Layer {i} Error: {e}")

        # ── 2. [Optional] MLP Message Passing Layer ──────────────────
        if self.use_mlp_message_passing and hasattr(self, 'mlp_message_layers'):
            for mlp_layer in self.mlp_message_layers:
                identity = x if self.use_residual else None
                try:
                    x = mlp_layer(x, edge_index, edge_attr)
                    x = self.act_fn(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                    if self.use_residual and identity is not None and identity.shape == x.shape:
                        x = x + identity
                except Exception as e:
                    print(f"MLP Message Passing Error: {e}")

        # ── 3. [Optional] Global Attention Layer ──────────────────────
        if self.use_global_attention and hasattr(self, 'global_attention_layers_list'):
            for i, ga_layer in enumerate(self.global_attention_layers_list):
                identity = x if self.use_residual else None
                try:
                    x = ga_layer(x, edge_index, batch)
                    if self.use_batch_norm and i < len(self.global_att_bns) and x.size(0) > 1:
                        x = self.global_att_bns[i](x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                    if self.use_residual and identity is not None and identity.shape == x.shape:
                        x = x + identity
                except Exception as e:
                    print(f"Global Attention Layer {i} Error: {e}")

        # ── 4. Multi-Pooling Strategy & Readout ──────────────────────────
        graph_features = torch.cat([
            global_mean_pool(x, batch),
            global_max_pool(x, batch),
            global_add_pool(x, batch),
        ], dim=-1)

        x = self.fc1(graph_features)
        if self.use_batch_norm and x.size(0) > 1:
            x = self.bn_fc1(x)
        x = self.act_fn(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.fc2(x)
        if self.use_batch_norm and x.size(0) > 1:
            x = self.bn_fc2(x)
        x = self.act_fn(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        return self.fc3(x).view(-1)