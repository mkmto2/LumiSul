"""Small directed bond MPNN with separate HOMO and LUMO weighted readouts."""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool


def reverse_bonds(edge_index: torch.Tensor, n_atoms: int) -> torch.Tensor:
    """Match i→j to j→i regardless of the order of bonds or graphs in the batch."""
    src, dst = edge_index
    forward = src * n_atoms + dst
    reverse = dst * n_atoms + src
    order = forward.argsort()
    rev = torch.empty_like(order)
    rev[order] = reverse.argsort()
    if not torch.equal(forward[rev], reverse):
        raise ValueError("D-MPNN requires both directions of every covalent bond.")
    return rev


def incoming_messages(h, dst, n_atoms):
    return h.new_zeros((n_atoms, h.size(1))).index_add_(0, dst, h)


def orbital_pool(x, batch, weights, mean):
    """Pool each orbital within each graph. A missing channel returns that graph's mean."""
    if weights is None:
        return mean, mean
    if weights.shape != (x.shape[0], 2):
        raise ValueError("Expected raw HOMO/LUMO contributions with shape [num_atoms, 2].")
    weights = torch.where(torch.isfinite(weights) & (weights > 0), weights, 0).to(x.dtype)
    mass = global_add_pool(weights, batch, size=mean.size(0))
    normalized = weights / torch.where(mass > 0, mass, 1)[batch]
    # PyG pools the penultimate axis. Flatten both channels to keep atoms on axis 0.
    values = (x[:, None, :] * normalized[:, :, None]).flatten(1)
    pooled = global_add_pool(values, batch, size=mean.size(0)).view(-1, 2, x.size(1))
    pooled = torch.where(mass[:, :, None] > 0, pooled, mean[:, None, :])
    return pooled[:, 0], pooled[:, 1]


class DirectedMPNN(nn.Module):
    """Shared bond updates excluding the reverse edge (Yang et al., 2019)."""

    def __init__(self, node_in_dim, edge_in_dim, out_dim=1, hidden_dim=48, num_layers=3,
                 dropout=0.15, use_orbital_pooling=True, global_in_dim=0):
        super().__init__()
        self.num_layers = num_layers
        self.use_orbital_pooling = use_orbital_pooling
        self.start = nn.Linear(node_in_dim + edge_in_dim, hidden_dim, bias=False)
        self.message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.atom = nn.Linear(node_in_dim + hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.graph_norm = nn.LayerNorm(2 * hidden_dim)
        # Weighted deviations vanish for unavailable orbitals, retaining the base readout.
        self.orbital_projection = (
            nn.Linear(2 * hidden_dim, 2 * hidden_dim, bias=False) if use_orbital_pooling else None
        )
        self.global_encoder = None
        head_dim = 2 * hidden_dim
        if global_in_dim:
            self.global_encoder = nn.Sequential(nn.Linear(global_in_dim, hidden_dim),
                                                nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
            head_dim += hidden_dim
        self.head = nn.Sequential(nn.Linear(head_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                  nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))

    def encode_graph(self, data, *, x=None, edge_attr=None):
        """Return one pooled vector per graph, before global descriptors and the task head."""
        x = data.x if x is None else x
        edge_attr = data.edge_attr if edge_attr is None else edge_attr
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        src, dst = data.edge_index
        rev = reverse_bonds(data.edge_index, x.size(0))
        h0 = self.start(torch.cat([x[src], edge_attr], dim=-1)).relu()
        h = h0
        for _ in range(self.num_layers - 1):
            incoming = incoming_messages(h, dst, x.size(0))
            h = self.dropout((h0 + self.message(incoming[src] - h[rev])).relu())
        incoming = incoming_messages(h, dst, x.size(0))
        atoms = self.atom(torch.cat([x, incoming], dim=-1)).relu()
        mean = global_mean_pool(atoms, batch)
        pooled = torch.cat([mean, global_max_pool(atoms, batch, size=mean.size(0))], dim=-1)
        if self.use_orbital_pooling:
            homo, lumo = orbital_pool(atoms, batch, getattr(data, "orbital_weights", None), mean)
            pooled = pooled + self.orbital_projection(torch.cat([homo - mean, lumo - mean], dim=-1))
        return self.graph_norm(pooled)

    def forward(self, data):
        pooled = self.encode_graph(data)
        if self.global_encoder is not None:
            pooled = torch.cat([pooled, self.global_encoder(data.u)], dim=-1)
        return self.head(pooled).squeeze(-1)
