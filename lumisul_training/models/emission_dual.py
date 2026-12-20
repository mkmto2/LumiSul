"""Two ordered molecular graphs with a shared directed bond encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from .dmpnn import DirectedMPNN


class DualEmissionMPNN(DirectedMPNN):
    """Local electronics and orbital readout on the reactant, symmetric topology delta across reaction.

    The first channels of the two graphs share identical semantics and scaling.
    Both reactant and product are encoded through the same topological channels
    (with local channels zeroed and orbital pooling off) to form an apples-to-apples
    structural delta, injected into the reactant representation via a small LayerScale gate.
    """
    def __init__(self, node_in_dim, edge_in_dim, out_dim, hidden_dim=48, num_layers=3,
                 dropout=.2, global_in_dim=64, use_orbital_pooling=True,
                 reaction_scale_init=.1):
        super().__init__(node_in_dim, edge_in_dim, out_dim, hidden_dim, num_layers,
                         dropout, use_orbital_pooling, global_in_dim)
        self.node_dim = node_in_dim
        self.edge_dim = edge_in_dim
        width = 2 * hidden_dim
        self.reaction = nn.Sequential(
            nn.Linear(3 * width, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, width, bias=False),
        )
        self.reaction_scale = nn.Parameter(torch.full((width,), float(reaction_scale_init)))

    def encode_topology(self, data, node_topo_dim, edge_topo_dim):
        """Encode only the shared topological channels without local electronics or orbital pooling."""
        nx = self.node_dim - node_topo_dim
        ne = self.edge_dim - edge_topo_dim
        x = F.pad(data.x[:, :node_topo_dim], (0, nx)) if nx else data.x[:, :node_topo_dim]
        ea = F.pad(data.edge_attr[:, :edge_topo_dim], (0, ne)) if ne else data.edge_attr[:, :edge_topo_dim]
        prev_orbital = self.use_orbital_pooling
        self.use_orbital_pooling = False
        try:
            return self.encode_graph(data, x=x, edge_attr=ea)
        finally:
            self.use_orbital_pooling = prev_orbital

    def forward(self, pre, post):
        if pre.num_graphs != post.num_graphs:
            raise ValueError("Different numbers of reactants and products")
        n_node_topo, n_edge_topo = post.x.size(1), post.edge_attr.size(1)
        if n_node_topo > self.node_dim or n_edge_topo > self.edge_dim:
            raise ValueError("Incompatible product schema")
        reactant = self.encode_graph(pre)
        pre_topo = self.encode_topology(pre, n_node_topo, n_edge_topo)
        post_topo = self.encode_topology(post, n_node_topo, n_edge_topo)
        delta = post_topo - pre_topo
        update = self.reaction(torch.cat((post_topo, delta, delta.abs()), dim=-1))
        pooled = reactant + self.reaction_scale * update
        if self.global_encoder is not None:
            pooled = torch.cat((pooled, self.global_encoder(pre.u)), dim=-1)
        return self.head(pooled).squeeze(-1)
