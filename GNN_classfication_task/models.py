
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree


class MLPMessagePassing(MessagePassing):
    """Customizable Multilayer Perceptron (MLP) based Message Passing Layer."""
    def __init__(self, node_dim, edge_dim, output_dim, num_layers=2,
                 dropout=0.1, activation='relu', aggr='add'):
        super(MLPMessagePassing, self).__init__(aggr=aggr, node_dim=-2)

        self.in_feat_dim   = max(1, int(node_dim))
        self.edge_feat_dim = max(0, int(edge_dim))
        self.out_feat_dim  = max(1, int(output_dim))
        self.num_layers    = max(1, int(num_layers))
        self.dropout       = max(0.0, min(0.9, float(dropout)))

        print(f"MLPMessagePassing Initialized: node_dim={self.in_feat_dim}, "
              f"edge_dim={self.edge_feat_dim}, output_dim={self.out_feat_dim}")

        act_map = {'relu': nn.ReLU(), 'gelu': nn.GELU(),
                   'leaky_relu': nn.LeakyReLU(0.1)}
        self.activation = act_map.get(activation, nn.ReLU())

        message_input_dim = (self.in_feat_dim * 2 + self.edge_feat_dim
                             if self.edge_feat_dim > 0 else self.in_feat_dim * 2)
        message_hidden_dim = max(32, self.out_feat_dim)

        message_layers = []
        for i in range(self.num_layers):
            if i == 0:
                message_layers.extend([
                    nn.Linear(message_input_dim, message_hidden_dim),
                    nn.BatchNorm1d(message_hidden_dim),
                    self.activation,
                    nn.Dropout(self.dropout)
                ])
            elif i == self.num_layers - 1:
                message_layers.append(nn.Linear(message_hidden_dim, message_hidden_dim))
            else:
                message_layers.extend([
                    nn.Linear(message_hidden_dim, message_hidden_dim),
                    nn.BatchNorm1d(message_hidden_dim),
                    self.activation,
                    nn.Dropout(self.dropout)
                ])
        self.message_mlp = nn.Sequential(*message_layers)

        update_input_dim = self.in_feat_dim + message_hidden_dim
        update_layers = []
        for i in range(self.num_layers):
            if i == 0:
                update_layers.extend([
                    nn.Linear(update_input_dim, message_hidden_dim),
                    nn.BatchNorm1d(message_hidden_dim),
                    self.activation,
                    nn.Dropout(self.dropout)
                ])
            elif i == self.num_layers - 1:
                update_layers.append(nn.Linear(message_hidden_dim, self.out_feat_dim))
            else:
                update_layers.extend([
                    nn.Linear(message_hidden_dim, message_hidden_dim),
                    nn.BatchNorm1d(message_hidden_dim),
                    self.activation,
                    nn.Dropout(self.dropout)
                ])
        self.update_mlp = nn.Sequential(*update_layers)

        if self.in_feat_dim != self.out_feat_dim:
            self.residual_proj = nn.Linear(self.in_feat_dim, self.out_feat_dim)
        else:
            self.residual_proj = None

    def message(self, x_i, x_j, edge_attr=None):
        try:
            if (edge_attr is not None and edge_attr.numel() > 0
                    and self.edge_feat_dim > 0
                    and edge_attr.dim() >= 1
                    and edge_attr.size(0) == x_i.size(0)
                    and edge_attr.size(-1) == self.edge_feat_dim):
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.unsqueeze(-1)
                message_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
            else:
                message_input = torch.cat([x_i, x_j], dim=-1)
            return self.message_mlp(message_input)
        except Exception as e:
            print(f"Error during message computation: {e}")
            return (x_i + x_j) * 0.5

    def forward(self, x, edge_index, edge_attr=None):
        try:
            if x.size(0) == 0 or edge_index.numel() == 0:
                return self.residual_proj(x) if self.residual_proj else x
            max_idx = edge_index.max().item()
            if max_idx >= x.size(0):
                valid_mask = edge_index.lt(x.size(0)).all(dim=0)
                edge_index = edge_index[:, valid_mask]
                if edge_attr is not None and edge_attr.size(0) > 0:
                    edge_attr = edge_attr[valid_mask]
            if edge_index.numel() == 0:
                return self.residual_proj(x) if self.residual_proj else x
            residual = x
            out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            if out.shape == residual.shape:
                out = out + residual
            return out
        except Exception as e:
            print(f"Error during MLPMessagePassing forward pass: {e}")
            return self.residual_proj(x) if self.residual_proj else x

    def update(self, aggr_out, x):
        try:
            if aggr_out.size(0) != x.size(0):
                return x
            return self.update_mlp(torch.cat([x, aggr_out], dim=-1))
        except Exception as e:
            print(f"Error during update computation: {e}")
            return x


class GlobalGraphAttention(nn.Module):
    """Graph-level Global Self-Attention layer (computed independently per subgraph within a batch)."""
    def __init__(self, node_dim, hidden_dim, num_heads=8, dropout=0.1):
        super(GlobalGraphAttention, self).__init__()

        self.node_dim   = max(1, int(node_dim))
        self.hidden_dim = max(1, int(hidden_dim))
        self.num_heads  = max(1, int(num_heads))
        self.dropout    = max(0.0, min(0.9, float(dropout)))

        while self.hidden_dim % self.num_heads != 0:
            self.num_heads -= 1
            if self.num_heads < 1:
                self.num_heads = 1
                break

        self.head_dim = self.hidden_dim // self.num_heads

        print(f"GlobalGraphAttention Initialized: node_dim={self.node_dim}, "
              f"hidden_dim={self.hidden_dim}, num_heads={self.num_heads}")

        self.query_proj    = nn.Linear(self.node_dim, self.hidden_dim)
        self.key_proj      = nn.Linear(self.node_dim, self.hidden_dim)
        self.value_proj    = nn.Linear(self.node_dim, self.hidden_dim)
        self.output_proj   = nn.Linear(self.hidden_dim, self.node_dim)
        self.layer_norm    = nn.LayerNorm(self.node_dim)
        self.dropout_layer = nn.Dropout(self.dropout)

        self.use_positional_encoding = True
        if self.use_positional_encoding:
            self.pos_encoder = nn.Embedding(1000, self.node_dim)

    def forward(self, x, edge_index, batch):
        try:
            if x.size(0) == 0:
                return x
            batch_size = batch.max().item() + 1
            device = x.device

            if self.use_positional_encoding and edge_index.numel() > 0:
                row, _ = edge_index
                deg = degree(row, x.size(0), dtype=torch.long)
                deg = torch.clamp(deg, 0, 999)
                x_with_pos = x + self.pos_encoder(deg)
            else:
                x_with_pos = x

            residual = x
            q = self.query_proj(x_with_pos).view(-1, self.num_heads, self.head_dim)
            k = self.key_proj(x_with_pos).view(-1, self.num_heads, self.head_dim)
            v = self.value_proj(x_with_pos).view(-1, self.num_heads, self.head_dim)

            outputs = []
            for i in range(batch_size):
                mask = (batch == i)
                if mask.sum() == 0:
                    continue
                q_i = q[mask]; k_i = k[mask]; v_i = v[mask]
                if q_i.size(0) == 0:
                    continue
                att_scores  = torch.einsum('ihd,jhd->ijh', q_i, k_i) / math.sqrt(self.head_dim)
                att_weights = F.softmax(att_scores, dim=1)
                att_weights = self.dropout_layer(att_weights)
                attended    = torch.einsum('ijh,jhd->ihd', att_weights, v_i)
                outputs.append(attended)

            if outputs:
                attended_all = torch.cat(outputs, dim=0).view(-1, self.hidden_dim)
            else:
                attended_all = torch.zeros(x.size(0), self.hidden_dim, device=device)

            output = self.layer_norm(residual + self.dropout_layer(self.output_proj(attended_all)))
            return output

        except Exception as e:
            print(f"GlobalGraphAttention Error: {e}")
            return x


class EnhancedMolecularGNN(nn.Module):
    """Molecular Graph Classification Model: Node Embedding -> GNN Layers -> Global Attention -> Pooling -> Classification Head."""
    def __init__(self, node_feature_dim, edge_feature_dim, hidden_dim, num_layers,
                 dropout=0.2, gnn_type='GAT', num_heads=8, activation='relu',
                 use_batch_norm=True, use_residual=True, use_global_attention=True,
                 use_mlp_message_passing=True, global_attention_layers=2,
                 num_classes=3):
        super(EnhancedMolecularGNN, self).__init__()

        self.node_feature_dim   = max(1, int(node_feature_dim))
        self.edge_feature_dim   = max(0, int(edge_feature_dim))
        self.hidden_dim         = max(16, int(hidden_dim))
        self.num_layers         = max(1, int(num_layers))
        self.dropout            = max(0.0, min(0.9, float(dropout)))
        self.gnn_type           = str(gnn_type)
        self.activation         = str(activation)
        self.use_batch_norm     = bool(use_batch_norm)
        self.use_residual       = bool(use_residual)
        self.use_global_attention      = bool(use_global_attention)
        self.use_mlp_message_passing   = bool(use_mlp_message_passing)
        self.global_attention_layers   = max(1, int(global_attention_layers))
        self.num_classes        = max(2, int(num_classes))

        self.num_heads = max(1, int(num_heads))
        if self.gnn_type == 'GAT':
            while self.hidden_dim % self.num_heads != 0:
                self.num_heads -= 1
                if self.num_heads < 1:
                    self.num_heads = 1
                    break

        print(f"EnhancedMolecularGNN (Classification) Initialized:")
        print(f"  node_feature_dim : {self.node_feature_dim}")
        print(f"  hidden_dim       : {self.hidden_dim}")
        print(f"  num_heads        : {self.num_heads}")
        print(f"  gnn_type         : {self.gnn_type}")
        print(f"  num_classes      : {self.num_classes}")

        act_fn_map = {
            'relu': F.relu, 'leaky_relu': F.leaky_relu,
            'elu': F.elu,   'gelu': F.gelu
        }
        self.act_fn = act_fn_map.get(self.activation, F.relu)

        self.node_embedding = nn.Linear(self.node_feature_dim, self.hidden_dim)
        self.use_edge_features = self.edge_feature_dim > 0
        if self.use_edge_features:
            self.edge_embedding = nn.Linear(self.edge_feature_dim, self.hidden_dim)

        if self.use_batch_norm:
            self.node_bn = nn.BatchNorm1d(self.hidden_dim)
            self.gnn_bns = nn.ModuleList(
                [nn.BatchNorm1d(self.hidden_dim) for _ in range(self.num_layers)])
            if self.use_global_attention:
                self.global_att_bns = nn.ModuleList(
                    [nn.BatchNorm1d(self.hidden_dim)
                     for _ in range(self.global_attention_layers)])

        self.gnn_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            if self.gnn_type == 'GAT':
                head_out_dim = self.hidden_dim // self.num_heads
                self.gnn_layers.append(
                    GATConv(self.hidden_dim, head_out_dim, heads=self.num_heads,
                            dropout=self.dropout, concat=True,
                            edge_dim=self.hidden_dim if self.use_edge_features else None))
            elif self.gnn_type == 'GCN':
                self.gnn_layers.append(GCNConv(self.hidden_dim, self.hidden_dim))
            elif self.gnn_type == 'MLP':
                self.gnn_layers.append(
                    MLPMessagePassing(
                        node_dim=self.hidden_dim,
                        edge_dim=self.hidden_dim if self.use_edge_features else 0,
                        output_dim=self.hidden_dim,
                        num_layers=3, dropout=self.dropout, activation=self.activation))

        if self.use_global_attention:
            global_num_heads = min(self.num_heads, self.hidden_dim)
            while self.hidden_dim % global_num_heads != 0:
                global_num_heads -= 1
                if global_num_heads < 1:
                    global_num_heads = 1
                    break
            self.global_attention_layers_list = nn.ModuleList([
                GlobalGraphAttention(self.hidden_dim, self.hidden_dim,
                                     global_num_heads, self.dropout)
                for _ in range(self.global_attention_layers)
            ])

        if self.use_mlp_message_passing and self.gnn_type != 'MLP':
            self.mlp_message_layers = nn.ModuleList([
                MLPMessagePassing(
                    node_dim=self.hidden_dim,
                    edge_dim=self.hidden_dim if self.use_edge_features else 0,
                    output_dim=self.hidden_dim,
                    num_layers=2, dropout=self.dropout, activation=self.activation)
                for _ in range(2)
            ])

        # ---- Classification Head ----
        graph_feature_dim = self.hidden_dim * 3   # mean + max + add pooling
        classifier_hidden = max(32, self.hidden_dim // 2)
        act_module = nn.ReLU() if self.activation == 'relu' else nn.GELU()

        self.classifier = nn.Sequential(
            nn.Linear(graph_feature_dim, self.hidden_dim * 2),
            nn.BatchNorm1d(self.hidden_dim * 2) if self.use_batch_norm else nn.Identity(),
            act_module,
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim) if self.use_batch_norm else nn.Identity(),
            act_module,
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, classifier_hidden),
            nn.BatchNorm1d(classifier_hidden) if self.use_batch_norm else nn.Identity(),
            act_module,
            nn.Dropout(self.dropout / 2),
            nn.Linear(classifier_hidden, self.num_classes)
        )

    # ----------------------------------------------------------
    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch)

        if x.size(0) == 0:
            return torch.zeros(1, self.num_classes, device=x.device)

        x = self.node_embedding(x)
        if self.use_batch_norm:
            x = self.node_bn(x)
        x = self.act_fn(x)

        if self.use_edge_features and edge_attr.numel() > 0:
            edge_attr = self.edge_embedding(edge_attr)
        else:
            edge_attr = None

        for i, gnn_layer in enumerate(self.gnn_layers):
            identity = x if self.use_residual else None
            try:
                if self.gnn_type == 'GAT' and self.use_edge_features and edge_attr is not None:
                    x = gnn_layer(x, edge_index, edge_attr)
                elif self.gnn_type == 'MLP':
                    x = gnn_layer(x, edge_index, edge_attr)
                else:
                    x = gnn_layer(x, edge_index)
            except Exception as e:
                print(f"Error in GNN Layer {i}: {e}")
                continue

            if self.use_batch_norm and i < len(self.gnn_bns):
                x = self.gnn_bns[i](x)
            x = self.act_fn(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual and identity is not None and identity.shape == x.shape:
                x = x + identity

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
                    print(f"Error in MLP Message Passing: {e}")

        if self.use_global_attention and hasattr(self, 'global_attention_layers_list'):
            for i, ga_layer in enumerate(self.global_attention_layers_list):
                identity = x if self.use_residual else None
                try:
                    x = ga_layer(x, edge_index, batch)
                    if self.use_batch_norm and i < len(self.global_att_bns):
                        x = self.global_att_bns[i](x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                    if self.use_residual and identity is not None and identity.shape == x.shape:
                        x = x + identity
                except Exception as e:
                    print(f"Error in Global Attention Layer {i}: {e}")

        graph_mean     = global_mean_pool(x, batch)
        graph_max      = global_max_pool(x, batch)
        graph_add      = global_add_pool(x, batch)
        graph_features = torch.cat([graph_mean, graph_max, graph_add], dim=1)

        return self.classifier(graph_features)