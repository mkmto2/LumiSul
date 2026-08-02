"""
predictor.py
------------
模型重建与推理核心逻辑。

公开函数：
  - build_model(model_config, node_feature_dim, edge_feature_dim,
                num_classes, device)
      从 checkpoint 的 model_config 字典重建 EnhancedMolecularGNNClassifier。
      模型类在本模块内自包含定义，不依赖训练脚本。

  - predict_single_fold(model, molecule_list, scalers, device,
                        batch_size, predict_config)
      用单折模型对所有分子推理，返回 (n_mols, n_classes) 的 softmax 概率矩阵。

  - run_ensemble(fold_models_ckpt, model_config, node_feature_dim,
                 edge_feature_dim, num_classes, molecule_list,
                 device, batch_size, predict_config)
      遍历全部 N 折模型，各自推理后对概率取算术平均，
      并计算折间预测一致率（不确定性估计）。
      返回 (mean_probs, pred_cls, pred_agreement)。

  - run_single(fold_models_ckpt, fold_index, model_config, node_feature_dim,
               edge_feature_dim, num_classes, molecule_list,
               device, batch_size, predict_config)
      只使用某一折模型推理。
      返回 (mean_probs, pred_cls, pred_agreement)，其中 pred_agreement 全为 1.0。

模型架构说明
------------
本模块内嵌 MLPMessagePassing / GlobalGraphAttention /
EnhancedMolecularGNNClassifier 三个类，与 gnn_cls_project 训练版本保持一致，
以实现推理脚本与训练脚本的完全解耦（无需 sys.path 或 import 训练脚本）。
若训练侧架构有改动，请同步更新本模块中的对应类定义。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from torch_geometric.nn import (GCNConv, GATConv,
                                 global_mean_pool, global_max_pool, global_add_pool,
                                 MessagePassing)
from torch_geometric.utils import degree

from loader import molecule_to_pyg


# ════════════════════════════════════════════════════════════════════════
# 内嵌模型架构（与训练侧保持同步）
# ════════════════════════════════════════════════════════════════════════

class MLPMessagePassing(MessagePassing):
    """基于 MLP 的消息传递层（含残差连接）。"""

    def __init__(self, node_dim, edge_dim, output_dim,
                 num_layers=2, dropout=0.1, activation='relu', aggr='add'):
        super().__init__(aggr=aggr, node_dim=-2)

        self.in_feat_dim   = max(1, int(node_dim))
        self.edge_feat_dim = max(0, int(edge_dim))
        self.out_feat_dim  = max(1, int(output_dim))
        self.num_layers    = max(1, int(num_layers))
        self.dropout       = max(0.0, min(0.9, float(dropout)))

        act_map = {'relu': nn.ReLU(), 'gelu': nn.GELU(),
                   'leaky_relu': nn.LeakyReLU(0.1)}
        self.activation = act_map.get(activation, nn.ReLU())

        msg_in  = (self.in_feat_dim * 2 + self.edge_feat_dim
                   if self.edge_feat_dim > 0 else self.in_feat_dim * 2)
        msg_hid = max(32, self.out_feat_dim)

        msg_layers = []
        for i in range(self.num_layers):
            in_d  = msg_in  if i == 0 else msg_hid
            out_d = msg_hid
            if i == self.num_layers - 1:
                msg_layers.append(nn.Linear(in_d, out_d))
            else:
                msg_layers += [nn.Linear(in_d, out_d), nn.BatchNorm1d(out_d),
                               self.activation, nn.Dropout(self.dropout)]
        self.message_mlp = nn.Sequential(*msg_layers)

        self.update_mlp = nn.Sequential(
            nn.Linear(self.in_feat_dim + msg_hid, self.out_feat_dim),
            nn.BatchNorm1d(self.out_feat_dim),
            self.activation,
        )

        self.residual_proj = (nn.Linear(self.in_feat_dim, self.out_feat_dim)
                              if self.in_feat_dim != self.out_feat_dim else None)

    def message(self, x_i, x_j, edge_attr=None):
        try:
            if (edge_attr is not None and edge_attr.numel() > 0
                    and self.edge_feat_dim > 0):
                if edge_attr.dim() == 1:
                    edge_attr = edge_attr.unsqueeze(-1)
                if (edge_attr.size(0) == x_i.size(0)
                        and edge_attr.size(-1) == self.edge_feat_dim):
                    return self.message_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1))
            return self.message_mlp(torch.cat([x_i, x_j], dim=-1))
        except Exception:
            return (x_i + x_j) * 0.5

    def update(self, aggr_out, x):
        try:
            return self.update_mlp(torch.cat([x, aggr_out], dim=-1))
        except Exception:
            return x

    def forward(self, x, edge_index, edge_attr=None):
        try:
            if x.size(0) == 0 or edge_index.numel() == 0:
                return self.residual_proj(x) if self.residual_proj else x
            if edge_index.max().item() >= x.size(0):
                valid = (edge_index < x.size(0)).all(dim=0)
                edge_index = edge_index[:, valid]
                if edge_attr is not None and edge_attr.size(0) > 0:
                    edge_attr = edge_attr[valid]
            if edge_index.numel() == 0:
                return self.residual_proj(x) if self.residual_proj else x
            residual = x
            out      = self.propagate(edge_index, x=x, edge_attr=edge_attr)
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            return out + residual if out.shape == residual.shape else out
        except Exception:
            return self.residual_proj(x) if self.residual_proj else x


class GlobalGraphAttention(nn.Module):
    """全图多头自注意力层（逐图独立计算）。"""

    def __init__(self, node_dim, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = max(1, int(hidden_dim))
        self.num_heads  = max(1, int(num_heads))
        while self.hidden_dim % self.num_heads != 0:
            self.num_heads -= 1
            if self.num_heads < 1:
                self.num_heads = 1
                break
        self.head_dim = self.hidden_dim // self.num_heads

        nd = max(1, int(node_dim))
        self.query_proj    = nn.Linear(nd, self.hidden_dim)
        self.key_proj      = nn.Linear(nd, self.hidden_dim)
        self.value_proj    = nn.Linear(nd, self.hidden_dim)
        self.output_proj   = nn.Linear(self.hidden_dim, nd)
        self.layer_norm    = nn.LayerNorm(nd)
        self.dropout_layer = nn.Dropout(max(0.0, min(0.9, float(dropout))))
        self.pos_encoder   = nn.Embedding(1000, nd)

    def forward(self, x, edge_index, batch):
        try:
            if x.size(0) == 0:
                return x
            batch_size = batch.max().item() + 1
            device     = x.device

            if edge_index.numel() > 0:
                row, _ = edge_index
                deg    = torch.clamp(degree(row, x.size(0), dtype=torch.long), 0, 999)
                x_pos  = x + self.pos_encoder(deg)
            else:
                x_pos = x

            residual = x
            q = self.query_proj(x_pos).view(-1, self.num_heads, self.head_dim)
            k = self.key_proj(x_pos).view(-1, self.num_heads, self.head_dim)
            v = self.value_proj(x_pos).view(-1, self.num_heads, self.head_dim)

            outputs = []
            for i in range(batch_size):
                mask = (batch == i)
                if mask.sum() == 0:
                    continue
                q_i, k_i, v_i = q[mask], k[mask], v[mask]
                if q_i.size(0) == 0:
                    continue
                scores  = (torch.einsum('ihd,jhd->ijh', q_i, k_i)
                           / math.sqrt(self.head_dim))
                weights = self.dropout_layer(F.softmax(scores, dim=1))
                outputs.append(torch.einsum('ijh,jhd->ihd', weights, v_i))

            if outputs:
                attended = torch.cat(outputs, dim=0).view(-1, self.hidden_dim)
            else:
                attended = torch.zeros(x.size(0), self.hidden_dim, device=device)

            out = self.output_proj(attended)
            return self.layer_norm(residual + self.dropout_layer(out))
        except Exception:
            return x


class EnhancedMolecularGNNClassifier(nn.Module):
    """
    分类 GNN 主模型。
    与训练侧 EnhancedMolecularGNNClassifier 结构完全一致。
    """

    def __init__(self, node_feature_dim, edge_feature_dim,
                 hidden_dim, num_layers, dropout=0.2,
                 gnn_type='GAT', num_heads=8, activation='relu',
                 use_batch_norm=True, use_residual=True,
                 use_global_attention=True, use_mlp_message_passing=True,
                 global_attention_layers=2, num_classes=5):
        super().__init__()

        self.node_feature_dim        = max(1, int(node_feature_dim))
        self.edge_feature_dim        = max(0, int(edge_feature_dim))
        self.hidden_dim              = max(16, int(hidden_dim))
        self.num_layers              = max(1, int(num_layers))
        self.dropout                 = max(0.0, min(0.9, float(dropout)))
        self.gnn_type                = str(gnn_type)
        self.activation              = str(activation)
        self.use_batch_norm          = bool(use_batch_norm)
        self.use_residual            = bool(use_residual)
        self.use_global_attention    = bool(use_global_attention)
        self.use_mlp_message_passing = bool(use_mlp_message_passing)
        self.global_attention_layers = max(1, int(global_attention_layers))
        self.num_classes             = int(num_classes)

        self.num_heads = max(1, int(num_heads))
        if self.gnn_type == 'GAT':
            while self.hidden_dim % self.num_heads != 0:
                self.num_heads -= 1
                if self.num_heads < 1:
                    self.num_heads = 1
                    break

        act_fn_map = {'relu': F.relu, 'leaky_relu': F.leaky_relu,
                      'elu': F.elu,   'gelu': F.gelu}
        self.act_fn = act_fn_map.get(activation, F.relu)

        self.node_embedding    = nn.Linear(self.node_feature_dim, self.hidden_dim)
        self.use_edge_features = self.edge_feature_dim > 0
        if self.use_edge_features:
            self.edge_embedding = nn.Linear(self.edge_feature_dim, self.hidden_dim)

        if self.use_batch_norm:
            self.node_bn  = nn.BatchNorm1d(self.hidden_dim)
            self.gnn_bns  = nn.ModuleList(
                [nn.BatchNorm1d(self.hidden_dim) for _ in range(self.num_layers)])
            if self.use_global_attention:
                self.global_att_bns = nn.ModuleList(
                    [nn.BatchNorm1d(self.hidden_dim)
                     for _ in range(self.global_attention_layers)])

        self.gnn_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            if self.gnn_type == 'GAT':
                head_out = self.hidden_dim // self.num_heads
                self.gnn_layers.append(
                    GATConv(self.hidden_dim, head_out, heads=self.num_heads,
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
            ga_heads = min(self.num_heads, self.hidden_dim)
            while self.hidden_dim % ga_heads != 0:
                ga_heads -= 1
                if ga_heads < 1:
                    ga_heads = 1
                    break
            self.global_attention_layers_list = nn.ModuleList([
                GlobalGraphAttention(self.hidden_dim, self.hidden_dim,
                                     ga_heads, self.dropout)
                for _ in range(self.global_attention_layers)])

        if self.use_mlp_message_passing and self.gnn_type != 'MLP':
            self.mlp_message_layers = nn.ModuleList([
                MLPMessagePassing(
                    node_dim=self.hidden_dim,
                    edge_dim=self.hidden_dim if self.use_edge_features else 0,
                    output_dim=self.hidden_dim,
                    num_layers=2, dropout=self.dropout, activation=self.activation)
                for _ in range(2)])

        graph_feat_dim   = self.hidden_dim * 3
        cls_hidden       = max(32, self.hidden_dim // 2)
        act_layer        = nn.ReLU() if activation == 'relu' else nn.GELU()
        bn               = lambda d: (nn.BatchNorm1d(d) if use_batch_norm
                                      else nn.Identity())

        self.classifier = nn.Sequential(
            nn.Linear(graph_feat_dim, self.hidden_dim * 2),
            bn(self.hidden_dim * 2), act_layer, nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            bn(self.hidden_dim),     act_layer, nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, cls_hidden),
            bn(cls_hidden),          act_layer, nn.Dropout(self.dropout / 2),
            nn.Linear(cls_hidden, self.num_classes),
        )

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
                print(f"GNN层 {i} 错误: {e}")
                continue
            if self.use_batch_norm and i < len(self.gnn_bns):
                x = self.gnn_bns[i](x)
            x = self.act_fn(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual and identity is not None and identity.shape == x.shape:
                x = x + identity

        if self.use_mlp_message_passing and hasattr(self, 'mlp_message_layers'):
            for layer in self.mlp_message_layers:
                identity = x if self.use_residual else None
                try:
                    x = layer(x, edge_index, edge_attr)
                    x = self.act_fn(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
                    if self.use_residual and identity is not None and identity.shape == x.shape:
                        x = x + identity
                except Exception:
                    pass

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
                except Exception:
                    pass

        graph_feat = torch.cat([
            global_mean_pool(x, batch),
            global_max_pool(x, batch),
            global_add_pool(x, batch),
        ], dim=1)
        return self.classifier(graph_feat)


# ════════════════════════════════════════════════════════════════════════
# 推理函数
# ════════════════════════════════════════════════════════════════════════

def build_model(model_config: dict, node_feature_dim: int,
                edge_feature_dim: int, num_classes: int,
                device: torch.device) -> EnhancedMolecularGNNClassifier:
    """
    从 checkpoint 的 model_config 重建模型并移至 device。

    num_heads 不在 Optuna 搜索参数中，模型 __init__ 内部会自动修正，
    传入合理默认值即可。
    """
    model = EnhancedMolecularGNNClassifier(
        node_feature_dim        = node_feature_dim,
        edge_feature_dim        = edge_feature_dim,
        hidden_dim              = model_config['hidden_dim'],
        num_layers              = model_config['num_layers'],
        dropout                 = model_config['dropout'],
        gnn_type                = model_config['gnn_type'],
        num_heads               = model_config.get('num_heads', 8),
        activation              = model_config.get('activation', 'relu'),
        use_batch_norm          = model_config.get('use_batch_norm', True),
        use_residual            = model_config.get('use_residual', True),
        use_global_attention    = model_config.get('use_global_attention', True),
        use_mlp_message_passing = model_config.get('use_mlp_message_passing', True),
        global_attention_layers = model_config.get('global_attention_layers', 2),
        num_classes             = num_classes,
    )
    return model.to(device)


def predict_single_fold(model: nn.Module, molecule_list: list,
                         scalers: dict, device: torch.device,
                         batch_size: int, predict_config) -> np.ndarray:
    """
    用单折模型对所有分子推理。

    Returns
    -------
    probs : np.ndarray, shape (n_mols, n_classes)
        每个分子属于各类别的 softmax 概率。
    """
    model.eval()
    model.to(device)

    pyg_list = [
        molecule_to_pyg(m,
                        scalers['scaler_nodes'],
                        scalers['scaler_edges'],
                        scalers['scaler_coords'],
                        predict_config)
        for m in molecule_list
    ]
    loader    = DataLoader(pyg_list, batch_size=batch_size, shuffle=False)
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            batch  = batch.to(device)
            logits = model(batch)                    # (B, n_classes)
            probs  = F.softmax(logits, dim=1)        # (B, n_classes)
            all_probs.append(probs.cpu().numpy())

    return np.vstack(all_probs)   # (n_mols, n_classes)


def run_ensemble(fold_models_ckpt: list, model_config: dict,
                 node_feature_dim: int, edge_feature_dim: int,
                 num_classes: int, molecule_list: list,
                 device: torch.device, batch_size: int,
                 predict_config) -> tuple:
    """
    遍历全部 N 折模型，各自推理后对 softmax 概率取算术平均。
    同时计算折间预测一致率（折间标准差越小，集成越稳定）。

    Returns
    -------
    mean_probs     : (n_mols, n_classes) 平均概率
    pred_cls       : (n_mols,) 预测类别
    pred_agreement : (n_mols,) 各折预测一致率 [0, 1]
    """
    print(f"\n使用全部 {len(fold_models_ckpt)} 折模型进行集成预测...")
    fold_prob_list = []

    for fm in fold_models_ckpt:
        model = build_model(model_config, node_feature_dim,
                            edge_feature_dim, num_classes, device)
        model.load_state_dict(fm['model_state_dict'])

        scalers = {
            'scaler_nodes':  fm['scaler_nodes'],
            'scaler_edges':  fm['scaler_edges'],
            'scaler_coords': fm['scaler_coords'],
        }
        probs = predict_single_fold(model, molecule_list, scalers,
                                    device, batch_size, predict_config)
        fold_prob_list.append(probs)

        f1_str = (f"val_F1-macro={fm['val_f1_macro']:.4f}"
                  if fm.get('val_f1_macro') is not None else "")
        print(f"  折 {fm['fold']} 预测完成  {f1_str}")

    all_probs      = np.stack(fold_prob_list, axis=0)  # (n_folds, n_mols, n_cls)
    mean_probs     = all_probs.mean(axis=0)             # (n_mols, n_cls)
    pred_cls       = mean_probs.argmax(axis=1)          # (n_mols,)
    fold_preds     = all_probs.argmax(axis=2)           # (n_folds, n_mols)

    # 各折与最终预测类别一致的比例
    pred_agreement = np.array([
        np.mean(fold_preds[:, i] == pred_cls[i])
        for i in range(len(molecule_list))
    ])

    return mean_probs, pred_cls, pred_agreement


def run_single(fold_models_ckpt: list, fold_index: int,
               model_config: dict, node_feature_dim: int,
               edge_feature_dim: int, num_classes: int,
               molecule_list: list, device: torch.device,
               batch_size: int, predict_config) -> tuple:
    """
    只使用某一折模型推理。

    Returns
    -------
    mean_probs     : (n_mols, n_classes) 该折概率
    pred_cls       : (n_mols,) 预测类别
    pred_agreement : (n_mols,) 全为 1.0（单折无折间方差）
    """
    fm = fold_models_ckpt[fold_index]
    print(f"\n使用折 {fm['fold']} 的模型进行预测...")

    model = build_model(model_config, node_feature_dim,
                        edge_feature_dim, num_classes, device)
    model.load_state_dict(fm['model_state_dict'])

    scalers = {
        'scaler_nodes':  fm['scaler_nodes'],
        'scaler_edges':  fm['scaler_edges'],
        'scaler_coords': fm['scaler_coords'],
    }
    mean_probs = predict_single_fold(model, molecule_list, scalers,
                                     device, batch_size, predict_config)
    pred_cls       = mean_probs.argmax(axis=1)
    pred_agreement = np.ones(len(molecule_list))   # 单折无折间标准差

    return mean_probs, pred_cls, pred_agreement
