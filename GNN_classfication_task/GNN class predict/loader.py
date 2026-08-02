"""
loader.py
---------
新分子数据加载与 PyG Data 转换。

包含两个公开函数：
  - load_new_molecules(data_dir, mapping_csv, predict_config)
      扫描 data_dir 下所有 *_nodes.csv / *_edges.csv 文件对，
      加载为原始分子数据列表（结构与训练时 create_dataset() 返回的
      valid_data 一致）。
      若提供 mapping_csv 且 CSV 中有对应列，则读取真实类标签，
      供后续评估使用；否则 target 字段填 None，仅做纯预测。

  - molecule_to_pyg(molecule_data, scaler_nodes, scaler_edges,
                    scaler_coords, predict_config)
      与训练时 EnhancedMolecularDataset.create_pyg_data() 的逻辑完全一致，
      使用传入的（某一折训练集 fit 好的）scaler 只做 transform，不重新 fit。
      y 仅做占位（推理时不使用）。

注意：本模块不依赖训练脚本，所有特征构造逻辑均在此自包含实现，
      与训练时行为保持一致即可。
"""

import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


# ── 原始分子特征加载 ──────────────────────────────────────────────────────────

def _find_feature_files(data_dir: str) -> list:
    """扫描目录，返回 (prefix, nodes_path, edges_path) 三元组列表。"""
    pairs = []
    for fname in os.listdir(data_dir):
        if fname.endswith('_nodes.csv'):
            prefix     = fname.replace('_nodes.csv', '')
            edges_path = os.path.join(data_dir, f'{prefix}_edges.csv')
            nodes_path = os.path.join(data_dir, fname)
            if os.path.exists(edges_path):
                pairs.append((prefix, nodes_path, edges_path))
    return pairs


def _load_target_dict(mapping_csv: str) -> dict:
    """
    读取 mapping_csv，返回 {prefix: label} 字典。
    优先识别整型标签列 'label'，其次读取 'a' 列。
    """
    try:
        df = pd.read_csv(mapping_csv, sep=None, engine='python',
                         encoding='utf-8-sig')
        title_col = next((c for c in df.columns if 'title' in c.lower()), 'Title')

        # 优先找整型标签列
        label_col = next(
            (c for c in df.columns if c.lower() in ('label', 'class', 'a')),
            None
        )
        if label_col is None:
            print(f"警告: mapping_csv 中未找到标签列（label/class/a），跳过标签加载")
            return {}

        target_dict = dict(
            zip(df[title_col].astype(str).str.strip(),
                df[label_col])
        )
        print(f"从 mapping_csv 加载了 {len(target_dict)} 条标签记录（列: '{label_col}'）")
        return target_dict
    except Exception as e:
        print(f"mapping_csv 加载失败: {e}")
        return {}


def _load_single_molecule(nodes_path: str, edges_path: str,
                           use_spatial_coords: bool):
    """
    加载单个分子的节点/边特征。

    Returns:
        (node_features, coords, edge_index, edge_features)
        失败时返回 (None, None, None, None)
    """
    try:
        nodes_df = pd.read_csv(nodes_path)
        edges_df = pd.read_csv(edges_path)

        coord_cols           = ['x', 'y', 'z']
        available_coord_cols = [c for c in coord_cols if c in nodes_df.columns]

        if use_spatial_coords and available_coord_cols:
            coords        = nodes_df[available_coord_cols].values
            feature_cols  = [c for c in nodes_df.columns if c not in coord_cols]
            node_features = (nodes_df[feature_cols].values if feature_cols
                             else np.array([]).reshape(len(nodes_df), 0))
        else:
            coords        = None
            node_features = nodes_df.drop(coord_cols, axis=1,
                                          errors='ignore').values

        node_features = np.nan_to_num(node_features, nan=0.0)
        if coords is not None:
            coords = np.nan_to_num(coords, nan=0.0)

        if len(edges_df) > 0:
            edge_index    = edges_df[['source_atom_idx', 'target_atom_idx']].values.T
            edge_features = edges_df.drop(
                ['source_atom_idx', 'target_atom_idx'], axis=1
            ).values
            edge_features = np.nan_to_num(edge_features, nan=0.0)
            # 双向边（与训练时一致）
            rev_idx       = edge_index[[1, 0], :]
            edge_index    = np.concatenate([edge_index, rev_idx], axis=1)
            edge_features = np.concatenate([edge_features, edge_features], axis=0)
        else:
            edge_index    = np.array([[], []], dtype=np.int64)
            edge_features = np.array([]).reshape(0, 1)

        return node_features, coords, edge_index, edge_features

    except Exception as e:
        print(f"加载分子特征失败 {nodes_path}: {e}")
        return None, None, None, None


def load_new_molecules(data_dir: str, mapping_csv: str | None,
                       predict_config) -> list:
    """
    扫描 data_dir，加载所有分子为原始数据列表。

    Parameters
    ----------
    data_dir       : 特征文件目录（含 *_nodes.csv / *_edges.csv）
    mapping_csv    : 可选，含真实类标签的 CSV
    predict_config : PredictConfig 实例（读取 use_spatial_coords）

    Returns
    -------
    molecule_list : list of dict，每个 dict 含:
        prefix, node_features, coords, edge_index, edge_features, target
        （target 为 int 或 None）
    """
    feature_pairs = _find_feature_files(data_dir)
    print(f"在 {data_dir} 中找到 {len(feature_pairs)} 个完整特征文件对")

    target_dict = {}
    if mapping_csv and os.path.exists(mapping_csv):
        target_dict = _load_target_dict(mapping_csv)

    molecule_list = []
    skipped       = []

    for prefix, nodes_path, edges_path in feature_pairs:
        nf, coords, ei, ef = _load_single_molecule(
            nodes_path, edges_path, predict_config.use_spatial_coords
        )
        if nf is None:
            skipped.append(prefix)
            continue

        raw_target = target_dict.get(prefix, None)
        # 尝试转换为整型标签
        if raw_target is not None:
            try:
                raw_target = int(raw_target)
            except (ValueError, TypeError):
                raw_target = None

        molecule_list.append({
            'prefix':        prefix,
            'node_features': nf,
            'coords':        coords,
            'edge_index':    ei,
            'edge_features': ef,
            'target':        raw_target,
        })

    msg = (f"成功加载 {len(molecule_list)} 个分子"
           + (f"，跳过 {len(skipped)} 个（{skipped[:5]}{'...' if len(skipped)>5 else ''}）"
              if skipped else ""))
    print(msg)

    if mapping_csv:
        matched = sum(1 for m in molecule_list if m['target'] is not None)
        print(f"  → 其中 {matched} 个分子在 mapping_csv 中找到了标签")

    return molecule_list


# ── PyG Data 转换 ─────────────────────────────────────────────────────────────

def molecule_to_pyg(molecule_data: dict,
                    scaler_nodes, scaler_edges, scaler_coords,
                    predict_config) -> Data:
    """
    将单个分子原始数据转换为 PyG Data 对象。

    使用传入的已 fit scaler 只做 transform（不重新 fit），
    特征构造逻辑与训练时 EnhancedMolecularDataset.create_pyg_data() 一致。
    y 仅做占位，推理时不使用。
    """
    node_features = scaler_nodes.transform(molecule_data['node_features'])

    if predict_config.use_spatial_coords and molecule_data['coords'] is not None:
        coords = molecule_data['coords']
        if predict_config.normalize_coords and scaler_coords is not None:
            coords = scaler_coords.transform(coords)
        node_features = np.concatenate([node_features, coords], axis=1)

    edge_index = torch.tensor(molecule_data['edge_index'], dtype=torch.long)

    if len(molecule_data['edge_features']) > 0:
        edge_features = scaler_edges.transform(molecule_data['edge_features'])
        edge_attr     = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_attr = torch.empty(0, 1, dtype=torch.float)

    return Data(
        x          = torch.tensor(node_features, dtype=torch.float),
        edge_index = edge_index,
        edge_attr  = edge_attr,
        y          = torch.tensor(0, dtype=torch.long),   # 占位
    )
