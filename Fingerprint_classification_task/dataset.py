dataset.py
----------
数据加载与分子指纹生成（分类版本）：
  - load_data                          — 读取 CSV
  - smiles_to_mol                      — SMILES → RDKit Mol
  - get_ecfp4_fingerprint
  - get_topological_torsion_fingerprint
  - get_maccs_fingerprint
  - process_fingerprints               — 批量处理，返回特征矩阵与分类标签

标签处理：
  auto   模式 → 读取连续值列，等频分箱转为 0-based 整型类别
  manual 模式 → 直接读取已有整型标签列，自动校验并重映射为 0-based
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import (GetMorganFingerprintAsBitVect,
                                          GetMACCSKeysFingerprint)
from rdkit.Chem.AtomPairs import Torsions
from sklearn.preprocessing import StandardScaler

import config


# ── 基础 I/O ──────────────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame | None:
    """读取 CSV 文件，返回 DataFrame；失败返回 None。"""
    try:
        df = pd.read_csv(csv_path)
        print(f"数据加载成功，共 {len(df)} 条记录")
        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None


# ── 分子指纹 ──────────────────────────────────────────────────────────────────

def smiles_to_mol(smiles: str):
    """将 SMILES 字符串转换为 RDKit 分子对象，失败返回 None。"""
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def get_ecfp4_fingerprint(mol, radius: int = None, n_bits: int = None) -> np.ndarray:
    """生成 ECFP4 指纹（Morgan 圆形指纹）。"""
    radius = radius or config.ECFP4_RADIUS
    n_bits = n_bits or config.ECFP4_NBITS
    if mol is None:
        return np.zeros(n_bits)
    return np.array(GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))


def get_topological_torsion_fingerprint(mol, n_bits: int = None) -> np.ndarray:
    """生成拓扑扭转指纹，固定长度 n_bits。"""
    n_bits = n_bits or config.TT_NBITS
    if mol is None:
        return np.zeros(n_bits)
    try:
        tt_fp    = Torsions.GetTopologicalTorsionFingerprintAsIntVect(mol)
        fp_array = np.zeros(n_bits)
        for i, val in enumerate(tt_fp.GetNonzeroElements().items()):
            if i < n_bits:
                fp_array[i] = val[1]
        return fp_array
    except Exception:
        return np.zeros(n_bits)


def get_maccs_fingerprint(mol) -> np.ndarray:
    """生成 MACCS 码指纹（固定 167 位）。"""
    if mol is None:
        return np.zeros(167)
    try:
        return np.array(GetMACCSKeysFingerprint(mol))
    except Exception:
        return np.zeros(167)


# ── 标签处理辅助 ──────────────────────────────────────────────────────────────

def _discretize(values: np.ndarray, n_bins: int) -> np.ndarray:
    """等频分箱，返回 0-based 整型标签。"""
    quantiles  = np.linspace(0, 100, n_bins + 1)
    bin_edges  = np.unique(np.percentile(values, quantiles))
    # 至少需要两条边界
    if len(bin_edges) < 2:
        bin_edges = np.array([values.min() - 1e-8, values.max() + 1e-8])
    labels = np.digitize(values, bin_edges[1:-1])   # 0 ~ n_bins-1
    return np.clip(labels, 0, n_bins - 1).astype(np.int64)


def _load_labels_auto(df: pd.DataFrame) -> np.ndarray | None:
    """auto 模式：读取连续值列并等频分箱。"""
    col = next((c for c in df.columns if c.lower() == config.TARGET_COL.lower()),
               None)
    if col is None:
        print(f"错误：找不到目标值列 '{config.TARGET_COL}'，可用列: {list(df.columns)}")
        return None
    values = df[col].astype(float).values
    labels = _discretize(values, config.NUM_CLASSES)
    print(f"[auto] 连续值列 '{col}' 已等频分为 {config.NUM_CLASSES} 类")
    return labels


def _load_labels_manual(df: pd.DataFrame) -> tuple[np.ndarray | None, int]:
    """
    manual 模式：读取已有整型标签列。
    返回 (labels, actual_num_classes)；失败返回 (None, 0)。
    """
    col = next((c for c in df.columns if c.lower() == config.LABEL_COL.lower()),
               None)
    if col is None:
        print(f"错误：找不到标签列 '{config.LABEL_COL}'，可用列: {list(df.columns)}")
        return None, 0

    raw = df[col]
    if not pd.api.types.is_integer_dtype(raw):
        if all(raw.dropna() == raw.dropna().astype(int)):
            raw = raw.astype(int)
        else:
            print(f"错误：标签列 '{col}' 含非整数值，manual 模式须为整型。")
            return None, 0

    labels_arr    = raw.astype(int).values
    unique_labels = sorted(set(labels_arr))
    n_classes     = len(unique_labels)

    # 重映射为 0-based 连续整数
    if unique_labels != list(range(n_classes)):
        print(f"[manual] 标签值 {unique_labels} → 重映射为 {list(range(n_classes))}")
        remap      = {v: i for i, v in enumerate(unique_labels)}
        labels_arr = np.array([remap[v] for v in labels_arr])
    else:
        print(f"[manual] 标签列 '{col}' 已为 0-based 连续整数，无需重映射")

    return labels_arr.astype(np.int64), n_classes


# ── 主处理函数 ────────────────────────────────────────────────────────────────

def process_fingerprints(df: pd.DataFrame):
    """
    批量处理所有分子的指纹，进行标准化，并根据 config.LABEL_MODE 生成分类标签。

    Returns（成功时）:
        X_combined    (np.ndarray, int64 y): 最终特征矩阵（ECFP4+TT 标准化 + MACCS 拼接）
        X_scaled      (np.ndarray): 仅 ECFP4+TT 标准化部分（用于 SHAP 维度切分）
        X_maccs       (np.ndarray): 原始 MACCS 码矩阵
        y             (np.ndarray, int64): 0-based 分类标签
        scaler        (StandardScaler): 已拟合的标准化器
        feature_names (list[str]): 与 X_combined 列对应的特征名称
        num_classes   (int): 实际类别数

    失败时返回 7 个 None/0。
    """
    print("开始处理分子指纹...")

    # ── 读取标签列（整行匹配，保留有效行下标）──
    if config.LABEL_MODE == 'auto':
        col_name = next((c for c in df.columns
                         if c.lower() == config.TARGET_COL.lower()), None)
        if col_name is None:
            print(f"错误：找不到目标值列 '{config.TARGET_COL}'")
            return None, None, None, None, None, None, 0
        raw_values_series = df[col_name]
    else:
        col_name = next((c for c in df.columns
                         if c.lower() == config.LABEL_COL.lower()), None)
        if col_name is None:
            print(f"错误：找不到标签列 '{config.LABEL_COL}'")
            return None, None, None, None, None, None, 0
        raw_values_series = df[col_name]

    # ── 生成指纹，跳过 SMILES / 标签缺失行 ──
    ecfp4_fps, tt_fps, maccs_fps = [], [], []
    valid_raw_values              = []

    for idx, smiles in enumerate(df['p']):
        if 'p' not in df.columns:
            print("错误：CSV 缺少 'p' 列（SMILES）")
            return None, None, None, None, None, None, 0
        if pd.isna(smiles) or pd.isna(raw_values_series.iloc[idx]):
            continue
        mol = smiles_to_mol(str(smiles))
        if mol is None:
            continue
        ecfp4_fps.append(get_ecfp4_fingerprint(mol))
        tt_fps.append(get_topological_torsion_fingerprint(mol))
        maccs_fps.append(get_maccs_fingerprint(mol))
        valid_raw_values.append(raw_values_series.iloc[idx])

    if not ecfp4_fps:
        print("错误：没有有效的分子指纹生成")
        return None, None, None, None, None, None, 0

    ecfp4_arr = np.array(ecfp4_fps)
    tt_arr    = np.array(tt_fps)
    maccs_arr = np.array(maccs_fps)
    combined  = np.hstack([ecfp4_arr, tt_arr])

    print(f"成功处理 {len(valid_raw_values)} 个分子")
    print(f"ECFP4+拓扑扭转指纹维度: {combined.shape}")
    print(f"MACCS 码维度: {maccs_arr.shape}")

    # ── 生成分类标签 ──
    raw_arr = np.array(valid_raw_values)

    if config.LABEL_MODE == 'auto':
        y           = _discretize(raw_arr.astype(float), config.NUM_CLASSES)
        num_classes = config.NUM_CLASSES
        print(f"[auto] 目标值范围: [{raw_arr.min():.4f}, {raw_arr.max():.4f}]")
        print(f"[auto] 等频分箱 → {num_classes} 类")
    else:
        # manual
        raw_int    = raw_arr.astype(int)
        unique_lbl = sorted(set(raw_int))
        num_classes = len(unique_lbl)
        if unique_lbl != list(range(num_classes)):
            remap   = {v: i for i, v in enumerate(unique_lbl)}
            raw_int = np.array([remap[v] for v in raw_int])
            print(f"[manual] 标签重映射: {unique_lbl} → {list(range(num_classes))}")
        y = raw_int.astype(np.int64)
        # 更新全局类别数
        if num_classes != config.NUM_CLASSES:
            print(f"[manual] 推断 num_classes={num_classes}，"
                  f"覆盖 config.NUM_CLASSES={config.NUM_CLASSES}")
            config.NUM_CLASSES = num_classes

    # 打印标签分布
    unique, counts = np.unique(y, return_counts=True)
    print(f"标签分布（共 {num_classes} 类）:")
    for cls, cnt in zip(unique, counts):
        print(f"  类别 {cls}: {cnt} 个 ({cnt/len(y)*100:.1f}%)")

    # ── 特征标准化 ──
    print("开始特征标准化...")
    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(combined)
    X_combined = np.hstack([X_scaled, maccs_arr])

    # 特征名称
    feature_names = (
        [f'ECFP4_{i+1}' for i in range(config.ECFP4_NBITS)] +
        [f'TT_{i+1}'    for i in range(config.TT_NBITS)]    +
        [f'MACCS_{i+1}' for i in range(maccs_arr.shape[1])]
    )

    print(f"标准化后特征维度: {X_scaled.shape}")
    print(f"最终合并特征维度: {X_combined.shape}")

    return X_combined, X_scaled, maccs_arr, y, scaler, feature_names, num_classes
