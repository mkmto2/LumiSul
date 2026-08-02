"""
config.py
---------
推理专用配置。

所有路径与推理参数集中在此，运行前只需修改本文件，
无需改动 loader.py / predictor.py / evaluate.py / main.py。

注意
----
use_spatial_coords / normalize_coords 必须与训练时保持一致；
若 checkpoint 中已记录这些字段，main.py 会自动从 checkpoint 读取并覆盖。
"""

import torch


class PredictConfig:
    # ── checkpoint ────────────────────────────────────────────────
    checkpoint_path = "classification_final_model.pth"

    # ── 新分子数据 ────────────────────────────────────────────────
    data_dir    = "D:/data/test/134w"   # *_nodes.csv / *_edges.csv 所在目录
    mapping_csv = "Documents/B.csv"      # 可选：含真实类标签的 CSV（用于验证/评估）
                            # CSV 须含 Title 列和 'a' 列（整型类标签）

    # ── 输出 ──────────────────────────────────────────────────────
    output_csv  = "predictions.csv"          # 预测结果保存路径

    # ── 预测模式 ──────────────────────────────────────────────────
    # 'ensemble': 全部 N 折模型集成平均（推荐，更鲁棒）
    # 'single'  : 仅使用某一折模型
    mode        = "ensemble"
    fold_index  = -1        # mode='single' 时有效；0=第1折，-1=最后一折

    # ── 推理参数 ──────────────────────────────────────────────────
    batch_size  = 32
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 特征构造（须与训练时一致，优先由 checkpoint 字段覆盖）────
    use_spatial_coords = True
    normalize_coords   = True


predict_config = PredictConfig()
