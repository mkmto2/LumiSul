"""可直接运行的统一入口脚本（支持 IDE 一键运行、直接 `python lumisul_training/__main__.py` 及 `python -m lumisul_training`）。

使用方式：
1. 直接在 Python / IDE（PyCharm、VS Code 等）中运行本文件（不带命令行参数）：
   会自动读取下方「直接运行默认配置区」的设置并执行（默认使用 YAML 预设配置）。
2. 命令行传参运行（带任意参数时自动切换为标准 CLI 模式，忽略默认配置区）：
   - `python lumisul_training/__main__.py train --config configs/fp_absorption_regression.yaml`
   - `python -m lumisul_training train --config configs/gnn_absorption_regression.yaml`
   - `python lumisul_training/__main__.py --help`
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any
import warnings

# 启动即全局忽略警告（含子进程）
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

# 确保无论从哪个工作目录直接运行本文件，都能正确导入 lumisul_training 包
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lumisul_training.runtime import suppress_all_warnings

suppress_all_warnings()


# ==============================================================================
# 直接运行默认配置区（仅在不传命令行参数、直接运行本文件时生效）
# ==============================================================================

# 要执行的动作: "train" | "predict" | "explain" | "audit" | "extract-stddft" | "extract-multiwfn"
ACTION: str = "train"

# 1) 训练配置（ACTION == "train" 时生效）
# 可直接切换为以下四套开箱即用的 YAML 预设之一：
#   - "configs/fp_absorption_regression.yaml"      (指纹回归：结合前吸收峰)
#   - "configs/fp_response_classification.yaml"    (指纹分类：响应时间 <= 60s vs > 60s)
#   - "configs/gnn_absorption_regression.yaml"     (3D GNN 回归：结合前吸收峰)
#   - "configs/gnn_response_classification.yaml"   (3D GNN 分类：响应时间)
CONFIG_PATH: str = "configs/gnn_absorption_regression.yaml"

# 可选快速覆盖项（填 None 表示沿用 YAML 中的配置，按需修改即可）
TRAIN_OVERRIDES: dict[str, Any] = {
    "dataset": None,          # 如 "molecular_data/dataset.csv"
    "target": None,           # 如 "Post-binding Emission Peak"
    "smiles": None,           # 如 "Post-binding SMILES"
    "graph_dir": None,        # 如 "molecular_data/new"
    "grouping": None,         # "molecule" | "scaffold" | "none"
    "cutoffs": None,          # 分类阈值列表，如 [60.0]
    "baseline_col": None,     # Delta-Learning 物理基线列，如 "stddft_first_bright_nm"
    "extra_feature_cols": None, # 数据集中额外数值特征列（如 Multiwfn/sTD-DFT 量子描述符），指纹与 GNN 均自动融合
    "auto_qc_features": False,# True 则自动纳入全部安全的 stddft_*/qc_*/multiwfn_* 特征列
    "no_baseline_feature": False, # True 则在 Delta-Learning 中不自动将基线列拼为输入特征
    "target_transform": None, # 回归物理目标变换："none" | "ev"（波长 nm <-> eV）| "log1p"（响应时间）| "sqrt"
    "outer_folds": None,      # 外层折数，如 10（快速调试可改为 5）
    "inner_folds": None,      # 内层折数，如 5
    "n_trials": None,         # Optuna 搜索次数（GNN 默认 50，指纹默认 30）
    "models": None,           # 指纹/QSAR 模型列表，如 ["krr_tanimoto", "svr_tanimoto", "et", "rf", "xgboost", "lightgbm"]
    "backbones": None,        # GNN 骨干列表，默认 ["gps", "gine"]（可选 gatv2/transformer/mpnn）
    "max_epochs": None,       # GNN 最大训练轮数，如 150
    "refit_strategy": None,   # GNN 验证集选最优 Epoch 策略："cv_ensemble"（默认）| "val_split" | "fixed_epochs"
    "val_ratio": None,        # refit_strategy="val_split" 时从 outer_train 划出的验证比例，如 0.15
    "lr_scheduler": None,     # GNN 学习率调度："plateau"（默认，验证集驱动）| "cosine"
    "loss_type": None,        # GNN 损失函数：自动匹配(None) | huber | mse | smooth_l1 | l1 | cross_entropy | focal
    "huber_delta": None,      # GNN HuberLoss delta（默认 0.5）
    "focal_gamma": None,      # GNN FocalLoss gamma（默认 2.0）
    "use_virtual_node": False,# 显式开启局部骨干 Virtual Node（默认已开启）
    "no_virtual_node": False, # True 则关闭默认 Virtual Node
    "no_3d_geom": False,      # True 则关闭 SE(3) 不变 3D 键角/二面角/平面性/位阻特征
    "no_spatial_bias": False, # True 则关闭 GPS 的 Graphormer-3D 距离偏置注意力
    "no_2d_fusion": False,    # True 则关闭 GNN 的 2D RDKit+MACCS 混合融合
    "no_tune_threshold": False,# True 则关闭二分类内层 OOF 概率阈值校准
    "use_class_weights": False,# True 则在 GNN 分类任务开启类别平衡权重
    "no_pruning": False,      # True 则关闭 GNN Optuna 折间剪枝
    "geometry_mode": None,    # GNN 几何模式："invariant" | "centered" | "raw"
    "use_radius_edges": False,# True 则启用 3D 非共价空间半径边
    "refit_seeds": None,      # GNN 外层/最终重训多随机种子集成数，如 1 或 3
    "device": "cuda",         # 默认优先使用 CUDA 加速（无 GPU 时自动回退 CPU）
    "no_ensembles": False,    # True 则跳过指纹 Voting/Stacking 集成
    "shap": False,            # True 则额外强制开启 SHAP 解释
    "no_plots": False,        # True 则跳过出图
    "output_dir": None,       # 自定义输出目录，如 "runs/my_experiment"
    "run_name": None,         # 自定义运行名前缀
    "seed": None,             # 随机种子，如 42
}

# 2) 推理配置（ACTION == "predict" 时生效）
PREDICT_SETTINGS: dict[str, Any] = {
    "run": "runs/<your_run_dir>",       # 训练结果目录或 final_model.{joblib,pt} 路径
    "input": "molecular_data/dataset.csv",
    "graph_dir": None,                  # GNN 推理时填写图目录，如 "molecular_data/new"
    "smiles_col": None,                 # 留空自动沿用训练时的 SMILES 列名
    "target_col": None,                 # 若输入含真实标签，填写列名可同步计算指标
    "output": "runs/predictions.csv",
    "device": "cuda",
}

# 3) SHAP 可解释性配置（ACTION == "explain" 时生效，仅指纹树模型）
EXPLAIN_SETTINGS: dict[str, Any] = {
    "run": "runs/<your_fp_run_dir>",
    "dataset": None,                    # 留空自动沿用训练配置中的数据集路径
    "model_name": None,                 # 留空自动选择最佳树模型
    "max_samples": 500,
}

# 4) 防泄露与划分完整性审计配置（ACTION == "audit" 时生效）
AUDIT_SETTINGS: dict[str, Any] = {
    "run": "runs/<your_run_dir>",
}

# 5) 批量 sTDA / sTD-DFT + 基态单点波函数特征提取（ACTION == "extract-stddft" 时生效）
EXTRACT_STDDFT_SETTINGS: dict[str, Any] = {
    "dataset": "molecular_data/dataset.csv",
    "qc_dir": "molecular_data/fchk",
    "output_dataset": "molecular_data/dataset_stddft.csv",
    "work_dir": "molecular_data/stddft_work",
    "id_col": None,
    "smiles_col": None,
    "id_offset": 0,
    "qc_index_csv": None,        # 如 "path/to/qc_index.csv"（若 QC 文件按参考表行号命名）
    "qc_index_smiles_col": None, # 参考表 SMILES 列（留空自动识别 p / Pre-binding SMILES / SMILES）
    "qc_index_start": 2,         # 参考表首条数据对应行号（Excel 行号默认 2）
    "target": "Pre-binding Absorption Peak",
    "method": "stddft",        # "stddft" | "stda" | "xtb_stddft" | "xtb_stda" | "qc_only"
    "functional": "b3lyp",     # "b3lyp" | "pbe0" | "m062x" | "bhlyp" | "cam-b3lyp" | "wb97xd"
    "ax": None,
    "energy_cutoff": 7.0,
    "stda_exe": "stda",
    "multiwfn_exe": "Multiwfn",
    "xtb4stda_exe": "xtb4stda",
    "filename_pattern": "{id}",
    "workers": 4,
}

# 6) 批量单点能 + Multiwfn 核心电子特征提取（ACTION == "extract-multiwfn" 时生效）
EXTRACT_MULTIWFN_SETTINGS: dict[str, Any] = {
    "dataset": "molecular_data/dataset.csv",
    "qc_dir": "molecular_data/fchk",
    "output_dataset": "molecular_data/dataset_multiwfn.csv",
    "graph_dir": "molecular_data/new",              # 若不需要向 3D 图注入节点/边特征，改为 None
    "output_graph_dir": "molecular_data/new_multiwfn",
    "work_dir": "molecular_data/multiwfn_work",
    "id_col": None,
    "smiles_col": None,
    "id_offset": 0,
    "qc_index_csv": None,                           # 如 "path/to/qc_index.csv"
    "qc_index_smiles_col": None,                    # 留空自动识别 p / Pre-binding SMILES / SMILES
    "qc_index_start": 2,                            # 参考表首条数据行号（Excel 行号默认 2）
    "skip_formula_mismatch": False,                 # True 则将重原子分子式不匹配的行自动置空
    "skip_charge_mismatch": False,                  # True 则将 QC 净电荷与 SMILES 形式电荷不一致的行自动置空
    "required_method": None,                        # 可选泛函白名单，如 "b3lyp"（不一致的 QC 文件置空）
    "required_basis": None,                         # 可选基组白名单，如 "6-31g(d)"
    "tasks": ["charges", "fmo", "bond_order", "surface"],  # 填 ["none"] 则仅做纯 Python .fchk/.log 解析
    "charge_method": "adch",                        # "adch" | "cm5" | "hirshfeld"
    "multiwfn_exe": "Multiwfn",
    "filename_pattern": "{id}",
    "coord_tol": 0.25,
    "workers": 4,
}


# ==============================================================================
# 入口组装与执行逻辑
# ==============================================================================

def _resolve_config_path(cfg_path: str) -> str:
    candidate = Path(cfg_path)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = REPO_ROOT / cfg_path
    if repo_candidate.is_file():
        return str(repo_candidate)
    raise FileNotFoundError(
        f"找不到配置文件 '{cfg_path}'（已检查当前目录与仓库根目录 {REPO_ROOT}）。"
    )


def _ensure_repo_cwd_if_needed() -> None:
    """当从包内部子目录运行且当前目录不含数据/配置时，自动切换至仓库根目录以解析相对路径。"""
    cwd = Path.cwd().resolve()
    if cwd == PACKAGE_DIR or (
        not (cwd / "molecular_data").exists()
        and not (cwd / "configs").exists()
        and (REPO_ROOT / "configs").exists()
    ):
        os.chdir(REPO_ROOT)


def _build_direct_argv() -> list[str]:
    action = ACTION.strip().lower()

    if action == "train":
        argv = ["train", "--config", _resolve_config_path(CONFIG_PATH)]

        scalar_flags = {
            "dataset": "--dataset",
            "target": "--target",
            "smiles": "--smiles",
            "graph_dir": "--graph-dir",
            "grouping": "--grouping",
            "baseline_col": "--baseline-col",
            "target_transform": "--target-transform",
            "outer_folds": "--outer-folds",
            "inner_folds": "--inner-folds",
            "n_trials": "--n-trials",
            "max_epochs": "--max-epochs",
            "refit_strategy": "--refit-strategy",
            "val_ratio": "--val-ratio",
            "lr_scheduler": "--lr-scheduler",
            "loss_type": "--loss-type",
            "huber_delta": "--huber-delta",
            "focal_gamma": "--focal-gamma",
            "geometry_mode": "--geometry-mode",
            "refit_seeds": "--refit-seeds",
            "device": "--device",
            "output_dir": "--output-dir",
            "run_name": "--run-name",
            "seed": "--seed",
        }
        for key, flag in scalar_flags.items():
            val = TRAIN_OVERRIDES.get(key)
            if val is not None:
                argv.extend([flag, str(val)])

        list_flags = {
            "cutoffs": "--cutoffs",
            "extra_feature_cols": "--extra-feature-cols",
            "models": "--models",
            "backbones": "--backbones",
        }
        for key, flag in list_flags.items():
            vals = TRAIN_OVERRIDES.get(key)
            if vals:
                argv.append(flag)
                argv.extend(str(v) for v in vals)

        bool_flags = {
            "auto_qc_features": "--auto-qc-features",
            "no_baseline_feature": "--no-baseline-feature",
            "use_radius_edges": "--use-radius-edges",
            "use_virtual_node": "--use-virtual-node",
            "no_virtual_node": "--no-virtual-node",
            "no_3d_geom": "--no-3d-geom",
            "no_spatial_bias": "--no-spatial-bias",
            "no_2d_fusion": "--no-2d-fusion",
            "no_tune_threshold": "--no-tune-threshold",
            "use_class_weights": "--use-class-weights",
            "no_pruning": "--no-pruning",
            "no_ensembles": "--no-ensembles",
            "shap": "--shap",
            "no_plots": "--no-plots",
        }
        for key, flag in bool_flags.items():
            if TRAIN_OVERRIDES.get(key):
                argv.append(flag)

        return argv

    if action == "predict":
        argv = [
            "predict",
            "--run",
            str(PREDICT_SETTINGS["run"]),
            "--output",
            str(PREDICT_SETTINGS["output"]),
            "--device",
            str(PREDICT_SETTINGS.get("device", "auto")),
        ]
        for key, flag in (
            ("input", "--input"),
            ("graph_dir", "--graph-dir"),
            ("smiles_col", "--smiles-col"),
            ("target_col", "--target-col"),
        ):
            val = PREDICT_SETTINGS.get(key)
            if val is not None:
                argv.extend([flag, str(val)])
        return argv

    if action == "explain":
        argv = [
            "explain",
            "--run",
            str(EXPLAIN_SETTINGS["run"]),
            "--max-samples",
            str(EXPLAIN_SETTINGS.get("max_samples", 500)),
        ]
        if EXPLAIN_SETTINGS.get("dataset"):
            argv.extend(["--dataset", str(EXPLAIN_SETTINGS["dataset"])])
        if EXPLAIN_SETTINGS.get("model_name"):
            argv.extend(["--model-name", str(EXPLAIN_SETTINGS["model_name"])])
        return argv

    if action == "audit":
        return ["audit", "--run", str(AUDIT_SETTINGS["run"])]

    if action == "extract-stddft":
        argv = [
            "extract-stddft",
            "--dataset",
            str(EXTRACT_STDDFT_SETTINGS["dataset"]),
            "--qc-dir",
            str(EXTRACT_STDDFT_SETTINGS["qc_dir"]),
            "--output-dataset",
            str(EXTRACT_STDDFT_SETTINGS["output_dataset"]),
            "--method",
            str(EXTRACT_STDDFT_SETTINGS.get("method", "stddft")),
            "--energy-cutoff",
            str(EXTRACT_STDDFT_SETTINGS.get("energy_cutoff", 7.0)),
            "--stda-exe",
            str(EXTRACT_STDDFT_SETTINGS.get("stda_exe", "stda")),
            "--multiwfn-exe",
            str(EXTRACT_STDDFT_SETTINGS.get("multiwfn_exe", "Multiwfn")),
            "--xtb4stda-exe",
            str(EXTRACT_STDDFT_SETTINGS.get("xtb4stda_exe", "xtb4stda")),
            "--filename-pattern",
            str(EXTRACT_STDDFT_SETTINGS.get("filename_pattern", "{id}")),
            "--workers",
            str(EXTRACT_STDDFT_SETTINGS.get("workers", 4)),
        ]
        for key, flag in (
            ("work_dir", "--work-dir"),
            ("id_col", "--id-col"),
            ("smiles_col", "--smiles-col"),
            ("id_offset", "--id-offset"),
            ("qc_index_csv", "--qc-index-csv"),
            ("qc_index_smiles_col", "--qc-index-smiles-col"),
            ("qc_index_start", "--qc-index-start"),
            ("target", "--target"),
            ("functional", "--functional"),
            ("ax", "--ax"),
        ):
            val = EXTRACT_STDDFT_SETTINGS.get(key)
            if val is not None:
                argv.extend([flag, str(val)])
        return argv

    if action == "extract-multiwfn":
        argv = [
            "extract-multiwfn",
            "--dataset",
            str(EXTRACT_MULTIWFN_SETTINGS["dataset"]),
            "--qc-dir",
            str(EXTRACT_MULTIWFN_SETTINGS["qc_dir"]),
            "--output-dataset",
            str(EXTRACT_MULTIWFN_SETTINGS["output_dataset"]),
            "--charge-method",
            str(EXTRACT_MULTIWFN_SETTINGS.get("charge_method", "adch")),
            "--multiwfn-exe",
            str(EXTRACT_MULTIWFN_SETTINGS.get("multiwfn_exe", "Multiwfn")),
            "--filename-pattern",
            str(EXTRACT_MULTIWFN_SETTINGS.get("filename_pattern", "{id}")),
            "--coord-tol",
            str(EXTRACT_MULTIWFN_SETTINGS.get("coord_tol", 0.25)),
            "--workers",
            str(EXTRACT_MULTIWFN_SETTINGS.get("workers", 4)),
        ]
        tasks = EXTRACT_MULTIWFN_SETTINGS.get("tasks")
        if tasks:
            argv.append("--tasks")
            argv.extend(str(t) for t in tasks)
        for key, flag in (
            ("graph_dir", "--graph-dir"),
            ("output_graph_dir", "--output-graph-dir"),
            ("work_dir", "--work-dir"),
            ("id_col", "--id-col"),
            ("smiles_col", "--smiles-col"),
            ("id_offset", "--id-offset"),
            ("qc_index_csv", "--qc-index-csv"),
            ("qc_index_smiles_col", "--qc-index-smiles-col"),
            ("qc_index_start", "--qc-index-start"),
            ("required_method", "--required-method"),
            ("required_basis", "--required-basis"),
        ):
            val = EXTRACT_MULTIWFN_SETTINGS.get(key)
            if val is not None:
                argv.extend([flag, str(val)])
        if EXTRACT_MULTIWFN_SETTINGS.get("skip_formula_mismatch"):
            argv.append("--skip-formula-mismatch")
        if EXTRACT_MULTIWFN_SETTINGS.get("skip_charge_mismatch"):
            argv.append("--skip-charge-mismatch")
        return argv

    raise ValueError(
        f"不支持的 ACTION='{ACTION}'，可选值：'train' | 'predict' | 'explain' | 'audit' | 'extract-stddft' | 'extract-multiwfn'。"
    )


def run_entrypoint(argv: list[str] | None = None) -> int:
    from lumisul_training.cli import main as cli_main

    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv:
        return cli_main(effective_argv)

    _ensure_repo_cwd_if_needed()
    direct_argv = _build_direct_argv()
    print(f"[lumisul_training] Direct-run mode -> {' '.join(direct_argv)}")
    return cli_main(direct_argv)


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
