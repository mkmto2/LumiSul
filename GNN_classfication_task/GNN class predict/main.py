"""
main.py
-------
分类模型推理脚本入口。

支持命令行参数与 config.py 两种配置方式：
  - 若传入命令行参数，优先使用命令行参数
  - 否则读取 config.py 中的默认值

用法
----
# 集成预测（推荐）
python main.py \\
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \\
    --data_dir /path/to/new_molecules \\
    --output predictions.csv \\
    --mode ensemble

# 单折预测
python main.py \\
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \\
    --data_dir /path/to/new_molecules \\
    --mode single --fold_index 0

# 带真实标签验证（同时输出准确率/F1/混淆矩阵）
python main.py \\
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \\
    --data_dir /path/to/new_molecules \\
    --mapping_csv /path/to/labels.csv \\
    --output predictions.csv

# 直接修改 config.py 后不带参数运行
python main.py
"""

import argparse
import torch

from config   import predict_config
from loader   import load_new_molecules
from predictor import run_ensemble, run_single
from evaluate import build_result_df, compute_metrics, save_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="基于已训练 GNN 分类模型对新分子数据进行推理"
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='训练脚本保存的 checkpoint 路径（默认读 config.py）')
    parser.add_argument('--data_dir',   type=str, default=None,
                        help='新分子特征文件目录（*_nodes.csv / *_edges.csv）')
    parser.add_argument('--mapping_csv', type=str, default=None,
                        help='可选：含真实类标签的 CSV，用于计算准确率/F1')
    parser.add_argument('--output',     type=str, default=None,
                        help='预测结果输出 CSV 路径')
    parser.add_argument('--mode',       type=str,
                        choices=['ensemble', 'single'], default=None,
                        help='ensemble: 全部 N 折集成（推荐）; single: 仅某一折')
    parser.add_argument('--fold_index', type=int, default=None,
                        help='mode=single 时使用的折索引（0=第1折，-1=最后一折）')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='推理 batch size')
    parser.add_argument('--device',     type=str, default=None,
                        help="计算设备（'cuda' / 'cpu'），默认自动检测")
    return parser.parse_args()


def _merge_args(args):
    """命令行参数覆盖 config.py 默认值，返回最终配置。"""
    cfg = predict_config

    if args.checkpoint  is not None: cfg.checkpoint_path = args.checkpoint
    if args.data_dir    is not None: cfg.data_dir        = args.data_dir
    if args.mapping_csv is not None: cfg.mapping_csv     = args.mapping_csv
    if args.output      is not None: cfg.output_csv      = args.output
    if args.mode        is not None: cfg.mode            = args.mode
    if args.fold_index  is not None: cfg.fold_index      = args.fold_index
    if args.batch_size  is not None: cfg.batch_size      = args.batch_size
    if args.device      is not None: cfg.device          = torch.device(args.device)

    return cfg


def _print_fold_summary(fold_models_ckpt: list):
    """打印各折验证指标，便于选择单折时参考。"""
    print("\n各折验证指标:")
    best_f1 = max((fm.get('val_f1_macro') or 0.0) for fm in fold_models_ckpt)
    for fm in fold_models_ckpt:
        f1_m = fm.get('val_f1_macro')
        acc  = fm.get('val_acc')
        f1_w = fm.get('val_f1_weighted')
        flag = " ★ (最佳)" if (f1_m is not None and f1_m == best_f1) else ""
        print(f"  折 {str(fm['fold']):>4s}: "
              f"F1-macro={'N/A' if f1_m is None else f'{f1_m:.4f}'}  "
              f"Accuracy={'N/A' if acc  is None else f'{acc:.4f}'}  "
              f"F1-weighted={'N/A' if f1_w is None else f'{f1_w:.4f}'}"
              f"{flag}")


def main():
    args = parse_args()
    cfg  = _merge_args(args)

    print("=" * 60)
    print("GNN 分类模型推理")
    print("=" * 60)
    print(f"使用设备     : {cfg.device}")
    print(f"Checkpoint   : {cfg.checkpoint_path}")
    print(f"数据目录     : {cfg.data_dir}")
    print(f"预测模式     : {cfg.mode}"
          + (f"（折 {cfg.fold_index}）" if cfg.mode == 'single' else ""))
    print(f"输出路径     : {cfg.output_csv}")
    if cfg.mapping_csv:
        print(f"真实标签 CSV : {cfg.mapping_csv}")

    # ── 1. 加载 checkpoint ────────────────────────────────────────
    print(f"\n加载 checkpoint: {cfg.checkpoint_path}")
    ckpt = torch.load(cfg.checkpoint_path,
                      map_location=cfg.device, weights_only=False)

    node_feature_dim = ckpt['node_feature_dim']
    edge_feature_dim = ckpt['edge_feature_dim']
    num_classes      = ckpt['num_classes']
    model_config     = ckpt['model_config']

    # 从 checkpoint 同步训练时的特征构造配置
    cfg.use_spatial_coords = ckpt.get('uses_spatial_coords', cfg.use_spatial_coords)
    cfg.normalize_coords   = ckpt.get('coords_normalized',   cfg.normalize_coords)

    fold_models_ckpt = ckpt.get('fold_models', None)

    # 兼容旧版 checkpoint（仅保存顶层单一模型）
    if not fold_models_ckpt:
        print("警告: checkpoint 中未找到 'fold_models'，降级为单折模式。")
        fold_models_ckpt = [{
            'fold':              'final',
            'model_state_dict':  ckpt['model_state_dict'],
            'scaler_nodes':      ckpt['scaler_nodes'],
            'scaler_edges':      ckpt['scaler_edges'],
            'scaler_coords':     ckpt['scaler_coords'],
            'val_f1_macro':      ckpt.get('cv_mean_f1_macro'),
            'val_acc':           ckpt.get('cv_mean_acc'),
            'val_f1_weighted':   ckpt.get('cv_mean_f1_weighted'),
        }]
        cfg.mode       = 'single'
        cfg.fold_index = 0

    print(f"Checkpoint 共包含 {len(fold_models_ckpt)} 折模型")
    print(f"节点特征维度: {node_feature_dim} | "
          f"边特征维度: {edge_feature_dim} | "
          f"类别数: {num_classes}")

    if ckpt.get('cv_mean_f1_macro') is not None:
        print(f"训练时整体 CV 性能: "
              f"F1-macro={ckpt['cv_mean_f1_macro']:.4f}"
              f"±{ckpt.get('cv_std_f1_macro', 0):.4f}  "
              f"Accuracy={ckpt.get('cv_mean_acc', float('nan')):.4f}")

    _print_fold_summary(fold_models_ckpt)

    # ── 2. 加载新分子数据 ─────────────────────────────────────────
    print(f"\n加载新分子数据: {cfg.data_dir}")
    molecule_list = load_new_molecules(cfg.data_dir, cfg.mapping_csv, cfg)

    if not molecule_list:
        print("错误: 未加载到任何有效分子数据，请检查 --data_dir 路径和文件格式")
        return

    prefixes    = [m['prefix'] for m in molecule_list]
    has_targets = (cfg.mapping_csv is not None
                   and all(m['target'] is not None for m in molecule_list))

    if cfg.mapping_csv and not has_targets:
        print("警告: 提供了 mapping_csv 但部分/全部分子未匹配到标签，"
              "跳过性能指标计算")

    # ── 3. 推理 ───────────────────────────────────────────────────
    if cfg.mode == 'ensemble':
        mean_probs, pred_cls, pred_agreement = run_ensemble(
            fold_models_ckpt, model_config,
            node_feature_dim, edge_feature_dim, num_classes,
            molecule_list, cfg.device, cfg.batch_size, cfg
        )
    else:
        mean_probs, pred_cls, pred_agreement = run_single(
            fold_models_ckpt, cfg.fold_index, model_config,
            node_feature_dim, edge_feature_dim, num_classes,
            molecule_list, cfg.device, cfg.batch_size, cfg
        )

    # ── 4. 整理结果 DataFrame ─────────────────────────────────────
    result_df = build_result_df(
        prefixes, pred_cls, mean_probs, pred_agreement,
        num_classes, cfg.mode
    )

    # ── 5. 计算性能指标（有真实标签时）───────────────────────────
    result_df = compute_metrics(
        result_df, molecule_list, pred_cls,
        num_classes, has_targets, cfg.output_csv
    )

    # ── 6. 保存结果 ───────────────────────────────────────────────
    save_results(result_df, cfg.output_csv)


if __name__ == '__main__':
    main()
