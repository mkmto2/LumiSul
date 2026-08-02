"""
main.py
-------
程序入口（分类版本）：
数据加载 → 指纹生成/标签处理 → Optuna 超参数优化（最大化 F1 macro）
→ 基础分类模型十折分层 CV 评估 → 集成分类模型构建与评估
→ SHAP 分析 → 保存 → 可视化。

用法:
    python main.py
或修改 config.py 后直接运行。
"""

import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

import config
from dataset import load_data, process_fingerprints
from optimization import optimize_hyperparameters
from evaluation import (final_evaluation_cls, build_ensemble_models_cls,
                         evaluate_ensemble_models_cls)
from shap_analysis import perform_shap_analysis
from saving import save_trained_models, export_results_to_folder
from plotting import visualize_results


def main(csv_path: str = None, n_trials: int = None):
    csv_path = csv_path or config.CSV_FILE_PATH
    n_trials = n_trials or config.N_TRIALS

    print("=" * 80)
    print("分子指纹多模型分类比较管道（无 PCA 降维，无 MLP）")
    print("=" * 80)
    print(f"开始时间  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"标签模式  : {config.LABEL_MODE.upper()} "
          f"({'连续值自动分箱' if config.LABEL_MODE == 'auto' else '直接使用已有标签'})")
    if config.LABEL_MODE == 'auto':
        print(f"目标值列  : '{config.TARGET_COL}' → 分 {config.NUM_CLASSES} 类")
    else:
        print(f"标签列    : '{config.LABEL_COL}'")
    print(f"Optuna 指标: {config.OPTUNA_SCORING}")
    print(f"输出目录  : {config.OUTPUT_DIR}\n")

    # 1. 加载数据
    df = load_data(csv_path)
    if df is None:
        return

    # 2. 处理分子指纹 + 生成分类标签
    result = process_fingerprints(df)
    X_combined, X_scaled, X_maccs, y, scaler, feature_names, num_classes = result
    if X_combined is None:
        return

    print(f"\n实际类别数: {num_classes}")

    # 3. 超参数优化（最大化 F1 macro）
    best_params = optimize_hyperparameters(X_combined, y, n_trials=n_trials)

    # 4. 基础分类模型十折分层 CV 评估
    results, detailed_results, trained_models = final_evaluation_cls(
        X_combined, y, best_params, num_classes
    )

    # 5. 构建集成分类模型
    ensemble_models, top_models = build_ensemble_models_cls(
        best_params, results, num_classes
    )

    # 6. 评估集成分类模型
    ensemble_results = evaluate_ensemble_models_cls(
        X_combined, y, ensemble_models, detailed_results, trained_models
    )

    # 7. SHAP 分析
    perform_shap_analysis(
        trained_models = trained_models,
        X_combined     = X_combined,
        X_scaled_dim   = X_scaled.shape[1],
        feature_names  = feature_names,
        output_dir     = config.OUTPUT_DIR,
    )

    # 8. 保存模型
    save_trained_models(
        trained_models   = trained_models,
        ensemble_models  = ensemble_models,
        top_models       = top_models,
        scaler           = scaler,
        num_classes      = num_classes,
        X_combined_shape = X_combined.shape,
        X_scaled_shape   = X_scaled.shape,
        output_dir       = config.OUTPUT_DIR,
    )

    # 9. 导出结果文件
    export_results_to_folder(
        results          = results,
        detailed_results = detailed_results,
        best_params      = best_params,
        ensemble_models  = ensemble_models,
        ensemble_results = ensemble_results,
        top_models       = top_models,
        y                = y,
        num_classes      = num_classes,
        X_maccs_shape    = X_maccs.shape,
        X_combined_shape = X_combined.shape,
        output_dir       = config.OUTPUT_DIR,
    )

    # 10. 可视化
    visualize_results(
        results          = results,
        ensemble_results = ensemble_results,
        detailed_results = detailed_results,
        ensemble_models  = ensemble_models,
        top_models       = top_models,
        num_classes      = num_classes,
        output_dir       = config.OUTPUT_DIR,
    )

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print("所有任务完成！")
    print("=" * 80)

if __name__ == "__main__": 
     main()