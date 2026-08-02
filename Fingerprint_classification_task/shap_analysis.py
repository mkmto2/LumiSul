"""
shap_analysis.py
----------------
对树模型进行 SHAP 分析（分类版本），聚焦 MACCS 码特征的重要性。
多分类模型的 shap_values 为列表（每类一个矩阵），取绝对值均值后合并。
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

import config


def perform_shap_analysis(trained_models: dict,
                           X_combined: np.ndarray,
                           X_scaled_dim: int,
                           feature_names: list,
                           output_dir: str = None):
    """
    对支持 TreeExplainer 的分类模型进行 SHAP 分析，
    仅展示 MACCS 码特征（X_combined 后 167 列）的重要性。

    Args:
        trained_models: {model_name: fitted_sklearn_model}
        X_combined:     最终特征矩阵
        X_scaled_dim:   ECFP4+TT 标准化部分的列数（用于切分 MACCS 列）
        feature_names:  与 X_combined 列一一对应的特征名称列表
        output_dir:     输出根目录（默认 config.OUTPUT_DIR）
    """
    print("\n开始 SHAP 分析（分类版本）...")

    out_root = output_dir or config.OUTPUT_DIR
    shap_dir = os.path.join(out_root, "shap_analysis")
    os.makedirs(shap_dir, exist_ok=True)

    sample_size    = min(config.SHAP_SAMPLE_SIZE, len(X_combined))
    sample_indices = np.random.choice(len(X_combined), sample_size, replace=False)
    X_sample       = X_combined[sample_indices]

    tree_models    = ['GBDT', 'RandomForest', 'XGBoost', 'LightGBM', 'DecisionTree']
    maccs_features = feature_names[X_scaled_dim:]

    for model_name in tree_models:
        if model_name not in trained_models:
            continue
        try:
            print(f"分析 {model_name} 模型...")
            model     = trained_models[model_name]
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sample)

            # 多分类：shap_values 为 list（每类一个矩阵），取各类绝对值均值后平均
            if isinstance(shap_vals, list):
                # shape: (n_classes, n_samples, n_features)
                shap_arr = np.abs(np.array(shap_vals)).mean(axis=0)
            else:
                shap_arr = np.abs(shap_vals)

            # 切出 MACCS 部分
            maccs_shap       = shap_arr[:, X_scaled_dim:]
            feat_importance  = maccs_shap.mean(axis=0)

            importance_df = (
                pd.DataFrame({'Feature': maccs_features,
                              'Importance': feat_importance})
                .sort_values('Importance', ascending=False)
            )

            # 保存重要性 CSV
            importance_df.to_csv(
                os.path.join(shap_dir,
                             f'{model_name}_maccs_feature_importance.csv'),
                index=False
            )

            # Top-20 柱状图
            top20 = importance_df.head(20)
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(top20)), top20['Importance'])
            plt.yticks(range(len(top20)), top20['Feature'])
            plt.xlabel('平均 |SHAP| 值')
            plt.title(f'{model_name} (分类) — Top 20 MACCS 特征重要性')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(
                os.path.join(shap_dir, f'{model_name}_maccs_importance.png'),
                dpi=300, bbox_inches='tight'
            )
            plt.close()

            # SHAP 汇总图（使用合并后的 shap_arr，展示 MACCS 列）
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                maccs_shap,
                X_sample[:, X_scaled_dim:],
                feature_names=maccs_features,
                max_display=20,
                show=False,
            )
            plt.title(f'{model_name} (分类) — MACCS 特征 SHAP 汇总图')
            plt.tight_layout()
            plt.savefig(
                os.path.join(shap_dir,
                             f'{model_name}_maccs_shap_summary.png'),
                dpi=300, bbox_inches='tight'
            )
            plt.close()

            print(f"  {model_name} SHAP 分析完成")

        except Exception as e:
            print(f"  {model_name} SHAP 分析失败: {e}")

    # MACCS 特征说明 JSON
    maccs_info = {
        "description": "MACCS 码（Molecular ACCess System）是一种 166 位分子指纹",
        "total_bits": 167,
        "feature_names": maccs_features,
        "interpretation": "每一位代表特定的分子子结构或化学性质",
        "usage": "用于分子相似性搜索和化学信息学分析",
        "shap_note": "多分类任务取各类 |SHAP| 值的平均作为特征重要性",
    }
    with open(os.path.join(shap_dir, 'maccs_features_info.json'), 'w') as f:
        json.dump(maccs_info, f, indent=4)

    print(f"SHAP 分析结果已保存到 {shap_dir}")
