"""
shap_analysis.py
----------------
Perform SHAP analysis on tree models, focusing on MACCS keys feature importance.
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
    Perform SHAP analysis on models supporting TreeExplainer,
    showing only MACCS keys feature importance (last 167 columns).

    Args:
        trained_models: {model_name: sklearn_model}
        X_combined:     Final feature matrix (scaled ECFP4+TT + MACCS concatenation)
        X_scaled_dim:   Number of columns in scaled ECFP4+TT part (for slicing MACCS columns)
        feature_names:  Feature names corresponding to X_combined columns one-to-one
        output_dir:     Output root directory (defaults to config.OUTPUT_DIR)
    """
    print("\nStarting SHAP analysis...")

    out_root  = output_dir or config.OUTPUT_DIR
    shap_dir  = os.path.join(out_root, "shap_analysis")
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
            print(f"Analyzing {model_name}  model...")
            model      = trained_models[model_name]
            explainer  = shap.TreeExplainer(model)
            shap_vals  = explainer.shap_values(X_sample)

            # Extract MACCS portion only
            maccs_shap    = shap_vals[:, X_scaled_dim:]
            feat_importance = np.abs(maccs_shap).mean(axis=0)

            importance_df = (
                pd.DataFrame({'Feature': maccs_features,
                              'Importance': feat_importance})
                .sort_values('Importance', ascending=False)
            )

            # Save importance CSV
            importance_df.to_csv(
                os.path.join(shap_dir, f'{model_name}_maccs_feature_importance.csv'),
                index=False
            )

            # Top-20 bar chart
            top20 = importance_df.head(20)
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(top20)), top20['Importance'])
            plt.yticks(range(len(top20)), top20['Feature'])
            plt.xlabel('Mean SHAP Importance')
            plt.title(f'{model_name}  — Top 20 MACCS Feature Importance')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(
                os.path.join(shap_dir, f'{model_name}_maccs_importance.png'),
                dpi=300, bbox_inches='tight'
            )
            plt.close()

            # SHAP summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                maccs_shap,
                X_sample[:, X_scaled_dim:],
                feature_names=maccs_features,
                max_display=20,
                show=False,
            )
            plt.title(f'{model_name}  — MACCS Feature SHAP Summary Plot')
            plt.tight_layout()
            plt.savefig(
                os.path.join(shap_dir, f'{model_name}_maccs_shap_summary.png'),
                dpi=300, bbox_inches='tight'
            )
            plt.close()

            print(f"{model_name} SHAP analysis completed")

        except Exception as e:
            print(f"{model_name} SHAP analysis failed: {e}")

    # MACCS feature description JSON
    maccs_info = {
        "description": "MACCS keys (Molecular ACCess System) is a 166-bit molecular fingerprint",
        "total_bits": 167,
        "feature_names": maccs_features,
        "interpretation": "Each bit represents a specific molecular substructure or chemical property",
        "usage": "Used for molecular similarity search and cheminformatics analysis",
    }
    with open(os.path.join(shap_dir, 'maccs_features_info.json'), 'w') as f:
        json.dump(maccs_info, f, indent=4)

    print(f"SHAP analysis results saved to {shap_dir}")
