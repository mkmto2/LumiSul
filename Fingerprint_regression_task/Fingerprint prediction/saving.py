"""
saving.py
---------
Model and result persistence:
  - save_trained_models        — save scaler + all model .pkl files
  - export_results_to_folder   — export CSV / JSON / TXT reports
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

import config


# ── Model Persistence ────────────────────────────────────────────────────────────────

def save_trained_models(trained_models: dict,
                         ensemble_models: dict,
                         top_models: list,
                         scaler,
                         X_combined_shape: tuple,
                         X_scaled_shape: tuple,
                         output_dir: str = None):
    """
    Save StandardScaler and all trained models (base + ensemble).

    Args:
        trained_models:     {model_name: fitted_model}
        ensemble_models:    {ensemble_name: sklearn_ensemble} (for type checking)
        top_models:         List of base model names used in ensemble
        scaler:             Fitted StandardScaler
        X_combined_shape:   Final feature matrix shape
        X_scaled_shape:     ECFP4+TT scaled shape
        output_dir:         Output root directory (default config.OUTPUT_DIR)
    """
    out_root    = output_dir or config.OUTPUT_DIR
    models_dir  = os.path.join(out_root, "trained_models")
    os.makedirs(models_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("Starting to save trained models...")
    print("=" * 80)

    # Saving preprocessors
    joblib.dump({'scaler': scaler},
                os.path.join(models_dir, 'preprocessors.pkl'))
    print("Saved: preprocessors.pkl(includes scaler)")

    # Saving individual models
    for model_name, model in trained_models.items():
        try:
            model_type = "ensemble" if model_name in ensemble_models else "base"
            filename   = f"{model_name}_{model_type}_model.pkl"
            joblib.dump(model, os.path.join(models_dir, filename))
            print(f"Saved: {filename}")
        except Exception as e:
            print(f"Saving {model_name} failed: {e}")

    # Metadata JSON
    base_names     = [n for n in trained_models if n not in ensemble_models]
    ensemble_names = list(ensemble_models.keys())
    model_info = {
        "description":            "Trained ML model library (no PCA, no MLP)",
        "creation_date":          datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "preprocessors":          {"scaler": "StandardScaler — for feature standardization"},
        "base_models":            base_names,
        "ensemble_models":        ensemble_names,
        "top_performing_models":  top_models,
        "usage": {
            "1_load_preprocessors": "preprocessors = joblib.load('preprocessors.pkl')",
            "2_load_model":         "model = joblib.load('model_name.pkl')",
            "3_preprocess_data":    "X_scaled = preprocessors['scaler'].transform(X)",
            "4_predict":            "y_pred = model.predict(X_processed)",
        },
        "input_features": {
            "ecfp4_bits":                   config.ECFP4_NBITS,
            "topological_torsion_bits":     config.TT_NBITS,
            "maccs_bits":                   167,
            "total_features_after_scaling": X_scaled_shape[1],
            "final_features":               X_combined_shape[1],
        },
    }
    with open(os.path.join(models_dir, 'models_info.json'), 'w',
              encoding='utf-8') as f:
        json.dump(model_info, f, indent=4, ensure_ascii=False)
    print("Saved: models_info.json")

    # Usage example script
    example_script = '''\
# Model loading and usage example (no PCA, no MLP)
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect, GetMACCSKeysFingerprint
from rdkit.Chem.AtomPairs import Torsions

preprocessors = joblib.load('trained_models/preprocessors.pkl')
scaler = preprocessors['scaler']
model  = joblib.load('trained_models/XGBoost_base_model.pkl')

def process_new_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    ecfp4 = np.array(GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
    tt    = np.zeros(2048)
    for i, val in enumerate(
            Torsions.GetTopologicalTorsionFingerprintAsIntVect(mol)
            .GetNonzeroElements().items()):
        if i < 2048:
            tt[i] = val[1]
    maccs = np.array(GetMACCSKeysFingerprint(mol))
    return np.hstack([ecfp4, tt]), maccs

def predict_molecule(smiles):
    fp, maccs = process_new_molecule(smiles)
    if fp is None:
        return None
    X = np.hstack([scaler.transform(fp.reshape(1, -1)), maccs.reshape(1, -1)])
    return model.predict(X)[0]

if __name__ == "__main__":
    pred = predict_molecule("CCO")
    print(f"Predicted_Value: {pred:.4f}" if pred is not None else "molecule processingfailed")
'''
    with open(os.path.join(models_dir, 'model_usage_example.py'), 'w',
              encoding='utf-8') as f:
        f.write(example_script)
    print("Saved: model_usage_example.py")

    base_cnt     = len(base_names)
    ensemble_cnt = len(ensemble_names)
    print(f"\nModel saving completed → {models_dir}")
    print(f"  base models: {base_cnt}  | ensemble models: {ensemble_cnt}  | Total: {base_cnt+ensemble_cnt} ")


# ── Result Export ──────────────────────────────────────────────────────────────────

def export_results_to_folder(results: dict,
                              detailed_results: dict,
                              best_params: dict,
                              ensemble_models: dict,
                              ensemble_results: dict,
                              top_models: list,
                              y: np.ndarray,
                              X_maccs_shape: tuple,
                              X_combined_shape: tuple,
                              output_dir: str = None):
    """
    Export 10-fold CV summary, per-fold metrics, per-sample predictions, hyperparameters; all reports exported to output_dir.
    """
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    all_results = {**results, **(ensemble_results or {})}

    # 1. Summary statistics CSV
    summary_rows = []
    for model in all_results:
        summary_rows.append({
            'Model':     model,
            'Type':      'Ensemble' if model in ensemble_models else 'Base',
            'Mean_R2':   np.mean(all_results[model]['r2']),
            'Std_R2':    np.std(all_results[model]['r2']),
            'Mean_MAE':  np.mean(all_results[model]['mae']),
            'Std_MAE':   np.std(all_results[model]['mae']),
            'Mean_MSE':  np.mean(all_results[model]['mse']),
            'Std_MSE':   np.std(all_results[model]['mse']),
            'Mean_RMSE': np.mean(all_results[model]['rmse']),
            'Std_RMSE':  np.std(all_results[model]['rmse']),
        })
    (pd.DataFrame(summary_rows)
       .sort_values('Mean_R2', ascending=False)
       .to_csv(os.path.join(out_dir, 'all_models_performance_summary.csv'), index=False))
    print("Exported: all_models_performance_summary.csv")

    # 2. Per-model per-fold results CSV
    for model in all_results:
        fold_rows = [
            {'Fold': f+1,
             'R2':   all_results[model]['r2'][f],
             'MAE':  all_results[model]['mae'][f],
             'MSE':  all_results[model]['mse'][f],
             'RMSE': all_results[model]['rmse'][f]}
            for f in range(len(all_results[model]['r2']))
        ]
        pd.DataFrame(fold_rows).to_csv(
            os.path.join(out_dir, f'{model}_10fold_results.csv'), index=False)
        print(f"Exported: {model}_10fold_results.csv")

    # 3. Detailed prediction results CSV
    for model in detailed_results:
        detail = detailed_results[model]
        pd.DataFrame({
            'Fold':            detail['fold'],
            'True_Value':      detail['y_true'],
            'Predicted_Value': detail['y_pred'],
            'Absolute_Error':  [abs(t - p) for t, p in zip(detail['y_true'], detail['y_pred'])],
            'Squared_Error':   [(t - p)**2 for t, p in zip(detail['y_true'], detail['y_pred'])],
        }).to_csv(os.path.join(out_dir, f'{model}_detailed_predictions.csv'), index=False)
        print(f"Exported: {model}_detailed_predictions.csv")

    # 4. Best hyperparameters JSON
    with open(os.path.join(out_dir, 'all_models_best_hyperparameters.json'), 'w') as f:
        json.dump(best_params, f, indent=4)
    print("Exported: all_models_best_hyperparameters.json")

    # 5. Ensemble model configuration JSON
    if ensemble_results:
        ensemble_info = {
            'top_models':              top_models,
            'ensemble_types':          list(ensemble_models.keys()),
            'base_model_r2_scores':    {m: float(np.mean(results[m]['r2'])) for m in top_models},
            'ensemble_model_r2_scores': {m: float(np.mean(ensemble_results[m]['r2']))
                                         for m in ensemble_results},
        }
        with open(os.path.join(out_dir, 'ensemble_models_info.json'), 'w') as f:
            json.dump(ensemble_info, f, indent=4)
        print("Exported: ensemble_models_info.json")

    # 6. Dataset Information JSON
    dataset_info = {
        'total_samples':                int(len(y)),
        'target_min':                   float(y.min()),
        'target_max':                   float(y.max()),
        'target_mean':                  float(y.mean()),
        'target_std':                   float(y.std()),
        'ecfp4_dimensions':             config.ECFP4_NBITS,
        'topological_torsion_dimensions': config.TT_NBITS,
        'maccs_dimensions':             int(X_maccs_shape[1]),
        'total_feature_dimensions':     int(X_combined_shape[1]),
        'preprocessing':                'StandardScaler only (no PCA)',
        'models_excluded':              'MLP (Multi-Layer Perceptron)',
    }
    with open(os.path.join(out_dir, 'dataset_info.json'), 'w') as f:
        json.dump(dataset_info, f, indent=4)
    print("Exported: dataset_info.json")

    # 7. Comprehensive report TXT
    sorted_models = sorted(all_results, key=lambda x: np.mean(all_results[x]['r2']),
                           reverse=True)
    lines = [
        "=" * 80 + "\n",
        "Molecular Fingerprint Multi-Model Regression Comparison Report (No PCA, No MLP)\n",
        "=" * 80 + "\n\n",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n",
        "=" * 80 + "\nDataset Information\n" + "=" * 80 + "\n",
        f"Total samples: {len(y)}\n",
        f"Target value range: [{y.min():.4f}, {y.max():.4f}]\n",
        f"Target value mean: {y.mean():.4f}\n",
        f"Target value std: {y.std():.4f}\n",
        f"ECFP4 dimensions: {config.ECFP4_NBITS}\n",
        f"Topological torsion fingerprint dimensions: {config.TT_NBITS}\n",
        f"MACCS keys dimensions: {X_maccs_shape[1]}\n",
        f"Total feature dimensions: {X_combined_shape[1]}\n\n",
    ]

    if ensemble_results:
        lines += ["=" * 80 + "\nEnsemble Model Information\n" + "=" * 80 + "\n",
                  f"Based on top  {config.TOP_N_MODELS}  models for ensembling:\n"]
        for i, m in enumerate(top_models, 1):
            lines.append(f"  {i}. {m} (R²={np.mean(results[m]['r2']):.4f})\n")
        lines.append("\n")

    lines += ["=" * 80 + "\nModel Performance Comparison (sorted by R²)\n" + "=" * 80 + "\n\n"]
    for rank, model in enumerate(sorted_models, 1):
        mtype = "[Ensemble]" if model in ensemble_models else "[Base]"
        lines += [
            f"[Rank #{rank}] {model} {mtype}\n",
            "-" * 80 + "\n",
            f"R²: {np.mean(all_results[model]['r2']):.4f} ± {np.std(all_results[model]['r2']):.4f}\n",
            f"MAE:  {np.mean(all_results[model]['mae']):.4f} ± {np.std(all_results[model]['mae']):.4f}\n",
            f"MSE:  {np.mean(all_results[model]['mse']):.4f} ± {np.std(all_results[model]['mse']):.4f}\n",
            f"RMSE: {np.mean(all_results[model]['rmse']):.4f} ± {np.std(all_results[model]['rmse']):.4f}\n\n",
        ]

    with open(os.path.join(out_dir, 'comprehensive_model_report.txt'), 'w',
              encoding='utf-8') as f:
        f.writelines(lines)
    print("Exported: comprehensive_model_report.txt")

    print(f"\nAll results successfully exported to '{out_dir}'  folder!")
