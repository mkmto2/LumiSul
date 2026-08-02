"""
main.py
-------
Entry point: chains data loading → fingerprint generation → hyperparameter optimization → base model evaluation
        → ensemble model construction & evaluation → SHAP analysis → saving → visualization.

Usage:
    python main.py
Or modify CSV_FILE_PATH / N_TRIALS in config.py and run directly.
"""

import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

import config
from dataset import load_data, process_fingerprints
from optimization import optimize_hyperparameters
from evaluation import (final_evaluation, build_ensemble_models,
                         evaluate_ensemble_models)
from shap_analysis import perform_shap_analysis
from saving import save_trained_models, export_results_to_folder
from plotting import visualize_results


def main(csv_path: str = None, n_trials: int = None):
    csv_path = csv_path or config.CSV_FILE_PATH
    n_trials = n_trials or config.N_TRIALS

    print("=" * 80)
    print("Molecular Fingerprint Multi-Model Regression Comparison Pipeline (No PCA, No MLP)")
    print("=" * 80)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 1. Load data
    df = load_data(csv_path)
    if df is None:
        return

    # 2. Process molecular fingerprints
    X_combined, X_scaled, X_maccs, y, scaler, feature_names = (
        process_fingerprints(df)
    )
    if X_combined is None:
        return

    # 3. Hyperparameter optimization (directly maximize R², no negation)
    best_params = optimize_hyperparameters(X_combined, y, n_trials=n_trials)

    # 4. Base model 10-fold evaluation
    results, detailed_results, trained_models = (
        final_evaluation(X_combined, y, best_params)
    )

    # 5. Build ensemble models
    ensemble_models, top_models = build_ensemble_models(best_params, results)

    # 6. Ensemble model evaluation
    ensemble_results = evaluate_ensemble_models(
        X_combined, y, ensemble_models, detailed_results, trained_models
    )

    # 7. SHAP analysis
    perform_shap_analysis(
        trained_models  = trained_models,
        X_combined      = X_combined,
        X_scaled_dim    = X_scaled.shape[1],
        feature_names   = feature_names,
        output_dir      = config.OUTPUT_DIR,
    )

    # 8. Save models
    save_trained_models(
        trained_models    = trained_models,
        ensemble_models   = ensemble_models,
        top_models        = top_models,
        scaler            = scaler,
        X_combined_shape  = X_combined.shape,
        X_scaled_shape    = X_scaled.shape,
        output_dir        = config.OUTPUT_DIR,
    )

    # 9. Export result files
    export_results_to_folder(
        results          = results,
        detailed_results = detailed_results,
        best_params      = best_params,
        ensemble_models  = ensemble_models,
        ensemble_results = ensemble_results,
        top_models       = top_models,
        y                = y,
        X_maccs_shape    = X_maccs.shape,
        X_combined_shape = X_combined.shape,
        output_dir       = config.OUTPUT_DIR,
    )

    # 10. Visualization
    visualize_results(
        results          = results,
        ensemble_results = ensemble_results,
        detailed_results = detailed_results,
        ensemble_models  = ensemble_models,
        top_models       = top_models,
        output_dir       = config.OUTPUT_DIR,
    )

    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print("All tasks completed!")
    print("=" * 80)


if __name__ == "__main__":
    main(csv_path="Documents/F.csv", n_trials=120)
