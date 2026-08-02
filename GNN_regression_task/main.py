import time
import traceback
import warnings

import optuna
from optuna.samplers import TPESampler

warnings.filterwarnings('ignore')

from config import config
from dataset import EnhancedMolecularDataset
from cross_validation import cv_objective, train_with_cross_validation_only
from saving import save_all_results
from plotting import plot_comprehensive_results_cv_only


def main():
    print("Starting construction of enhanced GNN regression model (with spatial coordinates, cross-validation only)...")
    print(f"Device used       : {config.device}")
    print(f"Loss function     : {config.loss_type}")
    print(f"Scaler type       : {config.scaler_type}")
    print(f"Spatial coords    : {'Used' if config.use_spatial_coords else 'Not used'}")
    print(f"Normalize coords  : {'Yes' if config.normalize_coords else 'No'}")
    
    if config.remove_outliers:
        print(f"Outlier removal   : Enabled (method={config.outlier_method}, "
              f"threshold={config.outlier_threshold})")
    else:
        print("Outlier removal   : Disabled (keeping all original data)")
        
    print("Key features:")
    print("  - Use all data for 10-fold cross-validation")
    print("  - Retain spatial coordinates (x, y, z) as node features")
    print("  - Fit scaler independently for each fold's training set to eliminate data leakage")
    print("  - Save all N-fold models and their respective scalers to support ensemble inference")

    try:
        # ── 1. Data Loading ───────────────────────────────────────────
        dataset = EnhancedMolecularDataset(config.data_dir, config.mapping_csv)
        # [Modified] Centrally controlled by config.remove_outliers, no longer hardcoded
        molecule_data_list = dataset.create_dataset(
            remove_outliers=config.remove_outliers
        )

        if not molecule_data_list:
            print("Error: No valid data found")
            return

        pyg_data_list = []
        for mol_data in molecule_data_list:
            try:
                pyg_data_list.append(dataset.create_pyg_data(mol_data))
            except Exception as e:
                print(f"Error converting data: {e}")

        if not pyg_data_list:
            print("Error: No successfully converted data")
            return

        print(f"\nFinal Dataset: {len(pyg_data_list)} molecules (all used for cross-validation)")

        sample_data      = pyg_data_list[0]
        node_feature_dim = sample_data.x.shape[1]
        edge_feature_dim = (sample_data.edge_attr.shape[1]
                            if sample_data.edge_attr.numel() > 0 else 0)
        print(f"Node feature dim: {node_feature_dim} (includes spatial coordinates)")
        print(f"Edge feature dim: {edge_feature_dim}")

        # ── 2. Optuna Hyperparameter Search ──────────────────────────────────
        print(f"\nStarting Optuna hyperparameter optimization ({config.n_folds}-fold cross-validation)...")
        study = optuna.create_study(
            direction  = 'maximize',
            sampler    = TPESampler(seed=config.random_state),
            study_name = config.study_name,
            pruner     = optuna.pruners.MedianPruner(
                             n_startup_trials=5, n_warmup_steps=8),
        )

        start_time = time.time()
        study.optimize(
            lambda trial: cv_objective(
                trial, molecule_data_list,
                node_feature_dim, edge_feature_dim, dataset
            ),
            n_trials          = config.n_trials,
            timeout           = config.optuna_timeout,
            show_progress_bar = True,
        )
        optimization_time = time.time() - start_time

        print(f"\nOptuna optimization complete, time elapsed: {optimization_time/60:.2f} minutes")
        print(f"Best CV R²: {study.best_value:.4f}")
        print("Best hyperparameters:")
        for k, v in study.best_params.items():
            print(f"  {k}: {v}")

        # ── 3. Full Cross-Validation with Best Parameters ──────────────────────────────
        print(f"\nPerforming {config.n_folds}-fold cross-validation with best parameters (final training)...")
        cv_results = train_with_cross_validation_only(
            molecule_data_list, study.best_params,
            node_feature_dim, edge_feature_dim, dataset
        )

        # ── 4. Save Results ───────────────────────────────────────────
        print("\nSaving results...")
        save_all_results(
            cv_results        = cv_results,
            study             = study,
            node_feature_dim  = node_feature_dim,
            edge_feature_dim  = edge_feature_dim,
            dataset           = dataset,
            optimization_time = optimization_time,
        )

        # ── 5. Visualization ─────────────────────────────────────────────
        try:
            plot_comprehensive_results_cv_only(
                dataset, study, cv_results, study.best_params
            )
            print("Result charts generated successfully")
        except Exception as e:
            print(f"Error plotting results: {e}")

        # ── 6. Final Console Summary ─────────────────────────────────────
        print(f"\n=== Final Summary (with spatial coordinates, CV only) ===")
        print(f"Enhanced Model Features:")
        print(f"  GNN Type                 : {study.best_params.get('gnn_type', 'N/A')}")
        print(f"  Use Spatial Coords       : {'Yes' if config.use_spatial_coords else 'No'}")
        print(f"  Coords Normalized        : {'Yes' if config.normalize_coords else 'No'}")
        
        # [New] Output outlier strategy in summary
        if config.remove_outliers:
            print(f"  Outlier Removal          : Yes (method={config.outlier_method}, "
                  f"threshold={config.outlier_threshold})")
        else:
            print(f"  Outlier Removal          : No (keeping all original data)")
            
        print(f"  Use Global Attention     : {study.best_params.get('use_global_attention', 'N/A')}")
        print(f"  Use MLP Message Passing  : {study.best_params.get('use_mlp_message_passing', 'N/A')}")
        print(f"  Global Attention Layers  : {study.best_params.get('global_attention_layers', 'N/A')}")

        print(f"\nCross-Validation Performance Metrics:")
        print(f"  Mean R² per fold  : {cv_results['cv_mean_r2']:.4f} ± {cv_results['cv_std_r2']:.4f}")
        print(f"  Mean MAE per fold : {cv_results['cv_mean_mae']:.4f} ± {cv_results['cv_std_mae']:.4f}")
        print(f"  Mean RMSE per fold: {cv_results['cv_mean_rmse']:.4f} ± {cv_results['cv_std_rmse']:.4f}")

        om = cv_results['overall_cv_metrics']
        print(f"\nOverall Cross-Validation Performance:")
        print(f"  Overall R²  : {om['r2']:.4f}")
        print(f"  Overall MAE : {om['mae']:.4f}")
        print(f"  Overall RMSE: {om['rmse']:.4f}")
        print(f"  Overall MSE : {om['mse']:.4f}")

        print(f"\nDataset Statistics:")
        print(f"  Total Molecules    : {cv_results['total_data_size']}")
        print(f"  Node Feature Dim   : {node_feature_dim} (incl. x, y, z)")
        print(f"  Edge Feature Dim   : {edge_feature_dim}")
        print(f"  Target Mean        : {dataset.target_stats.get('mean', 'N/A'):.4f}")
        print(f"  Target Std Dev     : {dataset.target_stats.get('std', 'N/A'):.4f}")

        print(f"\nModel Evaluation Notes:")
        print(f"  - All {cv_results['total_data_size']} molecules participated in {config.n_folds}-fold CV")
        print(f"  - 90% Train / 10% Val per fold, with scalers independently fitted")
        print(f"  - All {len(cv_results['models'])} fold models and their respective scalers saved for ensemble inference")
        print(f"  - Overall performance calculated based on validation predictions across all folds; no independent test set")

    except Exception as e:
        print(f"Program execution error: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()