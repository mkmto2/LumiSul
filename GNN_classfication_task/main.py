import time
import warnings
import numpy as np
import pandas as pd
import torch
import optuna
from optuna.samplers import TPESampler

from config import config
from dataset import EnhancedMolecularDataset
from optimization import cv_objective, train_with_cross_validation_only
from visualization import plot_comprehensive_results_cv_only

warnings.filterwarnings('ignore')


def main():
    print("Starting the construction of the Enhanced GNN Classification Model (with spatial coordinates, CV-only version)...")
    print(f"Device             : {config.device}")
    print(f"Loss Function      : {config.loss_type}")
    print(f"Normalization Type : {config.scaler_type} (node/edge features)")
    print(f"Number of Classes  : {config.n_classes}")
    print(f"Use Binning        : {config.use_label_bins}")
    print(f"Class Weights      : {config.use_class_weights}")
    print(f"Spatial Coordinates: {'Used' if config.use_spatial_coords else 'Not Used'}")
    print(f"Coordinate Norm    : {'Yes' if config.normalize_coords else 'No'}")

    try:
        dataset            = EnhancedMolecularDataset(config.data_dir, config.mapping_csv)
        molecule_data_list = dataset.create_dataset(remove_outliers=config.remove_outliers)

        if len(molecule_data_list) == 0:
            print("Error: No valid data found.")
            return

        # Used only for inferring feature dimensions
        pyg_data_list = []
        for mol_data in molecule_data_list:
            try:
                pyg_data_list.append(dataset.create_pyg_data(mol_data))
            except Exception as e:
                print(f"Error during data conversion: {e}")

        if len(pyg_data_list) == 0:
            print("Error: No data was successfully converted.")
            return

        print(f"Final Dataset: {len(pyg_data_list)} molecules (all used for cross-validation)")

        sample_data      = pyg_data_list[0]
        node_feature_dim = sample_data.x.shape[1]
        edge_feature_dim = (sample_data.edge_attr.shape[1]
                            if sample_data.edge_attr.numel() > 0 else 0)
        print(f"Node Feature Dimension: {node_feature_dim} (including spatial coordinates)")
        print(f"Edge Feature Dimension: {edge_feature_dim}")

        # ---------- Optuna Hyperparameter Optimization ----------
        print(f"\nStarting Optuna hyperparameter optimization ({config.n_folds}-fold Stratified Cross-Validation)...")

        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=config.random_state),
            study_name=config.study_name,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=8)
        )

        start_time = time.time()
        study.optimize(
            lambda trial: cv_objective(
                trial, molecule_data_list, node_feature_dim, edge_feature_dim, dataset),
            n_trials=config.n_trials,
            timeout=config.optuna_timeout,
            show_progress_bar=True
        )
        optimization_time = time.time() - start_time

        print(f"\nOptuna optimization completed, time elapsed: {optimization_time/60:.2f} minutes")
        print(f"Best CV F1-macro: {study.best_value:.4f}")
        print("Best Hyperparameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")

        # ---------- Full CV Training Under Best Parameters ----------
        print(f"\nPerforming full {config.n_folds}-fold Stratified Cross-Validation using the best parameters (final training)...")
        cv_results = train_with_cross_validation_only(
            molecule_data_list, study.best_params,
            node_feature_dim, edge_feature_dim, dataset)

        # ---------- Save Results ----------
        print("\nSaving results...")
        try:
            ov_preds   = cv_results['overall_cv_metrics']['predictions']
            ov_targets = cv_results['overall_cv_metrics']['targets']
            if ov_preds and ov_targets:
                ov_arr = np.array(ov_targets)
                pd_arr = np.array(ov_preds)
                pd.DataFrame({
                    'True_Class':      ov_arr,
                    'Predicted_Class': pd_arr,
                    'Correct':         (ov_arr == pd_arr).astype(int)
                }).to_csv('enhanced_gnn_cls_cv_overall_predictions.csv', index=False)
                print("Overall cross-validation predictions saved.")

                cm = cv_results['overall_cv_metrics']['confusion_matrix']
                pd.DataFrame(cm,
                             index=[f'True_{i}' for i in range(config.n_classes)],
                             columns=[f'Pred_{i}' for i in range(config.n_classes)]
                             ).to_csv('enhanced_gnn_cls_cv_confusion_matrix.csv')
                print("Confusion matrix saved.")
            else:
                print("Warning: No valid overall prediction results found.")

            pd.DataFrame([{
                'cv_mean_f1_macro':    cv_results['cv_mean_f1_macro'],
                'cv_std_f1_macro':     cv_results['cv_std_f1_macro'],
                'cv_mean_acc':         cv_results['cv_mean_acc'],
                'cv_std_acc':          cv_results['cv_std_acc'],
                'cv_mean_f1_weighted': cv_results['cv_mean_f1_weighted'],
                'cv_std_f1_weighted':  cv_results['cv_std_f1_weighted'],
                'overall_accuracy':    cv_results['overall_cv_metrics']['accuracy'],
                'overall_f1_macro':    cv_results['overall_cv_metrics']['f1_macro'],
                'overall_f1_weighted': cv_results['overall_cv_metrics']['f1_weighted'],
                'total_data_size':     cv_results['total_data_size'],
                'n_classes':           config.n_classes,
                'node_feature_dim':    node_feature_dim,
                'uses_spatial_coords': config.use_spatial_coords,
                'use_class_weights':   config.use_class_weights,
                'optimization_time_minutes': optimization_time / 60,
                **study.best_params
            }]).to_csv('enhanced_gnn_cls_cv_summary.csv', index=False)
            print("Cross-validation summary saved.")

            pd.DataFrame([{
                'fold':            r['fold'],
                'best_val_f1_macro':    r['best_val_f1_macro'],
                'best_val_acc':         r['best_val_acc'],
                'best_val_f1_weighted': r['best_val_f1_weighted'],
                'final_epoch':     len(r['train_losses']),
                'val_samples':     len(r.get('val_indices', []))
            } for r in cv_results['fold_results']]
            ).to_csv('enhanced_gnn_cls_cv_fold_details.csv', index=False)
            print("Fold details saved.")

            if hasattr(study, 'trials_dataframe'):
                try:
                    study.trials_dataframe().to_csv(
                        'enhanced_gnn_cls_cv_optuna_trials.csv', index=False)
                    print("Optuna trial results saved.")
                except Exception as e:
                    print(f"Failed to save Optuna trial results: {e}")

            if cv_results['models']:
                fold_scalers_list = cv_results.get('fold_scalers', [])
                fold_results_list = cv_results.get('fold_results', [])
                fold_models = []
                for i, mdl in enumerate(cv_results['models']):
                    sc = fold_scalers_list[i] if i < len(fold_scalers_list) else {
                        'scaler_nodes': dataset.scaler_nodes,
                        'scaler_edges': dataset.scaler_edges,
                        'scaler_coords': dataset.scaler_coords,
                    }
                    res = fold_results_list[i] if i < len(fold_results_list) else {}
                    fold_models.append({
                        'fold':            res.get('fold', i + 1),
                        'model_state_dict': mdl.state_dict(),
                        'scaler_nodes':    sc['scaler_nodes'],
                        'scaler_edges':    sc['scaler_edges'],
                        'scaler_coords':   sc['scaler_coords'],
                        'val_f1_macro':    res.get('best_val_f1_macro', 0.0),
                        'val_acc':         res.get('best_val_acc', 0.0),
                        'val_f1_weighted': res.get('best_val_f1_weighted', 0.0),
                        'val_indices':     res.get('val_indices', []),
                    })

                torch.save({
                    'model_state_dict':    cv_results['models'][-1].state_dict(),
                    'model_config':        study.best_params,
                    'node_feature_dim':    node_feature_dim,
                    'edge_feature_dim':    edge_feature_dim,
                    'num_classes':         config.n_classes,
                    'uses_spatial_coords': config.use_spatial_coords,
                    'scaler_nodes':        fold_models[-1]['scaler_nodes'],
                    'scaler_edges':        fold_models[-1]['scaler_edges'],
                    'scaler_coords':       fold_models[-1]['scaler_coords'],
                    'fold_models':         fold_models,
                    'cv_mean_f1_macro':    cv_results['cv_mean_f1_macro'],
                    'cv_std_f1_macro':     cv_results['cv_std_f1_macro'],
                    'cv_mean_acc':         cv_results['cv_mean_acc'],
                    'cv_std_acc':          cv_results['cv_std_acc'],
                    'overall_cv_metrics':  {
                        k: v for k, v in cv_results['overall_cv_metrics'].items()
                        if k != 'confusion_matrix'
                    },
                }, 'enhanced_gnn_cls_cv_final_model.pth')
                print(f"Final model saved (Total: {len(fold_models)} folds).")
            else:
                print("Warning: No valid model available to save.")

        except Exception as e:
            print(f"Error occurred while saving results: {e}")
            import traceback
            traceback.print_exc()

        # ---------- Plotting ----------
        try:
            plot_comprehensive_results_cv_only(
                dataset, study, cv_results, study.best_params)
            print("Result charts successfully generated.")
        except Exception as e:
            print(f"Error occurred during plotting: {e}")

        # ---------- Final Summary Print ----------
        print(f"\n=== Final Summary (Classification Model | With Spatial Coords | CV-only) ===")
        print(f"Model Configuration:")
        print(f"  GNN Type                : {study.best_params.get('gnn_type', 'N/A')}")
        print(f"  Number of Classes       : {config.n_classes}")
        print(f"  Use Spatial Coordinates : {config.use_spatial_coords}")
        print(f"  Coordinate Normalization: {config.normalize_coords}")
        print(f"  Use Class Weights       : {config.use_class_weights}")
        print(f"  Global Attention        : {study.best_params.get('use_global_attention', 'N/A')}")
        print(f"  MLP Message Passing     : {study.best_params.get('use_mlp_message_passing', 'N/A')}")

        print(f"\nCross-Validation Metrics:")
        print(f"  Accuracy    : {cv_results['cv_mean_acc']:.4f} ± {cv_results['cv_std_acc']:.4f}")
        print(f"  F1-macro    : {cv_results['cv_mean_f1_macro']:.4f} ± {cv_results['cv_std_f1_macro']:.4f}")
        print(f"  F1-weighted : {cv_results['cv_mean_f1_weighted']:.4f} ± {cv_results['cv_std_f1_weighted']:.4f}")

        print(f"\nOverall CV Performance:")
        om = cv_results['overall_cv_metrics']
        print(f"  Accuracy    : {om['accuracy']:.4f}")
        print(f"  F1-macro    : {om['f1_macro']:.4f}")
        print(f"  F1-weighted : {om['f1_weighted']:.4f}")

        print(f"\nDataset Statistics:")
        print(f"  Total Molecules         : {cv_results['total_data_size']}")
        print(f"  Node Feature Dimension  : {node_feature_dim} (including x,y,z coordinates)")
        print(f"  Edge Feature Dimension  : {edge_feature_dim}")
        print(f"  Class Distribution      : { {k: dataset.class_counts.get(k, 0) for k in sorted(dataset.class_counts)} }")

        print(f"\nModel Evaluation Notes:")
        print(f"  - Evaluated using data from all {cv_results['total_data_size']} molecules.")
        print(f"  - Validated via {config.n_folds}-fold Stratified Cross-Validation (StratifiedKFold).")
        print(f"  - Each fold splits into 90% Training / 10% Validation; validation set scalers are never fitted.")
        print(f"  - Early stopping is triggered when val_f1_macro fails to improve for {config.patience} consecutive epochs.")
        print(f"  - Overall performance is computed by aggregating validation predictions across all folds.")

    except Exception as e:
        print(f"Program execution failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()