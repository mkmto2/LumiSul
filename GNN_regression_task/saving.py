
import numpy as np
import pandas as pd
import torch

from config import config


def save_all_results(cv_results: dict, study, node_feature_dim: int,
                     edge_feature_dim: int, dataset,
                     optimization_time: float):
    """Write all results to disk."""
    try:
        # 1. Overall Predictions CSV
        ot = cv_results['overall_cv_metrics']['targets']
        op = cv_results['overall_cv_metrics']['predictions']

        if ot and op:
            ot_arr = np.array(ot)
            op_arr = np.array(op)
            pd.DataFrame({
                'True_Values':      ot_arr,
                'Predicted_Values': op_arr,
                'Absolute_Error':   np.abs(ot_arr - op_arr),
                'Relative_Error':   np.abs(ot_arr - op_arr) / (np.abs(ot_arr) + 1e-8),
            }).to_csv('enhanced_gnn_cv_only_with_coords_overall_predictions.csv',
                      index=False)
            print("Overall cross-validation predictions saved successfully.")
        else:
            print("Warning: No valid overall cross-validation results to save.")

        # 2. Summary Statistics CSV
        pd.DataFrame([{
            'cv_mean_r2':         cv_results['cv_mean_r2'],
            'cv_std_r2':          cv_results['cv_std_r2'],
            'cv_mean_mae':        cv_results['cv_mean_mae'],
            'cv_std_mae':         cv_results['cv_std_mae'],
            'cv_mean_rmse':       cv_results['cv_mean_rmse'],
            'cv_std_rmse':        cv_results['cv_std_rmse'],
            'overall_cv_r2':      cv_results['overall_cv_metrics']['r2'],
            'overall_cv_mae':     cv_results['overall_cv_metrics']['mae'],
            'overall_cv_rmse':    cv_results['overall_cv_metrics']['rmse'],
            'overall_cv_mse':     cv_results['overall_cv_metrics']['mse'],
            'total_data_size':    cv_results['total_data_size'],
            'node_feature_dim':   node_feature_dim,
            'uses_spatial_coords': config.use_spatial_coords,
            'coords_normalized':   config.normalize_coords,
            'remove_outliers':     config.remove_outliers,
            'outlier_method':      config.outlier_method if config.remove_outliers else 'N/A',
            'outlier_threshold':   config.outlier_threshold if config.remove_outliers else 'N/A',
            'optimization_time_minutes': optimization_time / 60,
            **study.best_params,
        }]).to_csv('enhanced_gnn_cv_only_with_coords_summary.csv', index=False)
        print("Cross-validation summary statistics saved successfully.")

        # 3. Fold Details CSV
        pd.DataFrame([{
            'fold':               r['fold'],
            'best_val_r2':        r['best_val_r2'],
            'best_val_mae':       r['best_val_mae'],
            'best_val_rmse':      r['best_val_rmse'],
            'final_epoch':        len(r['train_losses']),
            'validation_samples': len(r.get('val_indices', [])),
        } for r in cv_results['fold_results']]).to_csv(
            'enhanced_gnn_cv_only_with_coords_fold_details.csv', index=False)
        print("Fold details saved successfully.")

        # 4. Optuna Trials History CSV
        try:
            study.trials_dataframe().to_csv(
                'enhanced_gnn_cv_only_with_coords_optuna_trials.csv', index=False)
            print("Optuna trials history saved successfully.")
        except Exception as e:
            print(f"Failed to save Optuna trials history: {e}")

        # 5. Model Weights (All N folds + Independent scalers per fold)
        if cv_results['models']:
            try:
                fold_scalers_list = cv_results.get('fold_scalers', [])
                fold_results_list = cv_results.get('fold_results', [])

                fold_models = []
                for i, model in enumerate(cv_results['models']):
                    # Prioritize using the specific fold's scaler stored in fold_scalers,
                    # fallback to dataset's current scaler (backward compatibility)
                    scalers_i = (fold_scalers_list[i]
                                 if i < len(fold_scalers_list)
                                 else {
                                     'scaler_nodes':  dataset.scaler_nodes,
                                     'scaler_edges':  dataset.scaler_edges,
                                     'scaler_coords': dataset.scaler_coords,
                                     'scaler_target': dataset.scaler_target,
                                 })
                    result_i = fold_results_list[i] if i < len(fold_results_list) else {}

                    fold_models.append({
                        'fold':              result_i.get('fold', i + 1),
                        'model_state_dict':  model.state_dict(),
                        'scaler_nodes':      scalers_i['scaler_nodes'],
                        'scaler_edges':      scalers_i['scaler_edges'],
                        'scaler_coords':     scalers_i['scaler_coords'],
                        'scaler_target':     scalers_i['scaler_target'],
                        'val_r2':            result_i.get('best_val_r2'),
                        'val_mae':           result_i.get('best_val_mae'),
                        'val_rmse':          result_i.get('best_val_rmse'),
                        'val_indices':       result_i.get('val_indices', []),
                    })

                torch.save({
                    # Keep the last fold at the top level for backward compatibility with older loading scripts
                    'model_state_dict': cv_results['models'][-1].state_dict(),
                    'model_config':     study.best_params,
                    'node_feature_dim': node_feature_dim,
                    'edge_feature_dim': edge_feature_dim,
                    'uses_spatial_coords': config.use_spatial_coords,
                    'coords_normalized':   config.normalize_coords,
                    'scaler_nodes':  fold_models[-1]['scaler_nodes'],
                    'scaler_edges':  fold_models[-1]['scaler_edges'],
                    'scaler_coords': fold_models[-1]['scaler_coords'],
                    'scaler_target': fold_models[-1]['scaler_target'],
                    # All N-fold models + their respective scalers + CV metrics (for ensemble inference)
                    'fold_models':    fold_models,
                    'cv_mean_r2':     cv_results['cv_mean_r2'],
                    'cv_std_r2':      cv_results['cv_std_r2'],
                    'cv_mean_mae':    cv_results['cv_mean_mae'],
                    'cv_std_mae':     cv_results['cv_std_mae'],
                    'cv_mean_rmse':   cv_results['cv_mean_rmse'],
                    'cv_std_rmse':    cv_results['cv_std_rmse'],
                    'overall_cv_metrics': cv_results['overall_cv_metrics'],
                    'cv_results':     cv_results,
                }, 'enhanced_gnn_cv_only_with_coords_final_model.pth')

                print(f"Final model saved (contains all {len(fold_models)} fold models, their scalers, and CV metrics).")
                print("Tip: When loading, use checkpoint['fold_models'][i] to fetch the i-th fold's")
                print("     model_state_dict / scaler_* / val_r2 / val_mae / val_rmse")

            except Exception as e:
                print(f"Failed to save the final model checkpoint: {e}")
        else:
            print("Warning: No valid models available to save.")

    except Exception as e:
        print(f"Error occurred while saving results: {e}")
        import traceback; traceback.print_exc()
