import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

from config import config


def plot_comprehensive_results_cv_only(dataset, optimization_study,
                                        cv_results: dict, best_params: dict):
    try:
        plt.style.use('default')
        fig = plt.figure(figsize=(30, 24))

        # ── 1. Target Value Distribution ──────────────────────────
        plt.subplot(5, 6, 1)
        try:
            raw_targets = dataset.target_stats.get('_raw_targets') if dataset.target_stats else None
            if raw_targets and len(raw_targets) > 0:
                plt.hist(raw_targets, bins=30, alpha=0.7, edgecolor='black')
                plt.xlabel('Target Values')
                plt.ylabel('Frequency')
                plt.title('Target Distribution')
                plt.axvline(np.mean(raw_targets), color='red', linestyle='--',
                            label=f'Mean: {np.mean(raw_targets):.2f}')
                plt.legend()
            else:
                plt.text(0.5, 0.5, 'No target data', ha='center', va='center',
                         transform=plt.gca().transAxes)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 2. Optuna Optimization History ─────────────────────────────
        plt.subplot(5, 6, 2)
        try:
            if hasattr(optimization_study, 'trials'):
                vals = [t.value for t in optimization_study.trials
                        if t.value is not None]
                if vals:
                    plt.plot(vals, 'o-', alpha=0.7)
                    plt.xlabel('Trial')
                    plt.ylabel('CV R² Score')
                    plt.title('Optuna Optimization History')
                    plt.grid(True, alpha=0.3)
                else:
                    plt.text(0.5, 0.5, 'No valid trials', ha='center', va='center',
                             transform=plt.gca().transAxes)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 3. Validation R² per Fold Bar Chart ─────────────────────────────
        fold_r2_scores   = [r['best_val_r2']   for r in cv_results['fold_results']
                            if r['best_val_r2'] > -1.0]
        fold_mae_scores  = [r['best_val_mae']  for r in cv_results['fold_results']
                            if r['best_val_mae'] != float('inf')]
        fold_rmse_scores = [r['best_val_rmse'] for r in cv_results['fold_results']
                            if r['best_val_rmse'] != float('inf')]

        plt.subplot(5, 6, 3)
        try:
            if fold_r2_scores:
                bars = plt.bar(range(1, len(fold_r2_scores)+1), fold_r2_scores,
                               alpha=0.7, color='skyblue', edgecolor='black')
                plt.axhline(cv_results['cv_mean_r2'], color='red', linestyle='--',
                            label=f'Mean: {cv_results["cv_mean_r2"]:.4f}')
                for bar, v in zip(bars, fold_r2_scores):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                             f'{v:.3f}', ha='center', va='bottom', fontsize=8)
                plt.xlabel('Fold');  plt.ylabel('Validation R²')
                plt.title('Cross-Validation R² Scores\n(with Spatial Coords)')
                plt.legend();  plt.grid(True, alpha=0.3)
                plt.ylim(min(fold_r2_scores)-0.05, max(fold_r2_scores)+0.1)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 4. Validation MAE per Fold Bar Chart ────────────────────────────────────
        plt.subplot(5, 6, 4)
        try:
            if fold_mae_scores:
                bars = plt.bar(range(1, len(fold_mae_scores)+1), fold_mae_scores,
                               alpha=0.7, color='lightcoral', edgecolor='black')
                mean_mae = cv_results.get('cv_mean_mae', np.mean(fold_mae_scores))
                plt.axhline(mean_mae, color='darkred', linestyle='--',
                            label=f'Mean MAE: {mean_mae:.4f}')
                for bar, v in zip(bars, fold_mae_scores):
                    plt.text(bar.get_x() + bar.get_width()/2,
                             bar.get_height() + max(fold_mae_scores)*0.01,
                             f'{v:.3f}', ha='center', va='bottom', fontsize=8)
                plt.xlabel('Fold');  plt.ylabel('Validation MAE')
                plt.title('Cross-Validation MAE Scores')
                plt.legend();  plt.grid(True, alpha=0.3)
                plt.ylim(0, max(fold_mae_scores)*1.15)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 5. Validation RMSE per Fold Bar Chart ───────────────────────────────────
        plt.subplot(5, 6, 5)
        try:
            if fold_rmse_scores:
                bars = plt.bar(range(1, len(fold_rmse_scores)+1), fold_rmse_scores,
                               alpha=0.7, color='lightgreen', edgecolor='black')
                mean_rmse = cv_results.get('cv_mean_rmse', np.mean(fold_rmse_scores))
                plt.axhline(mean_rmse, color='darkgreen', linestyle='--',
                            label=f'Mean RMSE: {mean_rmse:.4f}')
                for bar, v in zip(bars, fold_rmse_scores):
                    plt.text(bar.get_x() + bar.get_width()/2,
                             bar.get_height() + max(fold_rmse_scores)*0.01,
                             f'{v:.3f}', ha='center', va='bottom', fontsize=8)
                plt.xlabel('Fold');  plt.ylabel('Validation RMSE')
                plt.title('Cross-Validation RMSE Scores')
                plt.legend();  plt.grid(True, alpha=0.3)
                plt.ylim(0, max(fold_rmse_scores)*1.15)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 6. Overall CV Predictions vs True Values ─────────────────────────────
        plt.subplot(5, 6, 6)
        try:
            ot = cv_results['overall_cv_metrics']['targets']
            op = cv_results['overall_cv_metrics']['predictions']
            if ot and op:
                plt.scatter(ot, op, alpha=0.6, s=30)
                lo = min(min(ot), min(op))
                hi = max(max(ot), max(op))
                plt.plot([lo, hi], [lo, hi], 'r--', label='Perfect Prediction')
                plt.xlabel('True Values');  plt.ylabel('Predicted Values')
                plt.title(f'Overall CV: R² = {cv_results["overall_cv_metrics"]["r2"]:.4f}'
                          f'\n(with Spatial Coords)')
                slope, intercept, *_ = scipy_stats.linregress(ot, op)
                line = np.array(ot) * slope + intercept
                plt.plot(ot, line, 'g-', alpha=0.8,
                         label=f'Fitted (slope={slope:.3f})')
                plt.legend();  plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 7. Residual Plot ─────────────────────────────────────────────
        plt.subplot(5, 6, 7)
        try:
            ot = cv_results['overall_cv_metrics']['targets']
            op = cv_results['overall_cv_metrics']['predictions']
            if ot and op:
                residuals = np.array(ot) - np.array(op)
                plt.scatter(op, residuals, alpha=0.6, s=30)
                plt.axhline(y=0, color='r', linestyle='--')
                std2 = 2 * np.std(residuals)
                plt.axhline( std2, color='orange', linestyle=':', alpha=0.7,
                             label=f'±2σ ({std2:.3f})')
                plt.axhline(-std2, color='orange', linestyle=':', alpha=0.7)
                plt.xlabel('Predicted Values');  plt.ylabel('Residuals')
                plt.title('Overall CV Residual Plot')
                plt.legend();  plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        colors = plt.cm.tab10(np.linspace(0, 1, 10))

        # ── 8. Training Loss (First 5 Folds) ────────────────────────────────────
        plt.subplot(5, 6, 8)
        try:
            for i, result in enumerate(cv_results['fold_results'][:5]):
                if result['train_losses']:
                    plt.plot(range(1, len(result['train_losses'])+1),
                             result['train_losses'], color=colors[i],
                             alpha=0.7, label=f'Fold {result["fold"]}')
            plt.xlabel('Epoch');  plt.ylabel('Training Loss')
            plt.title('Training Loss Curves (First 5 Folds)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 9. Validation Loss (First 5 Folds) ────────────────────────────────────
        plt.subplot(5, 6, 9)
        try:
            for i, result in enumerate(cv_results['fold_results'][:5]):
                if result['val_losses']:
                    plt.plot(range(1, len(result['val_losses'])+1),
                             result['val_losses'], color=colors[i],
                             alpha=0.7, label=f'Fold {result["fold"]}')
            plt.xlabel('Epoch');  plt.ylabel('Validation Loss')
            plt.title('Validation Loss Curves (First 5 Folds)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 10. Validation R² Curves (First 5 Folds) ──────────────────────────────
        plt.subplot(5, 6, 10)
        try:
            for i, result in enumerate(cv_results['fold_results'][:5]):
                if result['val_r2_scores']:
                    plt.plot(range(1, len(result['val_r2_scores'])+1),
                             result['val_r2_scores'], color=colors[i],
                             alpha=0.7, label=f'Fold {result["fold"]}')
            plt.xlabel('Epoch');  plt.ylabel('Validation R²')
            plt.title('Validation R² Curves (First 5 Folds)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 11. Performance Stability Analysis ────────────────────────────────────
        plt.subplot(5, 6, 11)
        try:
            if fold_r2_scores:
                mean_r2 = np.mean(fold_r2_scores)
                std_r2  = np.std(fold_r2_scores)
                cv_coef = std_r2 / mean_r2 if mean_r2 != 0 else 0
                folds   = range(1, len(fold_r2_scores)+1)
                plt.plot(folds, fold_r2_scores, 'o-', color='blue',
                         alpha=0.7, linewidth=2, markersize=6)
                plt.axhline(mean_r2, color='red', linestyle='--',
                            label=f'Mean: {mean_r2:.4f}')
                plt.fill_between(folds, mean_r2-std_r2, mean_r2+std_r2,
                                 alpha=0.2, color='red', label=f'±1σ: {std_r2:.4f}')
                plt.xlabel('Fold');  plt.ylabel('R² Score')
                plt.title(f'Performance Stability\n(CV = {cv_coef:.3f})')
                plt.legend();  plt.grid(True, alpha=0.3)
                status = ("Very Stable" if cv_coef < 0.1
                          else "Stable" if cv_coef < 0.2 else "Unstable")
                plt.text(0.02, 0.02,
                         f"Stability Analysis:\nCV Coefficient: {cv_coef:.3f}\nStatus: {status}",
                         transform=plt.gca().transAxes, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                         fontsize=8)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 12. Data Usage Pie Chart ──────────────────────────────────────
        plt.subplot(5, 6, 12)
        try:
            total = cv_results.get('total_data_size', 0)
            if total > 0:
                plt.pie([90, 10],
                        labels=[f'Training Data\n(90%)', f'Validation Data\n(10%)'],
                        colors=['lightblue', 'lightcoral'],
                        autopct='%1.1f%%', startangle=90)
                plt.title(f'Data Usage in {config.n_folds}-Fold CV\n'
                          f'(Total: {total} molecules)')
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # ── 13–30. Text Information Cards ─────────────────────────────────────
        spatial_info = ("✓ Spatial Coords: x, y, z"
                        if config.use_spatial_coords else "✗ No Spatial Coords")
        outlier_info = (
            f"✓ Outlier removal: {config.outlier_method} (thr={config.outlier_threshold})"
            if config.remove_outliers else "✗ No outlier removal (all data retained)"
        )
        overall = cv_results['overall_cv_metrics']

        info_cells = {
            13: (
                'Model Configuration',
                f"GNN Type: {best_params.get('gnn_type', 'N/A')}\n"
                f"Hidden Dim: {best_params.get('hidden_dim', 'N/A')}\n"
                f"Num Layers: {best_params.get('num_layers', 'N/A')}\n"
                f"Dropout: {best_params.get('dropout', 0.0):.3f}\n"
                f"Global Attention: {best_params.get('use_global_attention', 'N/A')}\n"
                f"{spatial_info}\n{outlier_info}",
                'lightyellow'
            ),
            14: (
                'Training Configuration',
                f"Learning Rate: {best_params.get('learning_rate', 0.0):.2e}\n"
                f"Batch Size: {best_params.get('batch_size', 'N/A')}\n"
                f"Weight Decay: {best_params.get('weight_decay', 0.0):.2e}\n"
                f"Scheduler Patience: {best_params.get('scheduler_patience', 'N/A')}\n"
                f"Scheduler Factor: {best_params.get('scheduler_factor', 'N/A')}",
                'lightcyan'
            ),
            15: (
                'Overall CV Metrics',
                f"R²: {overall.get('r2', 'N/A'):.4f}\n"
                f"MAE: {overall.get('mae', 'N/A'):.4f}\n"
                f"RMSE: {overall.get('rmse', 'N/A'):.4f}\n"
                f"MSE: {overall.get('mse', 'N/A'):.4f}\n"
                f"Samples: {len(overall.get('predictions', []))}\n"
                f"With Spatial Coordinates",
                'lightgreen'
            ),
        }

        for i in range(13, 31):
            plt.subplot(5, 6, i)
            if i in info_cells:
                title, text, color = info_cells[i]
                plt.text(0.5, 0.5, text, ha='center', va='center',
                         transform=plt.gca().transAxes,
                         bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))
                plt.title(title)
            else:
                plt.text(0.5, 0.5,
                         f'Additional Plot {i}\n(Available for extension)',
                         ha='center', va='center', transform=plt.gca().transAxes)
                plt.title(f'Plot {i}')
            plt.axis('off')

        plt.tight_layout()
        plt.savefig('enhanced_gnn_cv_only_with_coords_comprehensive_results.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

        # ── Console Statistics Summary ────────────────────────────────────────
        _print_cv_summary(cv_results, fold_r2_scores, fold_mae_scores, fold_rmse_scores)

    except Exception as e:
        print(f"Error plotting results: {e}")
        import traceback; traceback.print_exc()


def _print_cv_summary(cv_results, fold_r2_scores, fold_mae_scores, fold_rmse_scores):
    print("\n" + "=" * 60)
    print("Detailed Summary Statistics for 10-Fold CV (with Spatial Coords, No Independent Test Set)")
    print("=" * 60)

    for name, scores in [("R²", fold_r2_scores),
                          ("MAE", fold_mae_scores),
                          ("RMSE", fold_rmse_scores)]:
        if scores:
            print(f"\n{name} Score Statistics:")
            print(f"  Mean={np.mean(scores):.4f}  Std Dev={np.std(scores):.4f}  "
                  f"Min={np.min(scores):.4f}  Max={np.max(scores):.4f}  "
                  f"Median={np.median(scores):.4f}")
            if name == "R²" and np.mean(scores) != 0:
                print(f"  Coefficient of Variation={np.std(scores)/np.mean(scores):.4f}")

    overall = cv_results['overall_cv_metrics']
    print(f"\nOverall Cross-Validation Results:")
    for k in ('r2', 'mae', 'rmse', 'mse'):
        print(f"  {k.upper()}: {overall.get(k, 'N/A'):.4f}")
    print(f"  Predicted Samples: {len(overall.get('predictions', []))}")

    print(f"\nDetailed Results per Fold:")
    for i, result in enumerate(cv_results['fold_results']):
        if result['best_val_r2'] > -1.0:
            mae_v  = fold_mae_scores[i]  if i < len(fold_mae_scores)  else 'N/A'
            rmse_v = fold_rmse_scores[i] if i < len(fold_rmse_scores) else 'N/A'
            print(f"  Fold {result['fold']:2d}: R²={result['best_val_r2']:.4f}  "
                  f"MAE={mae_v}  RMSE={rmse_v}")

    print("=" * 60)