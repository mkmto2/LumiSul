"""
plotting.py
-----------
Visualization: box plots, ranking bar charts, scatter plots, ensemble vs base model comparison.
All images saved to output_dir (default config.OUTPUT_DIR).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import config


def visualize_results(results: dict,
                       ensemble_results: dict,
                       detailed_results: dict,
                       ensemble_models: dict,
                       top_models: list,
                       output_dir: str = None):
    """
    Generate and save all visualization charts.

    Args:
        results:          Base Modelevaluation results {model_name: {'r2':[], ...}}
        ensemble_results: Ensemble Modelevaluation results(can be None)
        detailed_results: detailed dict containing y_true / y_pred
        ensemble_models:  {ensemble_name: sklearn_model}(for type checking)
        top_models:       Base Model name list for ensemble
        output_dir:       output directory
    """
    try:
        plt.style.use('seaborn-v0_8')
    except Exception:
        plt.style.use('default')

    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    all_results = {**results, **(ensemble_results or {})}

    metrics      = ['r2',    'mae',                'mse',          'rmse']
    metric_names = ['R² Score', 'Mean Absolute Error (MAE)', 'Mean Squared Error (MSE)', 'Root Mean Squared Error (RMSE)']

    # -- 1. Box Plots ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for i, (metric, mname) in enumerate(zip(metrics, metric_names)):
        row, col   = i // 2, i % 2
        base_mdls  = [m for m in all_results if m not in ensemble_models]
        ens_mdls   = [m for m in all_results if m in ensemble_models]
        labels     = base_mdls + ens_mdls
        data       = [all_results[m][metric] for m in labels]

        bp = axes[row, col].boxplot(data, labels=labels, patch_artist=True)
        axes[row, col].set_title(f'All Models 10-Fold CV {mname} Distribution', fontsize=14)
        axes[row, col].set_ylabel(mname, fontsize=12)
        axes[row, col].tick_params(axis='x', rotation=45)
        axes[row, col].grid(True, alpha=0.3)

        colors = ['lightcoral' if m in ensemble_models else 'lightblue' for m in labels]
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

    plt.tight_layout()
    _save(fig, out_dir, 'all_models_performance_boxplot.png')

    # ── 2. Ranking Bar Chart ─────────────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(facecolor='steelblue', label='Base Model'),
        mpatches.Patch(facecolor='salmon',    label='Ensemble Model'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(22, 16))
    for i, (metric, mname) in enumerate(zip(metrics, metric_names)):
        row, col = i // 2, i % 2
        scores   = [(m, np.mean(all_results[m][metric])) for m in all_results]
        scores.sort(key=lambda x: x[1], reverse=(metric == 'r2'))
        mdls, vals = zip(*scores)
        colors = ['salmon' if m in ensemble_models else 'steelblue' for m in mdls]
        bars = axes[row, col].barh(list(mdls), list(vals), color=colors)
        axes[row, col].set_xlabel(mname, fontsize=12)
        axes[row, col].set_title(f'Model {mname} Ranking', fontsize=14)
        for bar, val in zip(bars, vals):
            axes[row, col].text(val, bar.get_y() + bar.get_height() / 2,
                                f'{val:.4f}', ha='left', va='center', fontsize=10)
        axes[row, col].invert_yaxis()
        axes[row, col].grid(True, alpha=0.3, axis='x')
        axes[row, col].legend(handles=legend_patches, loc='lower right')

    plt.tight_layout()
    _save(fig, out_dir, 'all_models_ranking_barplot.png')

    # ── 3. Predicted Value vs True ValueScatter ────────────────────────────────────────────
    n_models = len(all_results)
    n_cols   = 4
    n_rows   = (n_models + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    axes_flat = axes.flatten() if n_models > 1 else [axes]

    for idx, model in enumerate(all_results):
        y_true = detailed_results[model]['y_true']
        y_pred = detailed_results[model]['y_pred']
        color  = 'salmon' if model in ensemble_models else 'steelblue'

        axes_flat[idx].scatter(y_true, y_pred, alpha=0.5, s=10, c=color)
        lo = min(min(y_true), min(y_pred))
        hi = max(max(y_true), max(y_pred))
        axes_flat[idx].plot([lo, hi], [lo, hi], 'r--', lw=2)
        axes_flat[idx].set_xlabel('True Value', fontsize=10)
        axes_flat[idx].set_ylabel('Predicted Value', fontsize=10)
        mtype = "[Ensemble]" if model in ensemble_models else "[Base]"
        axes_flat[idx].set_title(
            f'{model} {mtype}\n(R²={np.mean(all_results[model]["r2"]):.4f})',
            fontsize=11
        )
        axes_flat[idx].grid(True, alpha=0.3)

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    _save(fig, out_dir, 'all_models_prediction_scatter.png')

    # ── 4. Ensemble Model vs Base Model R² Comparison ────────────────────────────────────
    if ensemble_results:
        fig, ax = plt.subplots(figsize=(14, 8))
        base_r2_vals     = [np.mean(results[m]['r2']) for m in top_models]
        ensemble_r2_vals = [np.mean(ensemble_results[m]['r2']) for m in ensemble_results]

        for i, (model, r2) in enumerate(zip(top_models, base_r2_vals)):
            ax.bar(i, r2, 0.3, color='steelblue', alpha=0.7)
            ax.text(i, r2 + 0.01, f'{r2:.4f}', ha='center', va='bottom', fontsize=9)

        for j, (ename, r2) in enumerate(zip(ensemble_results, ensemble_r2_vals)):
            pos = len(top_models) + j
            ax.bar(pos, r2, 0.3, label=ename, color='salmon', alpha=0.7)
            ax.text(pos, r2 + 0.01, f'{r2:.4f}', ha='center', va='bottom', fontsize=9)

        ax.set_ylabel('R² Score', fontsize=12)
        ax.set_title('Base Model vs Ensemble ModelPerformance Comparison', fontsize=14)
        all_labels = list(top_models) + list(ensemble_results.keys())
        ax.set_xticks(range(len(all_labels)))
        ax.set_xticklabels(all_labels, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.axvline(len(top_models) - 0.5, color='gray', linestyle='--', linewidth=2)
        ylim = ax.get_ylim()
        ax.text(len(top_models) / 2 - 0.5,      ylim[1] * 0.95, 'Base Model',
                ha='center', fontsize=12, fontweight='bold')
        ax.text(len(top_models) + len(ensemble_results) / 2 - 0.5,
                ylim[1] * 0.95, 'Ensemble Model',
                ha='center', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        plt.tight_layout()
        _save(fig, out_dir, 'base_vs_ensemble_comparison.png')

    # ── 5. Console Ranking Statistics ─────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("All Models Final Results Statistics (including ensemble, no MLP)")
    print("=" * 80)
    sorted_mdls = sorted(all_results, key=lambda x: np.mean(all_results[x]['r2']),
                         reverse=True)
    for rank, model in enumerate(sorted_mdls, 1):
        mtype = "【Ensemble Model】" if model in ensemble_models else "【Base Model】"
        print(f"\n[Rank #{rank}] {model} {mtype}")
        for metric in ('r2', 'mae', 'mse', 'rmse'):
            vals = all_results[model][metric]
            label = metric.upper() if metric != 'r2' else 'R²'
            print(f"  {label}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


def _save(fig, out_dir: str, filename: str):
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Exported: {filename}")
