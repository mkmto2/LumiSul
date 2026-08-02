"""
plotting.py
-----------
可视化（分类版本）：
  - 箱线图（Accuracy / F1 / Precision / Recall）
  - 排名柱状图（同上四指标）
  - 混淆矩阵热力图（整体预测汇总）
  - 集成 vs 基础模型 F1 macro 对比图
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False

from sklearn.metrics import confusion_matrix

import config


def visualize_results(results: dict,
                       ensemble_results: dict,
                       detailed_results: dict,
                       ensemble_models: dict,
                       top_models: list,
                       num_classes: int,
                       output_dir: str = None):
    """
    绘制并保存所有分类可视化图表。

    Args:
        results:          基础模型结果 {model_name: {'accuracy':[], 'f1':[], ...}}
        ensemble_results: 集成模型结果（可为 None）
        detailed_results: 含 y_true / y_pred 的详细预测字典
        ensemble_models:  {ensemble_name: sklearn_model}（用于类型判断）
        top_models:       参与集成的基础模型名称列表
        num_classes:      类别数（用于混淆矩阵标签）
        output_dir:       输出目录（默认 config.OUTPUT_DIR）
    """
    try:
        plt.style.use('seaborn-v0_8')
    except Exception:
        plt.style.use('default')

    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    all_results = {**results, **(ensemble_results or {})}
    metrics     = ['accuracy', 'f1', 'precision', 'recall']
    metric_names = ['Accuracy', 'F1 (macro)', 'Precision (macro)', 'Recall (macro)']

    legend_patches = [
        mpatches.Patch(facecolor='steelblue', label='基础模型'),
        mpatches.Patch(facecolor='salmon',    label='集成模型'),
    ]

    # ── 1. 四指标箱线图 ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for i, (metric, mname) in enumerate(zip(metrics, metric_names)):
        row, col  = i // 2, i % 2
        base_mdls = [m for m in all_results if m not in ensemble_models]
        ens_mdls  = [m for m in all_results if m in ensemble_models]
        labels    = base_mdls + ens_mdls
        data      = [all_results[m][metric] for m in labels]

        bp = axes[row, col].boxplot(data, labels=labels, patch_artist=True)
        axes[row, col].set_title(f'所有模型十折 {mname} 分布', fontsize=14)
        axes[row, col].set_ylabel(mname, fontsize=12)
        axes[row, col].tick_params(axis='x', rotation=45)
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].set_ylim(0, 1.05)

        colors = ['lightcoral' if m in ensemble_models else 'lightblue'
                  for m in labels]
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

    plt.tight_layout()
    _save(fig, out_dir, 'all_models_performance_boxplot.png')

    # ── 2. 四指标排名柱状图 ────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(22, 16))
    for i, (metric, mname) in enumerate(zip(metrics, metric_names)):
        row, col = i // 2, i % 2
        scores   = [(m, np.mean(all_results[m][metric])) for m in all_results]
        scores.sort(key=lambda x: x[1], reverse=True)
        mdls, vals = zip(*scores)
        colors = ['salmon' if m in ensemble_models else 'steelblue' for m in mdls]
        bars = axes[row, col].barh(list(mdls), list(vals), color=colors)
        axes[row, col].set_xlabel(mname, fontsize=12)
        axes[row, col].set_title(f'模型 {mname} 排名', fontsize=14)
        axes[row, col].set_xlim(0, 1.05)
        for bar, val in zip(bars, vals):
            axes[row, col].text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                                f'{val:.4f}', ha='left', va='center', fontsize=9)
        axes[row, col].invert_yaxis()
        axes[row, col].grid(True, alpha=0.3, axis='x')
        axes[row, col].legend(handles=legend_patches, loc='lower right')

    plt.tight_layout()
    _save(fig, out_dir, 'all_models_ranking_barplot.png')

    # ── 3. 混淆矩阵热力图（全部折汇总）──────────────────────────────────────
    class_labels = [f'C{i}' for i in range(num_classes)]
    n_models     = len(all_results)
    n_cols       = min(4, n_models)
    n_rows       = (n_models + n_cols - 1) // n_cols
    fig, axes    = plt.subplots(n_rows, n_cols,
                                figsize=(5 * n_cols, 4.5 * n_rows))
    axes_flat    = axes.flatten() if n_models > 1 else [axes]

    for idx, model in enumerate(all_results):
        ax = axes_flat[idx]
        if model not in detailed_results or not detailed_results[model]['y_true']:
            ax.axis('off')
            continue

        y_true = np.array(detailed_results[model]['y_true'])
        y_pred = np.array(detailed_results[model]['y_pred'])
        cm     = confusion_matrix(y_true, y_pred,
                                  labels=list(range(num_classes)))

        if HAS_SNS:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=class_labels,
                        yticklabels=class_labels)
        else:
            im = ax.imshow(cm, cmap='Blues')
            plt.colorbar(im, ax=ax)
            ax.set_xticks(range(num_classes))
            ax.set_yticks(range(num_classes))
            ax.set_xticklabels(class_labels)
            ax.set_yticklabels(class_labels)
            for r in range(num_classes):
                for c in range(num_classes):
                    ax.text(c, r, str(cm[r, c]),
                            ha='center', va='center', fontsize=8)

        mtype = "[集成]" if model in ensemble_models else "[基础]"
        f1_val = np.mean(all_results[model]['f1'])
        ax.set_title(f'{model} {mtype}\nF1={f1_val:.4f}', fontsize=10)
        ax.set_xlabel('预测类别', fontsize=9)
        ax.set_ylabel('真实类别', fontsize=9)

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.suptitle('各模型混淆矩阵（全部折汇总）', fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, out_dir, 'all_models_confusion_matrices.png')

    # ── 4. 集成 vs 基础模型 F1 对比图 ─────────────────────────────────────────
    if ensemble_results:
        fig, ax = plt.subplots(figsize=(14, 8))
        base_f1s = [np.mean(results[m]['f1']) for m in top_models]
        ens_f1s  = [np.mean(ensemble_results[m]['f1']) for m in ensemble_results]

        for i, (model, f1) in enumerate(zip(top_models, base_f1s)):
            ax.bar(i, f1, 0.4, color='steelblue', alpha=0.8)
            ax.text(i, f1 + 0.005, f'{f1:.4f}',
                    ha='center', va='bottom', fontsize=9)

        for j, (ename, f1) in enumerate(zip(ensemble_results, ens_f1s)):
            pos = len(top_models) + j
            ax.bar(pos, f1, 0.4, color='salmon', alpha=0.8)
            ax.text(pos, f1 + 0.005, f'{f1:.4f}',
                    ha='center', va='bottom', fontsize=9)

        ax.set_ylabel('F1 macro', fontsize=12)
        ax.set_title('基础模型 vs 集成模型 F1 macro 对比', fontsize=14)
        all_labels = list(top_models) + list(ensemble_results.keys())
        ax.set_xticks(range(len(all_labels)))
        ax.set_xticklabels(all_labels, rotation=45, ha='right')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axvline(len(top_models) - 0.5, color='gray',
                   linestyle='--', linewidth=2)
        ylim = ax.get_ylim()
        ax.text(len(top_models) / 2 - 0.5, ylim[1] * 0.95,
                '基础模型', ha='center', fontsize=12, fontweight='bold')
        ax.text(len(top_models) + len(ensemble_results) / 2 - 0.5,
                ylim[1] * 0.95, '集成模型',
                ha='center', fontsize=12, fontweight='bold')
        ax.legend(handles=legend_patches, loc='upper left',
                  bbox_to_anchor=(1, 1))
        plt.tight_layout()
        _save(fig, out_dir, 'base_vs_ensemble_f1_comparison.png')

    # ── 5. 控制台排名统计 ──────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("所有分类模型最终结果统计（含集成模型，无 MLP）")
    print("=" * 80)
    sorted_mdls = sorted(all_results,
                         key=lambda x: np.mean(all_results[x]['f1']),
                         reverse=True)
    for rank, model in enumerate(sorted_mdls, 1):
        mtype = "【集成模型】" if model in ensemble_models else "【基础模型】"
        print(f"\n[第 {rank} 名] {model} {mtype}")
        for metric, mname in zip(metrics, metric_names):
            vals = all_results[model][metric]
            print(f"  {mname:<20}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


def _save(fig, out_dir: str, filename: str):
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"已导出: {filename}")
