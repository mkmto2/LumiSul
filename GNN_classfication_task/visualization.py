import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score

from config import config


def plot_comprehensive_results_cv_only(dataset, optimization_study, cv_results, best_params):
    """Plots comprehensive evaluation results for the classification model."""
    try:
        plt.style.use('default')
        fig = plt.figure(figsize=(30, 24))
        colors_fold = plt.cm.tab10(np.linspace(0, 1, 10))

        # 1. Class Distribution
        plt.subplot(5, 6, 1)
        try:
            cc = dataset.class_counts
            if cc:
                cls = sorted(cc.keys())\
                cnts = [cc[c] for c in cls]
                bars = plt.bar([str(c) for c in cls], cnts,
                               color='skyblue', edgecolor='black', alpha=0.8)
                for bar, cnt in zip(bars, cnts):
                    plt.text(bar.get_x() + bar.get_width()/2,
                             bar.get_height() + max(cnts)*0.01,
                             str(cnt), ha='center', va='bottom', fontsize=8)
                plt.xlabel('Class'); plt.ylabel('Count')
                plt.title('Class Distribution'); plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 2. Raw Continuous Value Distribution (if applicable)
        plt.subplot(5, 6, 2)
        try:
            raw_t = dataset.target_stats.get('_raw_targets', [])
            if len(raw_t) > 0:
                sns.histplot(raw_t, kde=True, color='purple', alpha=0.6, bins=30)
                plt.xlabel('Value'); plt.ylabel('Density')
                plt.title('Raw Target Value Distribution')
                plt.grid(True, alpha=0.3)
            else:
                plt.text(0.5, 0.5, 'Discrete targets used\nNo continuous distribution',
                         ha='center', va='center', transform=plt.gca().transAxes)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 3. Optuna Optimization History
        plt.subplot(5, 6, 3)
        try:
            trials = optimization_study.trials
            if len(trials) > 0:
                best_vals = []
                current_best = -float('inf')
                for t in trials:
                    if t.state.name == 'COMPLETE' and t.value is not None:
                        if t.value > current_best:
                            current_best = t.value
                    best_vals.append(current_best if current_best != -float('inf') else 0.0)
                plt.plot(best_vals, marker='', color='red', linewidth=2, label='Best Value')
                plt.scatter(range(len(trials)),
                            [t.value if (t.state.name == 'COMPLETE' and t.value is not None) else None
                             for t in trials],
                            color='blue', alpha=0.5, s=15, label='Trial Objective')
                plt.xlabel('Trial'); plt.ylabel('Macro F1-score')
                plt.title('Optuna Optimization History')
                plt.legend(); plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 4. Hyperparameter Importance
        plt.subplot(5, 6, 4)
        try:
            import optuna.importance
            imp = optuna.importance.get_param_importances(optimization_study)
            if imp:
                keys = list(imp.keys())[:6]
                vals = [imp[k] for k in keys]
                y_pos = np.arange(len(keys))
                plt.barh(y_pos, vals, align='center', color='teal', alpha=0.8, edgecolor='black')
                plt.yticks(y_pos, keys)
                plt.gca().invert_yaxis()
                plt.xlabel('Importance')
                plt.title('Hyperparameter Importance')
                plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, 'Importance Plot Unavailable\n(Requires 2+ completed trials)',
                     ha='center', va='center', transform=plt.gca().transAxes)

        # 5. Summary Metrics Boxplot
        plt.subplot(5, 6, 5)
        try:
            f1_macs = [r['best_val_f1_macro'] for r in cv_results['fold_results']]
            accs    = [r['best_val_acc'] for r in cv_results['fold_results']]
            f1_wtd  = [r['best_val_f1_weighted'] for r in cv_results['fold_results']]
            plt.boxplot([accs, f1_macs, f1_wtd], labels=['Accuracy', 'F1-macro', 'F1-weighted'])
            plt.ylim(0, 1.05); plt.ylabel('Score')
            plt.title('CV Metrics Distribution Across Folds')
            plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 6. Overall Confusion Matrix Heatmap
        plt.subplot(5, 6, 6)
        try:
            cm = cv_results['overall_cv_metrics'].get('confusion_matrix', None)
            if cm is not None:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                            square=True, annot_kws={"size": 12})
                plt.xlabel('Predicted Class'); plt.ylabel('True Class')
                plt.title('Overall CV Confusion Matrix')
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 7-16: Training Loss Curves for each fold (Max 10 folds display)
        for idx, res in enumerate(cv_results['fold_results'][:10]):
            plt.subplot(5, 6, 7 + idx)
            try:
                t_loss = res['train_losses']
                v_loss = res['val_losses']
                plt.plot(t_loss, label='Train Loss', color=colors_fold[idx], linestyle='-')
                plt.plot(v_loss, label='Val Loss', color=colors_fold[idx], linestyle='--')
                plt.xlabel('Epoch'); plt.ylabel('Loss')
                plt.title(f'Fold {res["fold"]} Loss Curve')
                plt.legend(fontsize=8); plt.grid(True, alpha=0.3)
            except Exception as e:
                plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                         transform=plt.gca().transAxes)

        # 17. Overall Per-class Precision & Recall Bar Chart
        plt.subplot(5, 6, 17)
        try:
            ov_preds = cv_results['overall_cv_metrics'].get('predictions', [])
            ov_tgs   = cv_results['overall_cv_metrics'].get('targets', [])
            if len(ov_preds) > 0:
                pre_cls = precision_score(ov_tgs, ov_preds, average=None, zero_division=0)
                rec_cls = recall_score(ov_tgs, ov_preds, average=None, zero_division=0)
                x = np.arange(len(pre_cls))
                w = 0.35
                plt.bar(x - w/2, pre_cls, w, label='Precision',
                        color='dodgerblue', edgecolor='black', alpha=0.8)
                plt.bar(x + w/2, rec_cls, w, label='Recall',
                        color='tomato', edgecolor='black', alpha=0.8)
                plt.xticks(x, [f'Class {i}' for i in range(len(pre_cls))])
                plt.ylim(0, 1.1); plt.ylabel('Score')
                plt.title('Per-class Precision & Recall')
                plt.legend(); plt.grid(True, alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center',
                     transform=plt.gca().transAxes)

        # 18-30: Placeholders for extensions
        for i in range(18, 31):
            plt.subplot(5, 6, i)
            plt.text(0.5, 0.5, f'Plot {i}\n(Extension)', ha='center', va='center',
                     transform=plt.gca().transAxes)
            plt.axis('off')

        plt.tight_layout()
        plt.savefig('enhanced_gnn_cls_cv_with_coords_comprehensive_results.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

        # Fold Statistics Console Output
        print("\n" + "="*60)
        print("Detailed Summary of Stratified Cross-Validation")
        print("="*60)
        for res in cv_results['fold_results']:
            print(f"Fold {res['fold']:02d} | Best Val F1-macro: {res['best_val_f1_macro']:.4f} | "
                  f"Accuracy: {res['best_val_acc']:.4f} | F1-weighted: {res['best_val_f1_weighted']:.4f}")
        print("="*60)

    except Exception as e:
        print(f"Error occurred during visualization: {e}")