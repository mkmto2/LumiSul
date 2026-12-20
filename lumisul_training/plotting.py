"""Publication-quality headless diagnostic plotting for nested CV runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


def _plot_regression_oof(
    plots_dir: Path,
    oof_df: pd.DataFrame,
    overall_metrics: dict[str, Any],
) -> None:
    y_true = oof_df["observed"].to_numpy(dtype=np.float64)
    y_pred = oof_df["predicted"].to_numpy(dtype=np.float64)
    residuals = y_pred - y_true

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Parity plot
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.75, edgecolors="white", linewidth=0.5, color="#2b6cb0")
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.05 * max(1e-6, hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#c53030", linewidth=1.4)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Nested-CV OOF Predicted")
    ax.set_title("Outer-Fold Out-of-Fold Parity Plot")
    ann = (
        f"R²   = {overall_metrics['r2']:.4f}\n"
        f"MAE  = {overall_metrics['mae']:.3f}\n"
        f"RMSE = {overall_metrics['rmse']:.3f}"
    )
    if overall_metrics.get("pearson_r") is not None:
        ann += f"\nr    = {overall_metrics['pearson_r']:.4f}"
    ax.text(
        0.04,
        0.96,
        ann,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e0"},
    )
    ax.grid(True, alpha=0.25)

    # Residual plot
    ax2 = axes[1]
    ax2.scatter(y_pred, residuals, alpha=0.75, edgecolors="white", linewidth=0.5, color="#2f855a")
    ax2.axhline(0.0, linestyle="--", color="#c53030", linewidth=1.3)
    ax2.set_xlabel("Nested-CV OOF Predicted")
    ax2.set_ylabel("Residual (Predicted - Observed)")
    ax2.set_title("OOF Residual Distribution")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(plots_dir / "oof_parity_and_residuals.png", dpi=200)
    plt.close(fig)


def _plot_classification_oof(
    plots_dir: Path,
    oof_df: pd.DataFrame,
    overall_metrics: dict[str, Any],
    class_names: list[str] | None,
) -> None:
    cm = np.asarray(overall_metrics["confusion_matrix"], dtype=np.int64)
    n_classes = cm.shape[0]
    labels = class_names if (class_names and len(class_names) == n_classes) else [str(i) for i in range(n_classes)]

    prob_cols = [f"prob_class_{c}" for c in range(n_classes)]
    has_proba = all(col in oof_df.columns for col in prob_cols)

    fig, axes = plt.subplots(1, 2 if has_proba else 1, figsize=(11.5 if has_proba else 6, 5))
    ax_cm = axes[0] if has_proba else axes

    im = ax_cm.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set_xticks(range(n_classes))
    ax_cm.set_yticks(range(n_classes))
    ax_cm.set_xticklabels(labels, rotation=20, ha="right")
    ax_cm.set_yticklabels(labels)
    ax_cm.set_xlabel("Predicted Class")
    ax_cm.set_ylabel("Observed Class")
    ax_cm.set_title(
        f"Nested-CV OOF Confusion Matrix\n"
        f"Acc={overall_metrics['accuracy']:.3f}, F1-macro={overall_metrics['f1_macro']:.3f}"
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n_classes):
        for j in range(n_classes):
            ax_cm.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    if has_proba:
        ax_roc = axes[1]
        y_true = oof_df["observed"].to_numpy(dtype=np.int64)
        probs = oof_df[prob_cols].to_numpy(dtype=np.float64)
        if n_classes == 2 and len(np.unique(y_true)) == 2:
            fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
            roc_auc = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, color="#2b6cb0", lw=2.0, label=f"ROC (AUC = {roc_auc:.4f})")
        elif n_classes > 2:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            for c in range(n_classes):
                if y_bin[:, c].sum() > 0 and y_bin[:, c].sum() < len(y_true):
                    fpr, tpr, _ = roc_curve(y_bin[:, c], probs[:, c])
                    ax_roc.plot(fpr, tpr, lw=1.6, label=f"{labels[c]} (AUC={auc(fpr, tpr):.3f})")
        ax_roc.plot([0, 1], [0, 1], "--", color="#718096", lw=1.2)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("Nested-CV OOF ROC Curve")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(plots_dir / "oof_confusion_and_roc.png", dpi=200)
    plt.close(fig)


def _plot_model_comparison(
    plots_dir: Path,
    comparison_df: pd.DataFrame,
    task: str,
) -> None:
    if len(comparison_df) < 2:
        return
    if task == "regression":
        metric_col, label, asc = "oof_mae", "OOF MAE (lower is better)", True
        second_col, second_lbl = "oof_r2", "OOF R² (higher is better)"
    else:
        metric_col, label, asc = "oof_f1_macro", "OOF F1-macro (higher is better)", False
        second_col, second_lbl = "oof_balanced_accuracy", "OOF Balanced Accuracy"

    df_sorted = comparison_df.sort_values(metric_col, ascending=asc).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, 0.45 * len(df_sorted) + 1.5)))

    colors = [
        "#c53030" if c == "nested_best" else ("#2f855a" if ("voting" in c or "stacking" in c) else "#2b6cb0")
        for c in df_sorted["candidate"].tolist()
    ]

    axes[0].barh(range(len(df_sorted)), df_sorted[metric_col].to_numpy(), color=colors)
    axes[0].set_yticks(range(len(df_sorted)))
    axes[0].set_yticklabels(df_sorted["candidate"].tolist())
    axes[0].invert_yaxis()
    axes[0].set_xlabel(label)
    axes[0].set_title(f"Nested-CV Comparison ({label})")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(range(len(df_sorted)), df_sorted[second_col].to_numpy(), color=colors)
    axes[1].set_yticks(range(len(df_sorted)))
    axes[1].set_yticklabels(df_sorted["candidate"].tolist())
    axes[1].invert_yaxis()
    axes[1].set_xlabel(second_lbl)
    axes[1].set_title(f"Nested-CV Comparison ({second_lbl})")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png", dpi=200)
    plt.close(fig)


def _plot_gnn_inner_curves(plots_dir: Path, evaluation: dict[str, Any]) -> None:
    folds = evaluation.get("folds", [])
    sel_metric = evaluation.get("selection_metric", "metric")
    if not folds:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for fold in folds:
        curve = fold.get("inner_epoch_curve", [])
        ep = fold.get("selected_epoch")
        if not curve:
            continue
        plotted = True
        epochs = np.arange(1, len(curve) + 1)
        line = ax.plot(epochs, curve, alpha=0.75, label=f"Outer fold {fold['outer_fold']} (e*={ep})")
        if ep is not None and 1 <= int(ep) <= len(curve):
            ax.scatter([int(ep)], [curve[int(ep) - 1]], color=line[0].get_color(), s=35, zorder=5)

    if not plotted:
        plt.close(fig)
        return

    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Validation Mean {sel_metric}")
    ax.set_title("GNN Validation Epoch Selection Curves (Zero Outer-Test Peeking)")
    if len(folds) <= 10:
        ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "gnn_inner_epoch_curves.png", dpi=200)
    plt.close(fig)


def generate_run_plots(
    run_dir: str | Path,
    evaluation: dict[str, Any],
    oof_df: pd.DataFrame,
    comparison_df: pd.DataFrame | None = None,
) -> None:
    """Generate diagnostic plots for any completed Fingerprint or GNN nested-CV run."""
    plots_dir = Path(run_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    task = evaluation["task"]
    primary = evaluation["primary_candidate"]
    overall = evaluation["summary"][primary]["overall_oof"]

    try:
        if task == "regression":
            _plot_regression_oof(plots_dir, oof_df, overall)
        else:
            _plot_classification_oof(plots_dir, oof_df, overall, evaluation.get("class_names"))

        if comparison_df is not None and len(comparison_df) >= 2:
            _plot_model_comparison(plots_dir, comparison_df, task)

        if evaluation.get("model_type") == "gnn":
            _plot_gnn_inner_curves(plots_dir, evaluation)
    except Exception as exc:
        logger.warning("Plot generation encountered an error: %s", exc)
