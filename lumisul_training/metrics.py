"""Unified regression and classification evaluation metrics and aggregation helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

METRIC_DIRECTIONS: dict[str, str] = {
    "mae": "minimize",
    "rmse": "minimize",
    "mse": "minimize",
    "log_loss": "minimize",
    "r2": "maximize",
    "pearson_r": "maximize",
    "spearman_r": "maximize",
    "f1_macro": "maximize",
    "f1_weighted": "maximize",
    "accuracy": "maximize",
    "balanced_accuracy": "maximize",
    "precision_macro": "maximize",
    "recall_macro": "maximize",
    "roc_auc": "maximize",
}


def is_higher_better(metric_name: str) -> bool:
    if metric_name not in METRIC_DIRECTIONS:
        raise ValueError(f"Unknown metric '{metric_name}'.")
    return METRIC_DIRECTIONS[metric_name] == "maximize"


def metric_to_maximize_score(metric_name: str, value: float) -> float:
    """Convert any metric value into a higher-is-better score (negates minimize metrics)."""
    if value is None or math.isnan(value) or math.isinf(value):
        return -float("inf")
    return float(value) if is_higher_better(metric_name) else -float(value)


def maximize_score_to_metric(metric_name: str, score: float) -> float:
    """Invert ``metric_to_maximize_score`` back into the natural metric scale."""
    return float(score) if is_higher_better(metric_name) else -float(score)


def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    val = float(fn(a, b)[0])
    return None if (math.isnan(val) or math.isinf(val)) else val


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive regression metrics in the original physical target units."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(yt) == 0:
        raise ValueError("Cannot compute regression metrics on an empty array.")

    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 0 else float("nan")
    me = float(max_error(yt, yp))

    return {
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "max_error": me,
        "pearson_r": _safe_corr(pearsonr, yt, yp),
        "spearman_r": _safe_corr(spearmanr, yt, yp),
        "n_samples": int(len(yt)),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    n_classes: int | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics (binary and multi-class)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if len(yt) == 0:
        raise ValueError("Cannot compute classification metrics on an empty array.")

    if n_classes is None:
        if y_proba is not None and np.asarray(y_proba).ndim == 2:
            n_classes = int(np.asarray(y_proba).shape[1])
        else:
            n_classes = int(max(int(yt.max()), int(yp.max())) + 1)
    labels = list(range(n_classes))

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "roc_auc": None,
        "log_loss": None,
        "confusion_matrix": confusion_matrix(yt, yp, labels=labels).tolist(),
        "n_samples": int(len(yt)),
    }

    if y_proba is not None:
        prob = np.asarray(y_proba, dtype=np.float64)
        if prob.ndim == 2 and prob.shape[0] == len(yt):
            prob_clip = np.clip(prob, 1e-15, 1.0)
            prob_clip = prob_clip / np.clip(prob_clip.sum(axis=1, keepdims=True), 1e-15, None)
            try:
                metrics["log_loss"] = float(log_loss(yt, prob_clip, labels=labels))
            except ValueError:
                metrics["log_loss"] = None
            try:
                present = np.unique(yt)
                if n_classes == 2 and len(present) == 2:
                    metrics["roc_auc"] = float(roc_auc_score(yt, prob_clip[:, 1]))
                elif n_classes > 2 and len(present) == n_classes:
                    metrics["roc_auc"] = float(
                        roc_auc_score(yt, prob_clip, multi_class="ovr", average="macro")
                    )
            except ValueError:
                metrics["roc_auc"] = None

    return metrics


def extract_metric(metrics_dict: dict[str, Any], metric_name: str) -> float:
    """Read a scalar selection metric value from a computed metrics dictionary."""
    val = metrics_dict.get(metric_name)
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return float("inf") if not is_higher_better(metric_name) else -float("inf")
    return float(val)


def summarize_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate numeric metric values across outer folds into mean/std/min/max."""
    if not fold_metrics:
        return {}
    numeric_keys: list[str] = []
    for k, v in fold_metrics[0].items():
        if k in ("n_samples", "confusion_matrix"):
            continue
        if isinstance(v, (int, float, np.number)) or v is None:
            numeric_keys.append(k)

    summary: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        vals = [
            float(m[key])
            for m in fold_metrics
            if m.get(key) is not None
            and not math.isnan(float(m[key]))
            and not math.isinf(float(m[key]))
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return summary


# ── Physical Target Transforms & Binary Threshold Calibration ─────────────────

HC_EV_NM = 1239.8419843320026  # Planck constant * speed of light (eV * nm)


def forward_target_transform(y: np.ndarray, transform: str = "none") -> np.ndarray:
    """Apply a physics-aware monotonic transform to regression targets before training."""
    arr = np.asarray(y, dtype=np.float64)
    key = (transform or "none").lower()
    if key == "none":
        return arr.copy()
    if key == "ev":
        if np.any(arr <= 0.0):
            raise ValueError(
                "`target_transform='ev'` requires strictly positive wavelengths (nm > 0)."
            )
        return HC_EV_NM / arr
    if key == "log1p":
        if np.any(arr < 0.0):
            raise ValueError(
                "`target_transform='log1p'` requires non-negative target values (>= 0)."
            )
        return np.log1p(arr)
    if key == "sqrt":
        if np.any(arr < 0.0):
            raise ValueError(
                "`target_transform='sqrt'` requires non-negative target values (>= 0)."
            )
        return np.sqrt(arr)
    raise ValueError(f"Unsupported target_transform '{transform}'.")


def inverse_target_transform(z: np.ndarray, transform: str = "none") -> np.ndarray:
    """Invert ``forward_target_transform`` back into the original physical units."""
    arr = np.asarray(z, dtype=np.float64)
    key = (transform or "none").lower()
    if key == "none":
        return arr.copy()
    if key == "ev":
        safe = np.clip(arr, 1e-3, 1e4)
        return HC_EV_NM / safe
    if key == "log1p":
        safe = np.clip(arr, -20.0, 20.0)
        return np.maximum(np.expm1(safe), 0.0)
    if key == "sqrt":
        safe = np.maximum(arr, 0.0)
        return safe * safe
    raise ValueError(f"Unsupported target_transform '{transform}'.")


def compute_delta_residual(
    y_true: np.ndarray,
    baseline: np.ndarray,
    transform: str = "none",
) -> np.ndarray:
    """Compute physical delta-learning residual ``r = T(y_true) - T(baseline)``."""
    return forward_target_transform(y_true, transform) - forward_target_transform(
        baseline, transform
    )


def reconstruct_from_delta(
    residual_pred: np.ndarray,
    baseline: np.ndarray,
    transform: str = "none",
) -> np.ndarray:
    """Reconstruct original-unit prediction ``y_hat = T^{-1}(T(baseline) + residual_pred)``."""
    z_hat = forward_target_transform(baseline, transform) + np.asarray(
        residual_pred, dtype=np.float64
    )
    return inverse_target_transform(z_hat, transform)


def build_baseline_feature_block(
    baseline: np.ndarray,
    baseline_col: str,
    transform: str = "none",
) -> tuple[np.ndarray, list[str]]:
    """Build numeric baseline feature columns (raw + transformed when applicable) for delta-learning."""
    b_arr = np.asarray(baseline, dtype=np.float32).reshape(-1, 1)
    key = (transform or "none").lower()
    if key == "none":
        return b_arr, [f"baseline_{baseline_col}"]
    b_trans = forward_target_transform(baseline, key).astype(np.float32).reshape(-1, 1)
    return (
        np.hstack([b_arr, b_trans]).astype(np.float32),
        [f"baseline_{baseline_col}", f"baseline_{baseline_col}_{key}"],
    )


def tune_binary_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray | None,
    selection_metric: str = "f1_macro",
    grid_min: float = 0.15,
    grid_max: float = 0.85,
    grid_steps: int = 71,
) -> float:
    """Tune binary probability threshold strictly on inner-CV OOF probabilities (zero test leakage).

    Returns ``0.5`` if the task is multiclass, probabilities are missing, or the selection
    metric is threshold-invariant (``roc_auc`` / ``log_loss``).
    """
    if y_proba is None:
        return 0.5
    prob = np.asarray(y_proba, dtype=np.float64)
    if prob.ndim != 2 or prob.shape[1] != 2:
        return 0.5
    if selection_metric in ("roc_auc", "log_loss"):
        return 0.5

    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if len(yt) < 4 or len(np.unique(yt)) < 2:
        return 0.5

    p1 = prob[:, 1]
    thresholds = np.linspace(grid_min, grid_max, grid_steps)
    best_thr = 0.5
    base_pred = (p1 >= 0.5).astype(np.int64)
    best_m = compute_classification_metrics(yt, base_pred, y_proba=prob, n_classes=2)
    best_score = metric_to_maximize_score(
        selection_metric, extract_metric(best_m, selection_metric)
    )

    for thr in thresholds:
        pred = (p1 >= float(thr)).astype(np.int64)
        m = compute_classification_metrics(yt, pred, y_proba=prob, n_classes=2)
        score = metric_to_maximize_score(
            selection_metric, extract_metric(m, selection_metric)
        )
        # Prefer thresholds closer to 0.5 on exact ties
        if score > best_score + 1e-10 or (
            abs(score - best_score) <= 1e-10
            and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_score = score
            best_thr = float(thr)

    return float(best_thr)


def apply_binary_threshold(
    y_proba: np.ndarray | None,
    fallback_pred: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Convert binary probabilities into class labels using a calibrated threshold."""
    if y_proba is None:
        return np.asarray(fallback_pred, dtype=np.int64)
    prob = np.asarray(y_proba, dtype=np.float64)
    if prob.ndim == 2 and prob.shape[1] == 2:
        return (prob[:, 1] >= float(threshold)).astype(np.int64)
    return np.asarray(fallback_pred, dtype=np.int64)
