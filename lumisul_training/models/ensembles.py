"""Leak-free nested Voting and Stacking ensemble builders fitted strictly inside outer_train."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV

from lumisul_training.splits import FoldSplit


def _compute_positive_weights(scores: list[float]) -> list[float]:
    """Convert higher-is-better inner CV scores into strictly positive normalized weights."""
    arr = np.asarray(scores, dtype=np.float64)
    if len(arr) == 0:
        return []
    finite = np.isfinite(arr)
    if not np.all(finite):
        return [1.0 / len(arr)] * len(arr)
    span = float(arr.max() - arr.min())
    if span <= 1e-12:
        return [1.0 / len(arr)] * len(arr)
    shifted = (arr - arr.min()) / span + 0.25
    weights = shifted / shifted.sum()
    return [float(w) for w in weights]


def optimize_ensemble_weights(
    task: str,
    y_true: np.ndarray,
    oof_predictions: list[np.ndarray],
    fallback_scores: list[float],
    selection_metric: str = "mae",
    l2_shrinkage: float = 0.02,
) -> list[float]:
    """Optimize non-negative simplex weights strictly on inner-CV OOF predictions.

    Adds gentle L2 shrinkage toward uniform weights to prevent overfitting blend weights
    on small molecular datasets.
    """
    m = len(oof_predictions)
    if m == 0:
        return []
    if m == 1:
        return [1.0]

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    bounds = [(0.0, 1.0)] * m
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    try:
        if task == "regression":
            preds = np.stack([np.asarray(p, dtype=np.float64).reshape(-1) for p in oof_predictions], axis=0)
            yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
            scale = max(1e-6, float(np.std(yt)))

            def loss_fn(w: np.ndarray) -> float:
                blend = np.tensordot(w, preds, axes=([0], [0]))
                if selection_metric == "mae":
                    err = float(np.mean(np.abs(blend - yt))) / scale
                else:
                    err = float(np.sqrt(np.mean((blend - yt) ** 2))) / scale
                reg = l2_shrinkage * float(np.sum((w - w0) ** 2))
                return err + reg

            res = minimize(
                loss_fn,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-8},
            )
        else:
            probas = np.stack([np.asarray(p, dtype=np.float64) for p in oof_predictions], axis=0)  # (M, N, C)
            yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
            n = len(yt)
            idx_rows = np.arange(n)

            def loss_fn(w: np.ndarray) -> float:
                blend = np.tensordot(w, probas, axes=([0], [0]))
                blend = np.clip(blend, 1e-12, 1.0)
                blend = blend / np.clip(blend.sum(axis=1, keepdims=True), 1e-12, None)
                nll = float(-np.mean(np.log(blend[idx_rows, yt])))
                reg = l2_shrinkage * float(np.sum((w - w0) ** 2))
                return nll + reg

            res = minimize(
                loss_fn,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-8},
            )

        if res.success and np.all(np.isfinite(res.x)):
            w = np.clip(res.x, 0.0, 1.0)
            s = float(w.sum())
            if s > 1e-8:
                return [float(v) for v in (w / s)]
    except Exception:
        pass

    return _compute_positive_weights(fallback_scores)


def build_nested_ensembles(
    task: str,
    ranked_models: list[tuple[str, Callable[[], Any], float]],
    inner_splits: list[FoldSplit],
    top_n: int,
    seed: int,
    custom_weights: list[float] | None = None,
) -> tuple[dict[str, Any], list[str], list[float]]:
    """Build Voting and Stacking ensembles using ONLY models ranked on outer_train's inner CV.

    Args:
        task: ``"regression"`` or ``"classification"``.
        ranked_models: List of ``(model_name, factory_fn, higher_is_better_inner_score)``
            sorted best-first using ONLY inner CV on ``outer_train``.
        inner_splits: Exact inner CV splits over ``outer_train`` (preserves grouping & stratification).
        top_n: Maximum number of top base models to combine.
        seed: Random seed for meta-learner reproducibility.
        custom_weights: Optional pre-optimized non-negative simplex weights strictly from inner OOF.

    Returns:
        ``(ensemble_dict, selected_model_names, normalized_weights)``
    """
    selected = ranked_models[: max(2, min(top_n, len(ranked_models)))]
    selected_names = [name for name, _, _ in selected]
    if custom_weights is not None and len(custom_weights) == len(selected):
        w_arr = np.clip(np.asarray(custom_weights, dtype=np.float64), 0.0, None)
        weights = (
            [float(v) for v in (w_arr / w_arr.sum())]
            if float(w_arr.sum()) > 1e-8
            else _compute_positive_weights([score for _, _, score in selected])
        )
    else:
        weights = _compute_positive_weights([score for _, _, score in selected])
    cv_tuples = [(s.train_idx, s.test_idx) for s in inner_splits]

    def _fresh_estimators() -> list[tuple[str, Any]]:
        return [(name, factory()) for name, factory, _ in selected]

    if task == "regression":
        ensembles = {
            "voting_mean": VotingRegressor(estimators=_fresh_estimators()),
            "voting_weighted": VotingRegressor(
                estimators=_fresh_estimators(),
                weights=weights,
            ),
            "stacking_ridge": StackingRegressor(
                estimators=_fresh_estimators(),
                final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 25)),
                cv=cv_tuples,
            ),
        }
    else:
        ensembles = {
            "voting_soft": VotingClassifier(
                estimators=_fresh_estimators(),
                voting="soft",
            ),
            "voting_weighted": VotingClassifier(
                estimators=_fresh_estimators(),
                voting="soft",
                weights=weights,
            ),
            "stacking_lr": StackingClassifier(
                estimators=_fresh_estimators(),
                final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
                cv=cv_tuples,
            ),
        }

    return ensembles, selected_names, weights
