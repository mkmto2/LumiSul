"""Strict nested cross-validation trainer for molecular fingerprint models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV

from lumisul_training.config import ExperimentConfig
from lumisul_training.data import LoadedDataset, filter_training_outliers
from lumisul_training.features.fingerprints import (
    FingerprintFeatureMatrix,
    FingerprintFeaturizer,
)
from lumisul_training.metrics import (
    apply_binary_threshold,
    build_baseline_feature_block,
    compute_classification_metrics,
    compute_delta_residual,
    compute_regression_metrics,
    extract_metric,
    forward_target_transform,
    inverse_target_transform,
    maximize_score_to_metric,
    metric_to_maximize_score,
    reconstruct_from_delta,
    summarize_fold_metrics,
    tune_binary_threshold,
)
from lumisul_training.models.ensembles import (
    build_nested_ensembles,
    optimize_ensemble_weights,
)
from lumisul_training.models.tabular import (
    TREE_MODEL_NAMES,
    build_tabular_pipeline,
    suggest_tabular_params,
)
from lumisul_training.runtime import (
    emit_step_result,
    format_metrics_inline,
    get_device_label,
    suppress_all_warnings,
)
from lumisul_training.seeding import derive_seed, set_global_seed
from lumisul_training.splits import FoldSplit, build_nested_cv_plan, make_cv_splits

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _predict_with_proba(
    model,
    X: np.ndarray,
    task: str,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    y_pred = np.asarray(model.predict(X))
    if task == "regression":
        return y_pred.astype(np.float64), None

    y_pred_int = y_pred.astype(np.int64)
    y_proba: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        raw_prob = np.asarray(model.predict_proba(X), dtype=np.float64)
        # Align probability columns if a fold saw a subset of classes
        classes = getattr(model, "classes_", None)
        if classes is not None and len(classes) != n_classes:
            aligned = np.zeros((len(X), n_classes), dtype=np.float64)
            for col_i, cls_val in enumerate(classes):
                aligned[:, int(cls_val)] = raw_prob[:, col_i]
            y_proba = aligned
        else:
            y_proba = raw_prob
    return y_pred_int, y_proba


def _compute_metrics(
    task: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    n_classes: int,
) -> dict[str, Any]:
    if task == "regression":
        return compute_regression_metrics(y_true, y_pred)
    return compute_classification_metrics(
        y_true, y_pred, y_proba=y_proba, n_classes=n_classes
    )


def _make_tpe_sampler(seed: int) -> optuna.samplers.BaseSampler:
    try:
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    except TypeError:
        return optuna.samplers.TPESampler(seed=seed)


def _evaluate_inner_cv(
    X_split: np.ndarray,
    y_phys_split: np.ndarray,
    y_fit_split: np.ndarray,
    inner_splits: list[FoldSplit],
    model_name: str,
    params: dict[str, Any],
    cfg: ExperimentConfig,
    continuous_indices: list[int],
    count_indices: list[int],
    n_classes: int,
    seed: int,
    baseline_split: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None, int | None]:
    """Evaluate one candidate hyperparameter set strictly inside ``outer_train`` via inner CV."""
    n = len(y_phys_split)
    is_delta = cfg.task == "regression" and baseline_split is not None
    oof_pred_phys = (
        np.zeros(n, dtype=np.float64)
        if cfg.task == "regression"
        else np.zeros(n, dtype=np.int64)
    )
    oof_pred_model = (
        np.zeros(n, dtype=np.float64)
        if cfg.task == "regression"
        else np.zeros(n, dtype=np.int64)
    )
    oof_proba = (
        np.zeros((n, n_classes), dtype=np.float64)
        if cfg.task == "classification"
        else None
    )
    es_rounds = cfg.fingerprint.early_stopping_rounds
    use_es = bool(es_rounds and es_rounds > 0 and model_name in ("xgboost", "lightgbm"))
    sel_metric = cfg.resolved_selection_metric()
    t_transform = cfg.cv.target_transform if cfg.task == "regression" else "none"
    pipe_t_transform = "none" if is_delta else t_transform
    best_iterations: list[int] = []

    for inner in inner_splits:
        X_in_tr = X_split[inner.train_idx]
        y_in_tr = y_fit_split[inner.train_idx]
        X_in_val = X_split[inner.test_idx]
        y_in_val_fit = y_fit_split[inner.test_idx]
        b_in_val = baseline_split[inner.test_idx] if baseline_split is not None else None

        if cfg.task == "regression" and cfg.cv.remove_outliers_train_only:
            keep = filter_training_outliers(
                y_in_tr,
                method=cfg.cv.outlier_method,
                threshold=cfg.cv.outlier_threshold,
            )
            X_in_tr = X_in_tr[keep]
            y_in_tr = y_in_tr[keep]

        can_es_fold = use_es
        if can_es_fold and cfg.task == "classification":
            tr_classes = set(np.unique(y_in_tr).tolist())
            val_classes = set(np.unique(y_in_val_fit).tolist())
            if len(tr_classes) < n_classes or not val_classes.issubset(tr_classes):
                can_es_fold = False

        fold_params = dict(params)
        if use_es and not can_es_fold:
            fold_params["n_estimators"] = min(200, int(fold_params.get("n_estimators", 200)))

        pipe = build_tabular_pipeline(
            model_name=model_name,
            task=cfg.task,
            params=fold_params,
            n_features=X_split.shape[1],
            continuous_indices=continuous_indices,
            count_indices=count_indices,
            seed=derive_seed(seed, inner.fold_id),
            n_classes=n_classes,
            scale_target_for_linear=cfg.fingerprint.scale_target_for_linear,
            n_jobs=1,
            device=cfg.fingerprint.device,
            early_stopping_rounds=(es_rounds if (can_es_fold and model_name == "xgboost") else None),
            target_transform=("none" if can_es_fold else pipe_t_transform),
            selection_metric=sel_metric,
            match_loss_to_metric=cfg.fingerprint.match_loss_to_metric,
        )

        if can_es_fold and model_name == "xgboost":
            prep = pipe.named_steps["preprocess"]
            est = pipe.named_steps["estimator"]
            X_tr_es = np.asarray(prep.fit_transform(X_in_tr), dtype=np.float32)
            X_val_f32 = np.asarray(prep.transform(X_in_val), dtype=np.float32)
            y_tr_es = (
                forward_target_transform(y_in_tr, pipe_t_transform)
                if cfg.task == "regression"
                else y_in_tr
            )
            y_val_es = (
                forward_target_transform(y_in_val_fit, pipe_t_transform)
                if cfg.task == "regression"
                else y_in_val_fit
            )
            est.fit(
                X_tr_es,
                y_tr_es,
                eval_set=[(X_val_f32, y_val_es)],
                verbose=False,
            )
            raw_best = getattr(est, "best_iteration", None)
            best_iterations.append(
                int(raw_best) + 1 if raw_best is not None else int(fold_params["n_estimators"])
            )
            raw_pred, proba = _predict_with_proba(pipe, X_in_val, cfg.task, n_classes)
            if cfg.task == "regression" and pipe_t_transform != "none":
                raw_pred = inverse_target_transform(raw_pred, pipe_t_transform)
        elif can_es_fold and model_name == "lightgbm":
            import lightgbm as lgb

            prep = pipe.named_steps["preprocess"]
            est = pipe.named_steps["estimator"]
            X_tr_es = np.asarray(prep.fit_transform(X_in_tr), dtype=np.float32)
            X_val_f32 = np.asarray(prep.transform(X_in_val), dtype=np.float32)
            y_tr_es = (
                forward_target_transform(y_in_tr, pipe_t_transform)
                if cfg.task == "regression"
                else y_in_tr
            )
            y_val_es = (
                forward_target_transform(y_in_val_fit, pipe_t_transform)
                if cfg.task == "regression"
                else y_in_val_fit
            )
            est.fit(
                X_tr_es,
                y_tr_es,
                eval_set=[(X_val_f32, y_val_es)],
                callbacks=[lgb.early_stopping(stopping_rounds=int(es_rounds), verbose=False)],
            )
            raw_best = getattr(est, "best_iteration_", None)
            best_iterations.append(
                int(raw_best) if (raw_best is not None and int(raw_best) > 0) else int(fold_params["n_estimators"])
            )
            raw_pred, proba = _predict_with_proba(pipe, X_in_val, cfg.task, n_classes)
            if cfg.task == "regression" and pipe_t_transform != "none":
                raw_pred = inverse_target_transform(raw_pred, pipe_t_transform)
        else:
            pipe.fit(X_in_tr, y_in_tr)
            raw_pred, proba = _predict_with_proba(pipe, X_in_val, cfg.task, n_classes)

        oof_pred_model[inner.test_idx] = raw_pred
        if is_delta and b_in_val is not None:
            pred_phys = reconstruct_from_delta(raw_pred, b_in_val, transform=t_transform)
        else:
            pred_phys = raw_pred
        oof_pred_phys[inner.test_idx] = pred_phys
        if oof_proba is not None and proba is not None:
            oof_proba[inner.test_idx] = proba

    resolved_n_estimators: int | None = None
    if best_iterations:
        k = len(inner_splits)
        scale_factor = float(k) / max(1.0, float(k - 1))
        med_iter = float(np.median(best_iterations))
        resolved_n_estimators = max(20, min(1500, int(round(med_iter * scale_factor))))

    metrics = _compute_metrics(cfg.task, y_phys_split, oof_pred_phys, oof_proba, n_classes)
    score = metric_to_maximize_score(sel_metric, extract_metric(metrics, sel_metric))
    return score, oof_pred_phys, oof_pred_model, oof_proba, resolved_n_estimators


def _tune_model_on_split(
    X_split: np.ndarray,
    y_phys_split: np.ndarray,
    y_fit_split: np.ndarray,
    inner_splits: list[FoldSplit],
    model_name: str,
    cfg: ExperimentConfig,
    continuous_indices: list[int],
    count_indices: list[int],
    n_classes: int,
    seed: int,
    stage_label: str = "Inner",
    baseline_split: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run inner Optuna HPO for a single tabular model strictly on ``(X_split, y_split)``."""
    min_inner_train = min(len(s.train_idx) for s in inner_splits)
    sel_metric = cfg.resolved_selection_metric()
    use_es = bool(
        cfg.fingerprint.early_stopping_rounds
        and cfg.fingerprint.early_stopping_rounds > 0
        and model_name in ("xgboost", "lightgbm")
    )
    best_state: dict[str, Any] = {
        "score": -float("inf"),
        "params": None,
        "inner_oof_pred": None,
        "inner_oof_model_pred": None,
        "inner_oof_proba": None,
    }

    def objective(trial: optuna.Trial) -> float:
        t_trial = time.time()
        params = suggest_tabular_params(
            trial=trial,
            model_name=model_name,
            task=cfg.task,
            n_train=min_inner_train,
            use_early_stopping=use_es,
            has_continuous=bool(continuous_indices),
        )
        try:
            score, oof_pred, oof_model_pred, oof_proba, resolved_n_est = _evaluate_inner_cv(
                X_split=X_split,
                y_phys_split=y_phys_split,
                y_fit_split=y_fit_split,
                inner_splits=inner_splits,
                model_name=model_name,
                params=params,
                cfg=cfg,
                continuous_indices=continuous_indices,
                count_indices=count_indices,
                n_classes=n_classes,
                seed=derive_seed(seed, trial.number),
                baseline_split=baseline_split,
            )
        except Exception as exc:
            logger.debug("Trial %d failed for %s: %s", trial.number, model_name, exc)
            if cfg.output.log_each_trial:
                emit_step_result(
                    f"[FP | {stage_label} | {model_name} | Trial {trial.number + 1}/{cfg.fingerprint.n_trials}] FAILED ({exc})"
                )
            return -float("inf")

        resolved_params = dict(params)
        if resolved_n_est is not None:
            resolved_params["n_estimators"] = int(resolved_n_est)

        if score > best_state["score"]:
            best_state["score"] = score
            best_state["params"] = resolved_params
            best_state["inner_oof_pred"] = oof_pred
            best_state["inner_oof_model_pred"] = oof_model_pred
            best_state["inner_oof_proba"] = oof_proba

        if cfg.output.log_each_trial:
            cur_val = maximize_score_to_metric(sel_metric, score)
            best_val = maximize_score_to_metric(sel_metric, best_state["score"])
            extra_es = f" | n_est*={resolved_n_est}" if resolved_n_est is not None else ""
            emit_step_result(
                f"[FP | {stage_label} | {model_name} | Trial {trial.number + 1}/{cfg.fingerprint.n_trials}] "
                f"inner {sel_metric}={cur_val:.4f} (best={best_val:.4f}){extra_es} | {time.time() - t_trial:.2f}s"
            )
        return score

    sampler = _make_tpe_sampler(seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=cfg.fingerprint.n_trials,
        timeout=cfg.fingerprint.timeout_per_model,
        show_progress_bar=False,
    )

    if best_state["params"] is None:
        raise RuntimeError(f"All Optuna trials failed for model '{model_name}'.")

    decision_threshold = 0.5
    final_inner_score = float(best_state["score"])
    if (
        cfg.task == "classification"
        and n_classes == 2
        and cfg.cv.tune_classification_threshold
        and best_state["inner_oof_proba"] is not None
    ):
        decision_threshold = tune_binary_threshold(
            y_phys_split, best_state["inner_oof_proba"], selection_metric=sel_metric
        )
        cal_pred = apply_binary_threshold(
            best_state["inner_oof_proba"], best_state["inner_oof_pred"], threshold=decision_threshold
        )
        cal_m = compute_classification_metrics(
            y_phys_split, cal_pred, y_proba=best_state["inner_oof_proba"], n_classes=n_classes
        )
        final_inner_score = metric_to_maximize_score(
            sel_metric, extract_metric(cal_m, sel_metric)
        )

    return {
        "model_name": model_name,
        "best_params": best_state["params"],
        "decision_threshold": float(decision_threshold),
        "inner_score_max": final_inner_score,
        "inner_metric_value": maximize_score_to_metric(sel_metric, final_inner_score),
        "inner_oof_pred": best_state["inner_oof_pred"],
        "inner_oof_model_pred": best_state["inner_oof_model_pred"],
        "inner_oof_proba": best_state["inner_oof_proba"],
        "n_trials": len(study.trials),
    }


def _evaluate_ensembles_from_inner_oof(
    task: str,
    y_phys_split: np.ndarray,
    y_fit_split: np.ndarray,
    inner_splits: list[FoldSplit],
    selected_names: list[str],
    weights: list[float],
    tuned_map: dict[str, dict[str, Any]],
    selection_metric: str,
    n_classes: int,
    seed: int,
    tune_threshold: bool = True,
    baseline_split: np.ndarray | None = None,
    target_transform: str = "none",
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute leak-free inner-CV OOF scores and calibrated binary thresholds for Voting & Stacking."""
    scores: dict[str, float] = {}
    thresholds: dict[str, float] = {}
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(w.sum()))

    if task == "regression":
        is_delta = baseline_split is not None
        preds_m = np.stack([tuned_map[m]["inner_oof_model_pred"] for m in selected_names], axis=0)
        mean_m = preds_m.mean(axis=0)
        w_m = np.tensordot(w, preds_m, axes=([0], [0]))

        mean_pred = (
            reconstruct_from_delta(mean_m, baseline_split, transform=target_transform)
            if is_delta
            else mean_m
        )
        w_pred = (
            reconstruct_from_delta(w_m, baseline_split, transform=target_transform)
            if is_delta
            else w_m
        )

        m_mean = compute_regression_metrics(y_phys_split, mean_pred)
        m_w = compute_regression_metrics(y_phys_split, w_pred)
        scores["voting_mean"] = metric_to_maximize_score(
            selection_metric, extract_metric(m_mean, selection_metric)
        )
        scores["voting_weighted"] = metric_to_maximize_score(
            selection_metric, extract_metric(m_w, selection_metric)
        )

        meta_X = preds_m.T  # (N, M) in exact fit target space (residual when delta-learning)
        stack_oof_m = np.zeros(len(y_phys_split), dtype=np.float64)
        try:
            for s in inner_splits:
                meta = RidgeCV(alphas=np.logspace(-3, 3, 25))
                meta.fit(meta_X[s.train_idx], y_fit_split[s.train_idx])
                stack_oof_m[s.test_idx] = meta.predict(meta_X[s.test_idx])
            stack_oof_phys = (
                reconstruct_from_delta(stack_oof_m, baseline_split, transform=target_transform)
                if is_delta
                else stack_oof_m
            )
            m_stack = compute_regression_metrics(y_phys_split, stack_oof_phys)
            scores["stacking_ridge"] = metric_to_maximize_score(
                selection_metric, extract_metric(m_stack, selection_metric)
            )
        except Exception:
            pass
    else:
        probas = [tuned_map[m]["inner_oof_proba"] for m in selected_names]
        if all(p is not None for p in probas):
            stack = np.stack(probas, axis=0)  # (M, N, C)
            mean_p = stack.mean(axis=0)
            w_p = np.tensordot(w, stack, axes=([0], [0]))

            for ens_key, ens_prob in (("voting_soft", mean_p), ("voting_weighted", w_p)):
                thr = (
                    tune_binary_threshold(y_phys_split, ens_prob, selection_metric=selection_metric)
                    if (n_classes == 2 and tune_threshold)
                    else 0.5
                )
                thresholds[ens_key] = float(thr)
                ens_pred = apply_binary_threshold(
                    ens_prob, ens_prob.argmax(axis=1), threshold=thr
                )
                m_e = compute_classification_metrics(
                    y_phys_split, ens_pred, y_proba=ens_prob, n_classes=n_classes
                )
                scores[ens_key] = metric_to_maximize_score(
                    selection_metric, extract_metric(m_e, selection_metric)
                )

            if n_classes == 2:
                meta_X = np.hstack([p[:, 1:2] for p in probas])
            else:
                meta_X = np.hstack(probas)
            stack_oof_pred = np.zeros(len(y_phys_split), dtype=np.int64)
            stack_oof_proba = np.zeros((len(y_phys_split), n_classes), dtype=np.float64)
            try:
                for s in inner_splits:
                    meta = LogisticRegression(max_iter=2000, random_state=seed)
                    meta.fit(meta_X[s.train_idx], y_phys_split[s.train_idx])
                    p_pred, p_prob = _predict_with_proba(
                        meta, meta_X[s.test_idx], "classification", n_classes
                    )
                    stack_oof_pred[s.test_idx] = p_pred
                    if p_prob is not None:
                        stack_oof_proba[s.test_idx] = p_prob
                thr_s = (
                    tune_binary_threshold(
                        y_phys_split, stack_oof_proba, selection_metric=selection_metric
                    )
                    if (n_classes == 2 and tune_threshold)
                    else 0.5
                )
                thresholds["stacking_lr"] = float(thr_s)
                cal_stack_pred = apply_binary_threshold(
                    stack_oof_proba, stack_oof_pred, threshold=thr_s
                )
                m_stack = compute_classification_metrics(
                    y_phys_split, cal_stack_pred, y_proba=stack_oof_proba, n_classes=n_classes
                )
                scores["stacking_lr"] = metric_to_maximize_score(
                    selection_metric, extract_metric(m_stack, selection_metric)
                )
            except Exception:
                pass
    return scores, thresholds


def _remap_splits_for_keep_mask(
    inner_splits: list[FoldSplit],
    keep_mask: np.ndarray,
    y_filtered: np.ndarray,
    groups_filtered: np.ndarray | None,
    task: str,
    grouped: bool,
    seed: int,
) -> list[FoldSplit]:
    """Remap inner CV splits onto a train-only outlier-filtered subset while preserving groups."""
    if bool(np.all(keep_mask)):
        return inner_splits

    old_to_new: dict[int, int] = {}
    cursor = 0
    for old_i, keep in enumerate(keep_mask.tolist()):
        if keep:
            old_to_new[old_i] = cursor
            cursor += 1

    remapped: list[FoldSplit] = []
    valid = True
    for s in inner_splits:
        new_tr = np.asarray([old_to_new[i] for i in s.train_idx.tolist() if i in old_to_new], dtype=np.int64)
        new_te = np.asarray([old_to_new[i] for i in s.test_idx.tolist() if i in old_to_new], dtype=np.int64)
        if len(new_tr) == 0 or len(new_te) == 0:
            valid = False
            break
        remapped.append(FoldSplit(fold_id=s.fold_id, train_idx=new_tr, test_idx=new_te))

    if valid and remapped:
        return remapped

    return make_cv_splits(
        y=y_filtered,
        groups=groups_filtered,
        n_splits=min(len(inner_splits), len(y_filtered)),
        task=task,
        grouped=grouped,
        seed=seed,
        allow_reduce_splits=True,
    )


def _fit_and_predict_single(
    model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    cfg: ExperimentConfig,
    n_classes: int,
    keep_mask: np.ndarray | None = None,
) -> tuple[Any, np.ndarray, np.ndarray | None]:
    """Fit ``model`` strictly on ``(X_tr, y_tr)`` and predict ONCE on ``X_te``."""
    X_fit, y_fit = X_tr, y_tr
    if keep_mask is not None:
        X_fit = X_fit[keep_mask]
        y_fit = y_fit[keep_mask]
    elif cfg.task == "regression" and cfg.cv.remove_outliers_train_only:
        mask = filter_training_outliers(
            y_fit,
            method=cfg.cv.outlier_method,
            threshold=cfg.cv.outlier_threshold,
        )
        X_fit = X_fit[mask]
        y_fit = y_fit[mask]

    model.fit(X_fit, y_fit)
    pred, proba = _predict_with_proba(model, X_te, cfg.task, n_classes)
    return model, pred, proba


def run_fingerprint_nested_cv(
    cfg: ExperimentConfig,
    dataset: LoadedDataset,
    run_dir: str | Path,
) -> dict[str, Any]:
    """Execute strict nested CV + full-data refit for molecular fingerprint models."""
    if cfg.output.ignore_warnings:
        suppress_all_warnings()
    t0 = time.time()
    set_global_seed(cfg.cv.seed)
    out_root = Path(run_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    assert dataset.smiles is not None
    featurizer = FingerprintFeaturizer(cfg.fingerprint)
    feat_mat: FingerprintFeatureMatrix = featurizer.transform_smiles(dataset.smiles)
    t_transform = cfg.cv.target_transform if cfg.task == "regression" else "none"
    is_delta = cfg.task == "regression" and dataset.baseline is not None
    pipe_t_transform = "none" if is_delta else t_transform

    if dataset.extra_features is not None and dataset.extra_features.shape[1] > 0:
        start_idx = feat_mat.n_features
        extra_arr = np.asarray(dataset.extra_features, dtype=np.float32)
        new_X = np.hstack([feat_mat.X, extra_arr]).astype(np.float32, copy=False)
        new_names = list(feat_mat.feature_names) + list(dataset.extra_feature_names)
        new_slices = dict(feat_mat.block_slices)
        new_slices["extra"] = (start_idx, start_idx + extra_arr.shape[1])
        new_cont = list(feat_mat.continuous_indices) + list(
            range(start_idx, start_idx + extra_arr.shape[1])
        )
        feat_mat = FingerprintFeatureMatrix(
            X=new_X,
            feature_names=new_names,
            block_slices=new_slices,
            continuous_indices=new_cont,
            count_indices=list(feat_mat.count_indices),
        )

    baseline_feature_added = False
    if is_delta and cfg.cv.include_baseline_as_feature:
        assert dataset.baseline is not None
        b_block, b_names = build_baseline_feature_block(
            dataset.baseline,
            dataset.baseline_col or "baseline",
            transform=t_transform,
        )
        start_idx = feat_mat.n_features
        new_X = np.hstack([feat_mat.X, b_block]).astype(np.float32, copy=False)
        new_names = list(feat_mat.feature_names) + b_names
        new_slices = dict(feat_mat.block_slices)
        new_slices["baseline"] = (start_idx, start_idx + b_block.shape[1])
        new_cont = list(feat_mat.continuous_indices) + list(
            range(start_idx, start_idx + b_block.shape[1])
        )
        feat_mat = FingerprintFeatureMatrix(
            X=new_X,
            feature_names=new_names,
            block_slices=new_slices,
            continuous_indices=new_cont,
            count_indices=list(feat_mat.count_indices),
        )
        baseline_feature_added = True

    X = feat_mat.X
    y = dataset.y
    baseline = dataset.baseline if is_delta else None
    y_fit_all = (
        compute_delta_residual(y, baseline, transform=t_transform)
        if (is_delta and baseline is not None)
        else y
    )
    baseline_only_metrics = (
        compute_regression_metrics(y, baseline)
        if (is_delta and baseline is not None)
        else None
    )
    n_samples = dataset.n_samples
    n_classes = dataset.n_classes if cfg.task == "classification" else 1
    sel_metric = cfg.resolved_selection_metric()
    model_names = cfg.fingerprint.resolved_models(cfg.task)
    grouped = cfg.data.grouping != "none"

    plan = build_nested_cv_plan(
        y=y,
        groups=dataset.groups,
        outer_folds=cfg.cv.outer_folds,
        inner_folds=cfg.cv.inner_folds,
        task=cfg.task,
        grouped=grouped,
        seed=cfg.cv.seed,
        stratify_regression=cfg.cv.stratify_regression,
    )

    enable_ensembles = cfg.fingerprint.enable_ensembles and len(model_names) >= 2
    ensemble_names = (
        (["voting_mean", "voting_weighted", "stacking_ridge"] if cfg.task == "regression"
         else ["voting_soft", "voting_weighted", "stacking_lr"])
        if enable_ensembles
        else []
    )
    track_nested_best = len(model_names) > 1 or enable_ensembles
    all_candidates = list(model_names) + list(ensemble_names) + (
        ["nested_best"] if track_nested_best else []
    )

    oof_preds: dict[str, np.ndarray] = {
        name: (
            np.zeros(n_samples, dtype=np.float64)
            if cfg.task == "regression"
            else np.zeros(n_samples, dtype=np.int64)
        )
        for name in all_candidates
    }
    oof_probas: dict[str, np.ndarray | None] = {
        name: (
            np.zeros((n_samples, n_classes), dtype=np.float64)
            if cfg.task == "classification"
            else None
        )
        for name in all_candidates
    }
    outer_fold_assignments = np.zeros(n_samples, dtype=np.int64)
    per_candidate_fold_metrics: dict[str, list[dict[str, Any]]] = {
        name: [] for name in all_candidates
    }
    fold_audit_records: list[dict[str, Any]] = []

    delta_tag = f" | DELTA({dataset.baseline_col}, {t_transform})" if is_delta else f" | transform={t_transform}"
    emit_step_result(
        f"=== Fingerprint Nested CV | task={cfg.task} | device={get_device_label(cfg.fingerprint.device)} | "
        f"samples={n_samples} | features={feat_mat.n_features} (rdkit2d={cfg.fingerprint.use_rdkit_descriptors}, "
        f"extra={len(dataset.extra_feature_names)}){delta_tag} | "
        f"outer={cfg.cv.outer_folds} x inner={cfg.cv.inner_folds} | grouping={cfg.data.grouping} | models={model_names} ==="
    )
    if baseline_only_metrics is not None:
        emit_step_result(
            f"  [Physics Baseline Only ({dataset.baseline_col})] {format_metrics_inline(cfg.task, baseline_only_metrics)}"
        )

    # ── Strict Outer Nested CV Loop ────────────────────────────────────────────
    for fold_plan in plan:
        f_id = fold_plan.outer_fold
        t_fold = time.time()
        stage_lbl = f"Outer {f_id}/{cfg.cv.outer_folds}"
        tr_idx = fold_plan.outer_train_idx
        te_idx = fold_plan.outer_test_idx
        outer_fold_assignments[te_idx] = f_id

        X_tr, y_tr_phys, y_tr_fit = X[tr_idx], y[tr_idx], y_fit_all[tr_idx]
        X_te, y_te_phys = X[te_idx], y[te_idx]
        b_tr = baseline[tr_idx] if baseline is not None else None
        b_te = baseline[te_idx] if baseline is not None else None
        g_tr = dataset.groups[tr_idx]

        fold_keep_mask = (
            filter_training_outliers(
                y_tr_fit,
                method=cfg.cv.outlier_method,
                threshold=cfg.cv.outlier_threshold,
            )
            if (cfg.task == "regression" and cfg.cv.remove_outliers_train_only)
            else np.ones(len(y_tr_fit), dtype=bool)
        )
        fold_stack_splits = _remap_splits_for_keep_mask(
            inner_splits=fold_plan.inner_splits,
            keep_mask=fold_keep_mask,
            y_filtered=y_tr_fit[fold_keep_mask],
            groups_filtered=g_tr[fold_keep_mask] if grouped else None,
            task=cfg.task,
            grouped=grouped,
            seed=derive_seed(cfg.cv.seed, f_id, 606),
        )

        fold_tuned: dict[str, dict[str, Any]] = {}
        fold_candidate_inner_scores: dict[str, float] = {}
        fold_candidate_outer_preds: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        fold_candidate_metrics: dict[str, dict[str, Any]] = {}

        # 1. Tune & refit each base model strictly on outer_train
        for m_idx, model_name in enumerate(model_names):
            t_model = time.time()
            m_seed = derive_seed(cfg.cv.seed, f_id, m_idx + 1, 101)
            tuned = _tune_model_on_split(
                X_split=X_tr,
                y_phys_split=y_tr_phys,
                y_fit_split=y_tr_fit,
                inner_splits=fold_plan.inner_splits,
                model_name=model_name,
                cfg=cfg,
                continuous_indices=feat_mat.continuous_indices,
                count_indices=feat_mat.count_indices,
                n_classes=n_classes,
                seed=m_seed,
                stage_label=stage_lbl,
                baseline_split=b_tr,
            )
            fold_tuned[model_name] = tuned
            fold_candidate_inner_scores[model_name] = tuned["inner_score_max"]

            refit_pipe = build_tabular_pipeline(
                model_name=model_name,
                task=cfg.task,
                params=tuned["best_params"],
                n_features=feat_mat.n_features,
                continuous_indices=feat_mat.continuous_indices,
                count_indices=feat_mat.count_indices,
                seed=derive_seed(m_seed, 555),
                n_classes=n_classes,
                scale_target_for_linear=cfg.fingerprint.scale_target_for_linear,
                n_jobs=cfg.fingerprint.n_jobs,
                device=cfg.fingerprint.device,
                target_transform=pipe_t_transform,
                selection_metric=sel_metric,
                match_loss_to_metric=cfg.fingerprint.match_loss_to_metric,
            )
            _, raw_pred_te, proba_te = _fit_and_predict_single(
                refit_pipe, X_tr, y_tr_fit, X_te, cfg, n_classes
            )
            pred_te = (
                reconstruct_from_delta(raw_pred_te, b_te, transform=t_transform)
                if (is_delta and b_te is not None)
                else raw_pred_te
            )
            m_thr = float(tuned.get("decision_threshold", 0.5))
            if cfg.task == "classification" and n_classes == 2 and proba_te is not None:
                pred_te = apply_binary_threshold(proba_te, pred_te, threshold=m_thr)

            oof_preds[model_name][te_idx] = pred_te
            if oof_probas[model_name] is not None and proba_te is not None:
                oof_probas[model_name][te_idx] = proba_te

            m_outer = _compute_metrics(cfg.task, y_te_phys, pred_te, proba_te, n_classes)
            per_candidate_fold_metrics[model_name].append(m_outer)
            fold_candidate_outer_preds[model_name] = (pred_te, proba_te)
            fold_candidate_metrics[model_name] = {
                "best_params": tuned["best_params"],
                "decision_threshold": m_thr,
                "inner_metric": tuned["inner_metric_value"],
                "outer_metrics": m_outer,
            }
            emit_step_result(
                f"[FP | {stage_lbl} | Model {model_name}] inner {sel_metric}={tuned['inner_metric_value']:.4f} "
                f"-> outer {format_metrics_inline(cfg.task, m_outer)} ({time.time() - t_model:.2f}s)"
            )

        # 2. Build & refit leak-free ensembles strictly from outer_train's inner CV rankings
        ens_top_models: list[str] = []
        ens_weights: list[float] = []
        if enable_ensembles:
            ranked = sorted(
                model_names,
                key=lambda nm: fold_tuned[nm]["inner_score_max"],
                reverse=True,
            )
            ranked_factories = [
                (
                    nm,
                    (
                        lambda nm=nm, idx=idx: build_tabular_pipeline(
                            model_name=nm,
                            task=cfg.task,
                            params=fold_tuned[nm]["best_params"],
                            n_features=feat_mat.n_features,
                            continuous_indices=feat_mat.continuous_indices,
                            count_indices=feat_mat.count_indices,
                            seed=derive_seed(cfg.cv.seed, f_id, idx + 1, 888),
                            n_classes=n_classes,
                            scale_target_for_linear=cfg.fingerprint.scale_target_for_linear,
                            n_jobs=1,
                            device=cfg.fingerprint.device,
                            target_transform=pipe_t_transform,
                            selection_metric=sel_metric,
                            match_loss_to_metric=cfg.fingerprint.match_loss_to_metric,
                        )
                    ),
                    fold_tuned[nm]["inner_score_max"],
                )
                for idx, nm in enumerate(ranked)
            ]
            top_names_cand = ranked[: max(2, min(cfg.fingerprint.top_n_ensemble, len(ranked)))]
            opt_oofs = (
                [fold_tuned[nm]["inner_oof_model_pred"] for nm in top_names_cand]
                if cfg.task == "regression"
                else [fold_tuned[nm]["inner_oof_proba"] for nm in top_names_cand]
            )
            custom_w = (
                optimize_ensemble_weights(
                    task=cfg.task,
                    y_true=(y_tr_fit if cfg.task == "regression" else y_tr_phys),
                    oof_predictions=opt_oofs,
                    fallback_scores=[fold_tuned[nm]["inner_score_max"] for nm in top_names_cand],
                    selection_metric=sel_metric,
                )
                if all(o is not None for o in opt_oofs)
                else None
            )
            ensembles, ens_top_models, ens_weights = build_nested_ensembles(
                task=cfg.task,
                ranked_models=ranked_factories,
                inner_splits=fold_stack_splits,
                top_n=cfg.fingerprint.top_n_ensemble,
                seed=derive_seed(cfg.cv.seed, f_id, 909),
                custom_weights=custom_w,
            )
            ensemble_inner_scores, ensemble_thresholds = _evaluate_ensembles_from_inner_oof(
                task=cfg.task,
                y_phys_split=y_tr_phys,
                y_fit_split=y_tr_fit,
                inner_splits=fold_plan.inner_splits,
                selected_names=ens_top_models,
                weights=ens_weights,
                tuned_map=fold_tuned,
                selection_metric=sel_metric,
                n_classes=n_classes,
                seed=derive_seed(cfg.cv.seed, f_id, 911),
                tune_threshold=cfg.cv.tune_classification_threshold,
                baseline_split=b_tr,
                target_transform=t_transform,
            )

            for ens_name, ens_model in ensembles.items():
                t_ens = time.time()
                _, raw_pred_te, proba_te = _fit_and_predict_single(
                    ens_model, X_tr, y_tr_fit, X_te, cfg, n_classes, keep_mask=fold_keep_mask
                )
                pred_te = (
                    reconstruct_from_delta(raw_pred_te, b_te, transform=t_transform)
                    if (is_delta and b_te is not None)
                    else raw_pred_te
                )
                ens_thr = float(ensemble_thresholds.get(ens_name, 0.5))
                if cfg.task == "classification" and n_classes == 2 and proba_te is not None:
                    pred_te = apply_binary_threshold(proba_te, pred_te, threshold=ens_thr)

                oof_preds[ens_name][te_idx] = pred_te
                if oof_probas[ens_name] is not None and proba_te is not None:
                    oof_probas[ens_name][te_idx] = proba_te

                m_outer = _compute_metrics(cfg.task, y_te_phys, pred_te, proba_te, n_classes)
                per_candidate_fold_metrics[ens_name].append(m_outer)
                fold_candidate_outer_preds[ens_name] = (pred_te, proba_te)
                if ens_name in ensemble_inner_scores:
                    fold_candidate_inner_scores[ens_name] = ensemble_inner_scores[ens_name]
                fold_candidate_metrics[ens_name] = {
                    "top_models": ens_top_models,
                    "weights": ens_weights if "weighted" in ens_name else None,
                    "decision_threshold": ens_thr,
                    "inner_metric": (
                        maximize_score_to_metric(sel_metric, ensemble_inner_scores[ens_name])
                        if ens_name in ensemble_inner_scores
                        else None
                    ),
                    "outer_metrics": m_outer,
                }
                emit_step_result(
                    f"[FP | {stage_lbl} | Ensemble {ens_name}] outer {format_metrics_inline(cfg.task, m_outer)} "
                    f"({time.time() - t_ens:.2f}s)"
                )

        # 3. Leak-free outer-fold winner selected STRICTLY by inner CV score on outer_train
        best_fold_candidate = max(
            fold_candidate_inner_scores.items(),
            key=lambda kv: kv[1],
        )[0]
        if track_nested_best:
            win_pred, win_proba = fold_candidate_outer_preds[best_fold_candidate]
            oof_preds["nested_best"][te_idx] = win_pred
            if oof_probas["nested_best"] is not None and win_proba is not None:
                oof_probas["nested_best"][te_idx] = win_proba
            m_win = _compute_metrics(cfg.task, y_te_phys, win_pred, win_proba, n_classes)
            per_candidate_fold_metrics["nested_best"].append(m_win)

        fold_audit_records.append(
            {
                "outer_fold": f_id,
                "outer_train_rows": [dataset.data_rows[i] for i in tr_idx.tolist()],
                "outer_test_rows": [dataset.data_rows[i] for i in te_idx.tolist()],
                "inner_validation_rows": [
                    [dataset.data_rows[i] for i in inner_val.tolist()]
                    for inner_val in fold_plan.inner_global_val_indices()
                ],
                "selected_candidate": best_fold_candidate,
                "ensemble_top_models": ens_top_models,
                "ensemble_weights": ens_weights,
                "candidates": fold_candidate_metrics,
            }
        )
        fold_primary_m = per_candidate_fold_metrics[
            "nested_best" if track_nested_best else model_names[0]
        ][-1]
        emit_step_result(
            f"[FP | {stage_lbl} | DONE] inner-selected={best_fold_candidate} -> "
            f"outer {format_metrics_inline(cfg.task, fold_primary_m)} | fold_time={time.time() - t_fold:.2f}s"
        )

    # ── Aggregate Nested-CV Metrics Across All Candidates ──────────────────────
    candidate_summaries: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    for name in all_candidates:
        overall = _compute_metrics(
            cfg.task, y, oof_preds[name], oof_probas[name], n_classes
        )
        fold_summary = summarize_fold_metrics(per_candidate_fold_metrics[name])
        candidate_summaries[name] = {
            "overall_oof": overall,
            "fold_summary": fold_summary,
        }
        row: dict[str, Any] = {"candidate": name}
        for k, v in overall.items():
            if k not in ("confusion_matrix", "n_samples"):
                row[f"oof_{k}"] = v
        for k, stats_d in fold_summary.items():
            row[f"fold_mean_{k}"] = stats_d["mean"]
            row[f"fold_std_{k}"] = stats_d["std"]
        comparison_rows.append(row)

    primary_candidate = "nested_best" if track_nested_best else model_names[0]

    # ── Full-Data Final Model Selection & Refit (For Deployment & SHAP) ────────
    emit_step_result("=== Fingerprint Final Refit (full-data inner CV selection) ===")
    full_inner_splits = make_cv_splits(
        y=y,
        groups=dataset.groups,
        n_splits=cfg.cv.inner_folds,
        task=cfg.task,
        grouped=grouped,
        seed=derive_seed(cfg.cv.seed, 7777),
        allow_reduce_splits=True,
        stratify_regression=cfg.cv.stratify_regression,
    )

    full_tuned: dict[str, dict[str, Any]] = {}
    full_candidate_scores: dict[str, float] = {}
    full_candidate_thresholds: dict[str, float] = {}
    full_refit_models: dict[str, Any] = {}

    full_keep_mask = (
        filter_training_outliers(
            y_fit_all,
            method=cfg.cv.outlier_method,
            threshold=cfg.cv.outlier_threshold,
        )
        if (cfg.task == "regression" and cfg.cv.remove_outliers_train_only)
        else np.ones(len(y_fit_all), dtype=bool)
    )
    X_full_fit = X[full_keep_mask]
    y_full_fit = y_fit_all[full_keep_mask]

    for m_idx, model_name in enumerate(model_names):
        t_m = time.time()
        m_seed = derive_seed(cfg.cv.seed, 9999, m_idx + 1)
        tuned = _tune_model_on_split(
            X_split=X,
            y_phys_split=y,
            y_fit_split=y_fit_all,
            inner_splits=full_inner_splits,
            model_name=model_name,
            cfg=cfg,
            continuous_indices=feat_mat.continuous_indices,
            count_indices=feat_mat.count_indices,
            n_classes=n_classes,
            seed=m_seed,
            stage_label="FinalRefit",
            baseline_split=baseline,
        )
        full_tuned[model_name] = tuned
        full_candidate_scores[model_name] = tuned["inner_score_max"]
        full_candidate_thresholds[model_name] = float(tuned.get("decision_threshold", 0.5))

        pipe = build_tabular_pipeline(
            model_name=model_name,
            task=cfg.task,
            params=tuned["best_params"],
            n_features=feat_mat.n_features,
            continuous_indices=feat_mat.continuous_indices,
            count_indices=feat_mat.count_indices,
            seed=derive_seed(m_seed, 555),
            n_classes=n_classes,
            scale_target_for_linear=cfg.fingerprint.scale_target_for_linear,
            n_jobs=cfg.fingerprint.n_jobs,
            device=cfg.fingerprint.device,
            target_transform=pipe_t_transform,
            selection_metric=sel_metric,
            match_loss_to_metric=cfg.fingerprint.match_loss_to_metric,
        )
        pipe.fit(X_full_fit, y_full_fit)
        full_refit_models[model_name] = pipe
        emit_step_result(
            f"[FP | FinalRefit | Model {model_name}] inner {sel_metric}={tuned['inner_metric_value']:.4f} "
            f"| refit on {len(y_full_fit)} samples ({time.time() - t_m:.2f}s)"
        )

    final_ens_top: list[str] = []
    final_ens_weights: list[float] = []
    if enable_ensembles:
        ranked_full = sorted(
            model_names,
            key=lambda nm: full_tuned[nm]["inner_score_max"],
            reverse=True,
        )
        ranked_factories = [
            (
                nm,
                (
                    lambda nm=nm, idx=idx: build_tabular_pipeline(
                        model_name=nm,
                        task=cfg.task,
                        params=full_tuned[nm]["best_params"],
                        n_features=feat_mat.n_features,
                        continuous_indices=feat_mat.continuous_indices,
                        count_indices=feat_mat.count_indices,
                        seed=derive_seed(cfg.cv.seed, 9999, idx + 1, 888),
                        n_classes=n_classes,
                        scale_target_for_linear=cfg.fingerprint.scale_target_for_linear,
                        n_jobs=1,
                        device=cfg.fingerprint.device,
                        target_transform=pipe_t_transform,
                        selection_metric=sel_metric,
                        match_loss_to_metric=cfg.fingerprint.match_loss_to_metric,
                    )
                ),
                full_tuned[nm]["inner_score_max"],
            )
            for idx, nm in enumerate(ranked_full)
        ]
        stack_splits = _remap_splits_for_keep_mask(
            inner_splits=full_inner_splits,
            keep_mask=full_keep_mask,
            y_filtered=y_full_fit,
            groups_filtered=dataset.groups[full_keep_mask] if grouped else None,
            task=cfg.task,
            grouped=grouped,
            seed=derive_seed(cfg.cv.seed, 7778),
        )
        top_names_full = ranked_full[: max(2, min(cfg.fingerprint.top_n_ensemble, len(ranked_full)))]
        opt_full_oofs = (
            [full_tuned[nm]["inner_oof_model_pred"] for nm in top_names_full]
            if cfg.task == "regression"
            else [full_tuned[nm]["inner_oof_proba"] for nm in top_names_full]
        )
        custom_full_w = (
            optimize_ensemble_weights(
                task=cfg.task,
                y_true=(y_fit_all if cfg.task == "regression" else y),
                oof_predictions=opt_full_oofs,
                fallback_scores=[full_tuned[nm]["inner_score_max"] for nm in top_names_full],
                selection_metric=sel_metric,
            )
            if all(o is not None for o in opt_full_oofs)
            else None
        )
        ensembles_full, final_ens_top, final_ens_weights = build_nested_ensembles(
            task=cfg.task,
            ranked_models=ranked_factories,
            inner_splits=stack_splits,
            top_n=cfg.fingerprint.top_n_ensemble,
            seed=derive_seed(cfg.cv.seed, 9999, 909),
            custom_weights=custom_full_w,
        )
        ensemble_full_scores, ensemble_full_thresholds = _evaluate_ensembles_from_inner_oof(
            task=cfg.task,
            y_phys_split=y,
            y_fit_split=y_fit_all,
            inner_splits=full_inner_splits,
            selected_names=final_ens_top,
            weights=final_ens_weights,
            tuned_map=full_tuned,
            selection_metric=sel_metric,
            n_classes=n_classes,
            seed=derive_seed(cfg.cv.seed, 9999, 911),
            tune_threshold=cfg.cv.tune_classification_threshold,
            baseline_split=baseline,
            target_transform=t_transform,
        )
        for ens_name, ens_model in ensembles_full.items():
            t_e = time.time()
            ens_model.fit(X_full_fit, y_full_fit)
            full_refit_models[ens_name] = ens_model
            if ens_name in ensemble_full_scores:
                full_candidate_scores[ens_name] = ensemble_full_scores[ens_name]
            full_candidate_thresholds[ens_name] = float(
                ensemble_full_thresholds.get(ens_name, 0.5)
            )
            emit_step_result(
                f"[FP | FinalRefit | Ensemble {ens_name}] refit on {len(y_full_fit)} samples ({time.time() - t_e:.2f}s)"
            )

    final_winner_name = max(full_candidate_scores.items(), key=lambda kv: kv[1])[0]
    final_winner_model = full_refit_models[final_winner_name]
    final_winner_threshold = float(full_candidate_thresholds.get(final_winner_name, 0.5))

    # Pick best refitted tree model for SHAP interpretability
    tree_candidates = [m for m in model_names if m in TREE_MODEL_NAMES]
    best_tree_name = (
        max(tree_candidates, key=lambda m: full_tuned[m]["inner_score_max"])
        if tree_candidates
        else None
    )

    elapsed_sec = float(time.time() - t0)

    # ── Persist Artifacts ──────────────────────────────────────────────────────
    cfg.to_json(out_root / "config.json")
    cfg.to_yaml(out_root / "config.yaml")

    # 1. OOF predictions table (primary candidate)
    oof_dict: dict[str, Any] = {
        "row_id": dataset.row_ids,
        "data_row": dataset.data_rows,
        "group": dataset.groups.tolist(),
        "outer_fold": outer_fold_assignments.tolist(),
        "observed": y.tolist(),
        "predicted": oof_preds[primary_candidate].tolist(),
    }
    if baseline is not None:
        oof_dict["baseline"] = baseline.tolist()
    if cfg.task == "classification" and oof_probas[primary_candidate] is not None:
        prob_arr = oof_probas[primary_candidate]
        assert prob_arr is not None
        for c in range(n_classes):
            oof_dict[f"prob_class_{c}"] = prob_arr[:, c].tolist()
    oof_df = pd.DataFrame(oof_dict)
    oof_df.to_csv(out_root / "oof_predictions.csv", index=False)

    # 2. Model comparison table (including physics baseline_only benchmark when delta-learning)
    if baseline_only_metrics is not None:
        b_row: dict[str, Any] = {"candidate": "baseline_only"}
        for k, v in baseline_only_metrics.items():
            if k not in ("confusion_matrix", "n_samples"):
                b_row[f"oof_{k}"] = v
        comparison_rows.insert(0, b_row)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out_root / "model_comparison.csv", index=False)

    # 3. Per-fold metrics table
    fold_metric_rows: list[dict[str, Any]] = []
    for name in all_candidates:
        for f_idx, fm in enumerate(per_candidate_fold_metrics[name], start=1):
            row = {"candidate": name, "outer_fold": f_idx}
            for k, v in fm.items():
                if k != "confusion_matrix":
                    row[k] = v
            fold_metric_rows.append(row)
    pd.DataFrame(fold_metric_rows).to_csv(out_root / "fold_metrics.csv", index=False)

    # 4. Evaluation audit JSON
    evaluation_payload: dict[str, Any] = {
        "model_type": "fingerprint",
        "task": cfg.task,
        "seed": cfg.cv.seed,
        "outer_folds": cfg.cv.outer_folds,
        "inner_folds": cfg.cv.inner_folds,
        "grouping": cfg.data.grouping,
        "selection_metric": sel_metric,
        "primary_candidate": primary_candidate,
        "n_samples": n_samples,
        "n_groups": dataset.n_groups,
        "n_features": feat_mat.n_features,
        "target_transform": t_transform,
        "delta_learning": {
            "enabled": bool(is_delta),
            "baseline_col": dataset.baseline_col,
            "target_transform": t_transform,
            "include_baseline_as_feature": bool(baseline_feature_added),
        },
        "baseline_only": baseline_only_metrics,
        "extra_feature_cols": list(dataset.extra_feature_names),
        "block_slices": {k: list(v) for k, v in feat_mat.block_slices.items()},
        "class_names": dataset.class_names,
        "label_mapping": dataset.label_mapping,
        "cutoffs_used": dataset.cutoffs_used,
        "rows_missing_target": dataset.rows_missing_target,
        "rows_invalid_smiles": dataset.rows_invalid_smiles,
        "rows_missing_baseline": dataset.rows_missing_baseline,
        "elapsed_seconds": elapsed_sec,
        "summary": candidate_summaries,
        "final_refit": {
            "winner_name": final_winner_name,
            "decision_threshold": final_winner_threshold,
            "best_tree_model": best_tree_name,
            "ensemble_top_models": final_ens_top,
            "ensemble_weights": final_ens_weights,
            "base_best_params": {
                m: full_tuned[m]["best_params"] for m in model_names
            },
            "base_inner_metrics": {
                m: full_tuned[m]["inner_metric_value"] for m in model_names
            },
        },
        "folds": fold_audit_records,
    }
    (out_root / "evaluation.json").write_text(
        json.dumps(evaluation_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 5. Self-contained deployment model bundle
    saved_models: dict[str, Any] = {final_winner_name: final_winner_model}
    if best_tree_name is not None:
        saved_models[best_tree_name] = full_refit_models[best_tree_name]
    if cfg.output.save_all_base_models:
        saved_models.update(full_refit_models)

    bundle = {
        "bundle_version": "2.3",
        "model_type": "fingerprint",
        "task": cfg.task,
        "winner_name": final_winner_name,
        "winner_model": final_winner_model,
        "decision_threshold": final_winner_threshold,
        "target_transform": t_transform,
        "delta_learning": {
            "enabled": bool(is_delta),
            "baseline_col": dataset.baseline_col,
            "target_transform": t_transform,
            "include_baseline_as_feature": bool(baseline_feature_added),
        },
        "extra_feature_cols": list(dataset.extra_feature_names),
        "best_tree_name": best_tree_name,
        "models": saved_models,
        "featurizer_config": featurizer.to_metadata(),
        "feature_names": feat_mat.feature_names,
        "block_slices": feat_mat.block_slices,
        "continuous_indices": feat_mat.continuous_indices,
        "count_indices": feat_mat.count_indices,
        "class_names": dataset.class_names,
        "label_mapping": dataset.label_mapping,
        "cutoffs_used": dataset.cutoffs_used,
        "smiles_col": cfg.data.smiles_col,
        "target_col": cfg.data.target_col,
        "config": cfg.to_dict(),
        "nested_cv_primary_oof": candidate_summaries[primary_candidate]["overall_oof"],
    }
    joblib.dump(bundle, out_root / "final_model.joblib")

    # 6. Optional visualizations and SHAP analysis
    if cfg.output.save_plots:
        from lumisul_training.plotting import generate_run_plots

        generate_run_plots(
            run_dir=out_root,
            evaluation=evaluation_payload,
            oof_df=oof_df,
            comparison_df=comparison_df,
        )

    if cfg.output.run_shap and best_tree_name is not None:
        from lumisul_training.explain import run_shap_analysis

        run_shap_analysis(
            run_dir=out_root,
            X=X,
            bundle=bundle,
            model_name=best_tree_name,
            max_samples=cfg.output.shap_max_samples,
            seed=cfg.cv.seed,
        )

    emit_step_result("=== Fingerprint Nested-CV Overall OOF Summary ===")
    if baseline_only_metrics is not None:
        emit_step_result(
            f"  {'baseline_only':<18}   | {format_metrics_inline(cfg.task, baseline_only_metrics)}"
        )
    for name in all_candidates:
        m_all = candidate_summaries[name]["overall_oof"]
        marker = " *" if name == primary_candidate else ""
        emit_step_result(
            f"  {name:<18}{marker:<2} | {format_metrics_inline(cfg.task, m_all)}"
        )
    emit_step_result(
        f"=== Fingerprint Nested CV Complete ({elapsed_sec:.1f}s) | final_winner={final_winner_name} | dir={out_root} ==="
    )
    return evaluation_payload
