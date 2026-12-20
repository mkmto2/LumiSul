"""Strict nested cross-validation trainer for 3D molecular GNN models with validation-guided epoch selection.

Key leak-free guarantees:
  1. Every outer fold runs its own isolated inner CV Optuna search strictly on ``outer_train``.
  2. Every model trained in inner CV and outer fitting monitors a strictly held-out validation
     split inside ``outer_train`` (``cv_ensemble`` across inner folds or ``val_split`` carved
     from ``outer_train``) to select its best-epoch checkpoint, trigger early stopping, and
     drive LR scheduling — while NEVER seeing ``outer_test``.
  3. ``outer_test`` is predicted strictly ONCE after outer training finishes.
  4. All node, edge, coordinate, and target scalers + class weights are fitted strictly on
     each model's own training subset.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from lumisul_training.config import ExperimentConfig, GNNConfig
from lumisul_training.data import LoadedDataset, filter_training_outliers
from lumisul_training.features.dmpnn import input_status
from lumisul_training.features.fingerprints import (
    RDKIT_2D_DESCRIPTOR_NAMES,
    compute_2d_fusion_features,
)
from lumisul_training.features.graphs import (
    GraphScaler,
    RawMolecularGraph,
    attach_global_features,
    load_molecular_graphs,
)
from lumisul_training.metrics import (
    apply_binary_threshold,
    build_baseline_feature_block,
    compute_classification_metrics,
    compute_delta_residual,
    compute_regression_metrics,
    extract_metric,
    maximize_score_to_metric,
    metric_to_maximize_score,
    reconstruct_from_delta,
    summarize_fold_metrics,
    tune_binary_threshold,
)
from lumisul_training.models.gnn import build_gnn_from_params, suggest_gnn_params
from lumisul_training.runtime import (
    configure_cuda_acceleration,
    emit_step_result,
    format_metrics_inline,
    get_device_label,
    suppress_all_warnings,
)
from lumisul_training.seeding import derive_seed, set_global_seed
from lumisul_training.splits import (
    FoldSplit,
    build_nested_cv_plan,
    make_cv_splits,
    make_train_val_split,
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def resolve_device(device_spec: str) -> torch.device:
    return configure_cuda_acceleration(device_spec, enable_tf32=True)


def _make_tpe_sampler(seed: int) -> optuna.samplers.BaseSampler:
    """Create a multivariate TPE sampler with safe fallback for older Optuna versions."""
    try:
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    except TypeError:
        return optuna.samplers.TPESampler(seed=seed)


def _maybe_prestage_graphs(
    pyg_list: list[Any],
    device: torch.device,
    prestage: bool,
    num_workers: int,
) -> list[Any]:
    if device.type == "cuda" and prestage and num_workers == 0:
        return [d.to(device) for d in pyg_list]
    return pyg_list


def _resolved_rbf_bounds(gnn_cfg: GNNConfig) -> tuple[float, float]:
    """Return chemistry-aware ``(cutoff_min, cutoff_max)`` in Angstroms for GaussianRBF."""
    if gnn_cfg.use_radius_edges:
        return 0.5, float(max(5.0, gnn_cfg.radius_cutoff + 0.5))
    # Covalent bonds span ~0.9 - 2.2 A; tight bounds maximize bond-order resolution
    return 0.5, 2.5


def _resolved_rbf_cutoff(gnn_cfg: GNNConfig) -> float:
    return _resolved_rbf_bounds(gnn_cfg)[1]


class FocalLoss(nn.Module):
    """Multi-class / binary Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_per_sample = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # True-class probability pt from unsmoothed log-softmax for focusing modulation
        log_probs = F.log_softmax(logits, dim=-1)
        pt = torch.exp(log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1))
        focal_weight = (1.0 - pt).clamp(min=0.0) ** self.gamma
        return (focal_weight * ce_per_sample).mean()


def _build_loss_fn(
    task: str,
    gnn_cfg: GNNConfig,
    train_y: np.ndarray,
    n_classes: int,
    device: torch.device,
    selection_metric: str | None = None,
) -> nn.Module:
    loss_type = gnn_cfg.resolved_loss_type(task, selection_metric=selection_metric)
    if task == "regression":
        if loss_type == "huber":
            return nn.HuberLoss(delta=gnn_cfg.huber_delta)
        if loss_type == "smooth_l1":
            return nn.SmoothL1Loss()
        if loss_type == "l1":
            return nn.L1Loss()
        return nn.MSELoss()

    weight_tensor: torch.Tensor | None = None
    if gnn_cfg.use_class_weights:
        counts = np.bincount(np.asarray(train_y, dtype=np.int64), minlength=n_classes).astype(
            np.float64
        )
        counts = np.maximum(counts, 1.0)
        inv = counts.sum() / (n_classes * counts)
        weight_tensor = torch.tensor(inv, dtype=torch.float32, device=device)

    if loss_type == "focal":
        return FocalLoss(
            weight=weight_tensor,
            gamma=float(gnn_cfg.focal_gamma),
            label_smoothing=float(gnn_cfg.label_smoothing),
        )

    return nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=float(gnn_cfg.label_smoothing),
    )


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Deterministic LinearWarmup + CosineAnnealing LR schedule."""
    total = max(1, int(total_epochs))
    warmup = min(5, max(1, total // 10)) if total > 2 else 0

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.1 + 0.9 * ((epoch_idx + 1) / warmup)
        progress = (epoch_idx - warmup) / max(1, total - warmup)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    task: str,
    grad_clip: float,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_graphs = 0

    for batch in loader:
        if batch.x.device != device:
            batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        if task == "regression":
            target = batch.y.view(-1)
            loss = criterion(out.view(-1), target)
        else:
            target = batch.y.view(-1).long()
            loss = criterion(out, target)

        if not torch.isfinite(loss):
            return float("nan")

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        bs = int(batch.num_graphs)
        total_loss += float(loss.item()) * bs
        n_graphs += bs

    return total_loss / max(1, n_graphs)


@torch.no_grad()
def _predict_single_model(
    model: nn.Module,
    loader: DataLoader,
    scaler: GraphScaler,
    task: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    outputs: list[np.ndarray] = []
    for batch in loader:
        if batch.x.device != device:
            batch = batch.to(device, non_blocking=True)
        out = model(batch)
        outputs.append(out.detach().cpu().numpy())

    if task == "regression":
        scaled_preds = np.concatenate([o.reshape(-1) for o in outputs], axis=0)
        preds = scaler.inverse_transform_targets(scaled_preds)
        return preds.astype(np.float64), None

    logits = np.concatenate(outputs, axis=0)
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy().astype(np.float64)
    preds = probs.argmax(axis=1).astype(np.int64)
    return preds, probs


@torch.no_grad()
def predict_gnn_models(
    models: list[nn.Module],
    scaler: GraphScaler | list[GraphScaler],
    graphs: list[RawMolecularGraph],
    task: str,
    batch_size: int,
    device: torch.device,
    prestage: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predict once on ``graphs`` using one or more models paired with their training scalers."""
    if isinstance(scaler, list):
        scalers = scaler
        if len(scalers) != len(models):
            raise ValueError(
                f"Number of scalers ({len(scalers)}) must match number of models ({len(models)})."
            )
    else:
        scalers = [scaler] * len(models)

    loader_cache: dict[int, DataLoader] = {}

    def _get_loader(sc: GraphScaler) -> DataLoader:
        key = id(sc)
        if key not in loader_cache:
            pyg_list = _maybe_prestage_graphs(
                sc.transform_many(graphs, targets=None),
                device=device,
                prestage=prestage,
                num_workers=0,
            )
            loader_cache[key] = DataLoader(pyg_list, batch_size=batch_size, shuffle=False)
        return loader_cache[key]

    if task == "regression":
        preds_all = [
            _predict_single_model(m, _get_loader(sc), sc, task, device)[0]
            for m, sc in zip(models, scalers)
        ]
        mean_pred = np.mean(np.stack(preds_all, axis=0), axis=0).astype(np.float64)
        return mean_pred, None

    probs_all = [
        _predict_single_model(m, _get_loader(sc), sc, task, device)[1]
        for m, sc in zip(models, scalers)
    ]
    mean_prob = np.mean(np.stack(probs_all, axis=0), axis=0).astype(np.float64)
    return mean_prob.argmax(axis=1).astype(np.int64), mean_prob


def _train_gnn_with_validation(
    train_graphs: list[RawMolecularGraph],
    train_y: np.ndarray,
    val_graphs: list[RawMolecularGraph],
    val_y: np.ndarray,
    params: dict[str, Any],
    cfg: ExperimentConfig,
    n_classes: int,
    device: torch.device,
    seed: int,
    return_model: bool = False,
    val_baseline: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train on ``train_graphs`` while selecting the best-epoch checkpoint strictly on ``val_graphs``."""
    set_global_seed(seed)
    is_delta = cfg.task == "regression" and val_baseline is not None
    scaler_transform = "none" if is_delta else cfg.cv.target_transform
    tr_g, tr_y = train_graphs, train_y
    if cfg.task == "regression" and cfg.cv.remove_outliers_train_only:
        keep = filter_training_outliers(
            tr_y,
            method=cfg.cv.outlier_method,
            threshold=cfg.cv.outlier_threshold,
        )
        tr_g = [g for g, k in zip(tr_g, keep) if k]
        tr_y = tr_y[keep]

    scaler = GraphScaler(
        scaler_type=cfg.gnn.scaler_type,
        target_scaler_type=cfg.gnn.target_scaler_type,
        task=cfg.task,
        geometry_mode=cfg.gnn.geometry_mode,
        target_transform=scaler_transform,
    ).fit(tr_g, tr_y)

    train_pyg = _maybe_prestage_graphs(
        scaler.transform_many(tr_g, tr_y),
        device=device,
        prestage=cfg.gnn.prestage_to_gpu,
        num_workers=cfg.gnn.num_workers,
    )
    val_pyg = _maybe_prestage_graphs(
        scaler.transform_many(val_graphs, None),
        device=device,
        prestage=cfg.gnn.prestage_to_gpu,
        num_workers=cfg.gnn.num_workers,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_pyg,
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=gen,
        num_workers=cfg.gnn.num_workers,
    )
    val_loader = DataLoader(
        val_pyg,
        batch_size=int(params["batch_size"]),
        shuffle=False,
        num_workers=cfg.gnn.num_workers,
    )

    out_dim = 1 if cfg.task == "regression" else n_classes
    rbf_min, rbf_max = _resolved_rbf_bounds(cfg.gnn)
    model = build_gnn_from_params(
        node_in_dim=scaler.node_dim,
        edge_in_dim=scaler.edge_dim,
        out_dim=out_dim,
        params=params,
        num_rbf=cfg.gnn.num_rbf,
        rbf_cutoff=rbf_max,
        rbf_cutoff_min=rbf_min,
        global_in_dim=scaler.global_dim,
        use_spatial_bias=cfg.gnn.use_spatial_attn_bias,
    ).to(device)

    base_lr = float(params["learning_rate"])
    sel_metric = cfg.resolved_selection_metric()
    criterion = _build_loss_fn(
        cfg.task, cfg.gnn, tr_y, n_classes, device, selection_metric=sel_metric
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(params["weight_decay"]),
    )

    use_plateau = cfg.gnn.lr_scheduler == "plateau"
    warmup_epochs = min(5, max(1, cfg.gnn.max_epochs // 20)) if cfg.gnn.max_epochs > 5 else 0
    if use_plateau:
        plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(cfg.gnn.lr_factor),
            patience=int(cfg.gnn.lr_patience),
            min_lr=max(1e-6, base_lr * 1e-3),
        )
        cosine_scheduler = None
    else:
        plateau_scheduler = None
        cosine_scheduler = _make_warmup_cosine_scheduler(
            optimizer, total_epochs=cfg.gnn.max_epochs
        )

    sel_metric = cfg.resolved_selection_metric()
    curve: list[float] = []
    best_score = -float("inf")
    best_epoch = 0
    best_val_pred: np.ndarray | None = None
    best_val_proba: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, cfg.gnn.max_epochs + 1):
        if use_plateau and warmup_epochs > 0 and epoch <= warmup_epochs:
            warm_lr = base_lr * (0.2 + 0.8 * (epoch / warmup_epochs))
            for pg in optimizer.param_groups:
                pg["lr"] = warm_lr

        loss_val = _train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            task=cfg.task,
            grad_clip=cfg.gnn.grad_clip,
            device=device,
        )

        if not math.isfinite(loss_val):
            break

        raw_val_pred, val_proba = _predict_single_model(
            model, val_loader, scaler, cfg.task, device
        )
        if not np.all(np.isfinite(raw_val_pred)):
            break

        if is_delta and val_baseline is not None:
            val_pred = reconstruct_from_delta(
                raw_val_pred, val_baseline, transform=cfg.cv.target_transform
            )
        else:
            val_pred = raw_val_pred

        if cfg.task == "regression":
            m = compute_regression_metrics(val_y, val_pred)
        else:
            m = compute_classification_metrics(
                val_y, val_pred, y_proba=val_proba, n_classes=n_classes
            )
        score = metric_to_maximize_score(sel_metric, extract_metric(m, sel_metric))
        if not math.isfinite(score):
            # Fallback when primary metric is undefined on a tiny validation fold (e.g. single-class roc_auc or n=1 r2)
            fallback_metric = "mae" if cfg.task == "regression" else "accuracy"
            score = metric_to_maximize_score(
                fallback_metric, extract_metric(m, fallback_metric)
            )
        curve.append(score)

        if best_val_pred is None or score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            best_val_pred = val_pred.copy()
            best_val_proba = val_proba.copy() if val_proba is not None else None
            if return_model:
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            no_improve = 0
        else:
            no_improve += 1

        if use_plateau:
            if epoch > warmup_epochs and math.isfinite(score):
                assert plateau_scheduler is not None
                plateau_scheduler.step(score)
        else:
            assert cosine_scheduler is not None
            cosine_scheduler.step()

        if epoch >= cfg.gnn.min_epochs and no_improve >= cfg.gnn.inner_patience:
            break

    if best_val_pred is None or best_epoch < 1:
        return {"diverged": True, "curve": curve}

    if return_model:
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()

    return {
        "diverged": False,
        "curve": curve,
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "best_val_pred": best_val_pred,
        "best_val_proba": best_val_proba,
        "model": model if return_model else None,
        "scaler": scaler if return_model else None,
    }


def _aggregate_nanmean_curves(curves: list[list[float]]) -> list[float]:
    """Compute per-epoch mean across variable-length curves without penalizing early-stopped folds."""
    if not curves:
        return []
    max_len = max(len(c) for c in curves)
    mat = np.full((len(curves), max_len), np.nan, dtype=np.float64)
    for i, c in enumerate(curves):
        if c:
            mat[i, : len(c)] = c
    with np.errstate(all="ignore"):
        mean_curve = np.nanmean(mat, axis=0)
    return [float(v) if math.isfinite(float(v)) else float("nan") for v in mean_curve.tolist()]


def _tune_gnn_on_split(
    split_graphs: list[RawMolecularGraph],
    split_y_phys: np.ndarray,
    split_y_fit: np.ndarray,
    inner_splits: list[FoldSplit],
    cfg: ExperimentConfig,
    n_classes: int,
    device: torch.device,
    seed: int,
    stage_label: str = "Inner",
    split_baseline: np.ndarray | None = None,
    trial_log: Path | None = None,
) -> dict[str, Any]:
    """Run inner CV Optuna search strictly on ``outer_train`` using per-fold validation checkpointing."""
    min_inner_train = min(len(s.train_idx) for s in inner_splits)
    sel_metric = cfg.resolved_selection_metric()
    n_split = len(split_y_phys)
    best_record: dict[str, Any] = {
        "score": -float("inf"),
        "params": None,
        "selected_epoch": cfg.gnn.min_epochs,
        "fold_best_epochs": [],
        "mean_curve": [],
        "inner_oof_proba": None,
    }

    def objective(trial: optuna.Trial) -> float:
        t_trial = time.time()
        params = suggest_gnn_params(
            trial=trial,
            allowed_backbones=cfg.gnn.backbones,
            n_train=min_inner_train,
            use_virtual_node=cfg.gnn.use_virtual_node,
            use_orbital_pooling=cfg.gnn.use_orbital_pooling,
            dmpnn_search=cfg.gnn.dmpnn_search,
        )
        fold_curves: list[list[float]] = []
        fold_best_epochs: list[int] = []
        fold_best_scores: list[float] = []

        inner_oof_pred = (
            np.zeros(n_split, dtype=np.float64)
            if cfg.task == "regression"
            else np.zeros(n_split, dtype=np.int64)
        )
        inner_oof_proba = (
            np.zeros((n_split, n_classes), dtype=np.float64)
            if cfg.task == "classification"
            else None
        )

        for step_idx, inner in enumerate(inner_splits, start=1):
            in_tr_g = [split_graphs[i] for i in inner.train_idx.tolist()]
            in_tr_y = split_y_fit[inner.train_idx]
            in_val_g = [split_graphs[i] for i in inner.test_idx.tolist()]
            in_val_y_phys = split_y_phys[inner.test_idx]
            in_val_b = (
                split_baseline[inner.test_idx] if split_baseline is not None else None
            )

            # Compare every D-MPNN candidate with the same seed panel on this split.
            member_preds, member_probs, member_scores = [], [], []
            for seed_idx in range(cfg.gnn.tuning_seeds):
                member_seed = derive_seed(seed, seed_idx if cfg.gnn.is_dmpnn else trial.number, inner.fold_id)
                res = _train_gnn_with_validation(
                    train_graphs=in_tr_g,
                    train_y=in_tr_y,
                    val_graphs=in_val_g,
                    val_y=in_val_y_phys,
                    params=params,
                    cfg=cfg,
                    n_classes=n_classes,
                    device=device,
                    seed=member_seed,
                    return_model=False,
                    val_baseline=in_val_b,
                )
                if res["diverged"]:
                    if cfg.output.log_each_trial:
                        emit_step_result(
                            f"[GNN | {stage_label} | Trial {trial.number + 1}/{cfg.gnn.n_trials} | "
                            f"backbone={params['backbone']}] DIVERGED (non-finite loss/pred)"
                        )
                    return -float("inf")

                member_preds.append(res["best_val_pred"])
                if res["best_val_proba"] is not None:
                    member_probs.append(res["best_val_proba"])
                fold_curves.append(res["curve"])
                fold_best_epochs.append(int(res["best_epoch"]))
                member_scores.append(float(res["best_score"]))

            # Match deployment averaging in physical units or probability space.
            if inner_oof_proba is None:
                inner_oof_pred[inner.test_idx] = np.mean(member_preds, axis=0)
            else:
                mean_prob = np.mean(member_probs, axis=0)
                inner_oof_proba[inner.test_idx] = mean_prob
                inner_oof_pred[inner.test_idx] = mean_prob.argmax(axis=1)
            fold_best_scores.append(float(np.mean(member_scores)))

            if cfg.gnn.enable_pruning and len(inner_splits) >= 3 and step_idx < len(inner_splits):
                running_score = float(np.mean(fold_best_scores))
                trial.report(running_score, step=step_idx)
                if trial.should_prune():
                    if cfg.output.log_each_trial:
                        cur_v = maximize_score_to_metric(sel_metric, running_score)
                        emit_step_result(
                            f"[GNN | {stage_label} | Trial {trial.number + 1}/{cfg.gnn.n_trials} | "
                            f"backbone={params['backbone']}] PRUNED @ fold {step_idx}/{len(inner_splits)} "
                            f"(running {sel_metric}={cur_v:.4f}) | {time.time() - t_trial:.2f}s"
                        )
                    raise optuna.TrialPruned()

        # Score the trial on pooled inner-OOF predictions (in original physical units)
        if cfg.task == "regression":
            oof_m = compute_regression_metrics(split_y_phys, inner_oof_pred)
        else:
            oof_m = compute_classification_metrics(
                split_y_phys, inner_oof_pred, y_proba=inner_oof_proba, n_classes=n_classes
            )
        score = metric_to_maximize_score(sel_metric, extract_metric(oof_m, sel_metric))
        median_epoch = max(1, int(round(float(np.median(fold_best_epochs)))))
        mean_curve = _aggregate_nanmean_curves(fold_curves)

        trial.set_user_attr("selected_epoch", median_epoch)
        trial.set_user_attr("fold_best_epochs", fold_best_epochs)
        if score > best_record["score"]:
            best_record["score"] = score
            best_record["params"] = params
            best_record["selected_epoch"] = median_epoch
            best_record["fold_best_epochs"] = list(fold_best_epochs)
            best_record["mean_curve"] = mean_curve
            best_record["inner_oof_proba"] = (
                inner_oof_proba.copy() if inner_oof_proba is not None else None
            )

        if cfg.output.log_each_trial:
            cur_val = maximize_score_to_metric(sel_metric, score)
            best_val = maximize_score_to_metric(sel_metric, best_record["score"])
            emit_step_result(
                f"[GNN | {stage_label} | Trial {trial.number + 1}/{cfg.gnn.n_trials} | "
                f"backbone={params['backbone']} h={params['hidden_dim']}x{params['num_layers']}] "
                f"epochs={fold_best_epochs} (med={median_epoch}) | "
                f"inner_oof {sel_metric}={cur_val:.4f} (best={best_val:.4f}) | "
                f"{time.time() - t_trial:.2f}s"
            )
        return score

    sampler = _make_tpe_sampler(seed)
    pruner: optuna.pruners.BasePruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=max(5, cfg.gnn.n_trials // 4),
            n_warmup_steps=1,
        )
        if cfg.gnn.enable_pruning
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    if cfg.gnn.is_dmpnn:
        # Include a reproducible small reference model in every inner search.
        study.enqueue_trial(dict(hidden_dim=48, num_layers=3, dropout=0.15,
                                 learning_rate=1e-3, weight_decay=1e-3,
                                 batch_size=32 if min_inner_train >= 96 else 16))
        if cfg.gnn.dmpnn_search == "expanded":
            # Reference and wider candidates count towards the trial budget.
            anchors = [(96, 4, 16, 0.20, 7e-4), (64, 3, 8, 0.15, 5e-4)]
            for width, depth, batch, drop, lr in anchors[:cfg.gnn.n_trials - 1]:
                study.enqueue_trial(dict(hidden_dim=width, num_layers=depth, batch_size=batch,
                                         dropout=drop, learning_rate=lr, weight_decay=1e-3))

    def record_trial(study, trial):
        if trial_log is None:
            return
        row = {
            "stage": stage_label, "trial": trial.number + 1, "status": trial.state.name,
            "params": trial.params, "metric": sel_metric,
            "inner_metric": maximize_score_to_metric(sel_metric, trial.value)
            if trial.state == optuna.trial.TrialState.COMPLETE and math.isfinite(trial.value) else None,
            "tuning_seeds": cfg.gnn.tuning_seeds,
            "best_epochs_by_fold_then_seed": trial.user_attrs.get("fold_best_epochs", []),
            "selected_epoch": trial.user_attrs.get("selected_epoch"),
        }
        with trial_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")

    study.optimize(
        objective,
        callbacks=[record_trial] if trial_log is not None else None,
        n_trials=cfg.gnn.n_trials,
        timeout=cfg.gnn.timeout,
        show_progress_bar=False,
    )

    if best_record["params"] is None:
        raise RuntimeError("All GNN Optuna trials failed to produce finite scores.")

    return {
        "best_params": best_record["params"],
        "selected_epoch": int(best_record["selected_epoch"]),
        "fold_best_epochs": list(best_record["fold_best_epochs"]),
        "inner_score_max": float(best_record["score"]),
        "inner_metric_value": maximize_score_to_metric(sel_metric, best_record["score"]),
        "inner_epoch_curve_natural": [
            maximize_score_to_metric(sel_metric, s)
            for s in best_record["mean_curve"]
            if math.isfinite(s)
        ],
        "inner_oof_proba": best_record["inner_oof_proba"],
        "n_trials": sum(t.state.is_finished() for t in study.get_trials(deepcopy=False)),
    }


def _refit_gnn_fixed_epochs(
    train_graphs: list[RawMolecularGraph],
    train_y: np.ndarray,
    params: dict[str, Any],
    num_epochs: int,
    cfg: ExperimentConfig,
    n_classes: int,
    device: torch.device,
    seed: int,
    is_delta: bool = False,
) -> tuple[list[nn.Module], GraphScaler]:
    """Legacy fixed-epoch refit without a validation split (kept for ``refit_strategy='fixed_epochs'``)."""
    tr_g, tr_y = train_graphs, train_y
    if cfg.task == "regression" and cfg.cv.remove_outliers_train_only:
        keep = filter_training_outliers(
            tr_y,
            method=cfg.cv.outlier_method,
            threshold=cfg.cv.outlier_threshold,
        )
        tr_g = [g for g, k in zip(tr_g, keep) if k]
        tr_y = tr_y[keep]

    scaler = GraphScaler(
        scaler_type=cfg.gnn.scaler_type,
        target_scaler_type=cfg.gnn.target_scaler_type,
        task=cfg.task,
        geometry_mode=cfg.gnn.geometry_mode,
        target_transform=("none" if is_delta else cfg.cv.target_transform),
    ).fit(tr_g, tr_y)
    train_pyg = _maybe_prestage_graphs(
        scaler.transform_many(tr_g, tr_y),
        device=device,
        prestage=cfg.gnn.prestage_to_gpu,
        num_workers=cfg.gnn.num_workers,
    )
    out_dim = 1 if cfg.task == "regression" else n_classes
    rbf_min, rbf_max = _resolved_rbf_bounds(cfg.gnn)

    models: list[nn.Module] = []
    for seed_idx in range(cfg.gnn.refit_seeds):
        run_seed = derive_seed(seed, seed_idx + 1, 313)
        set_global_seed(run_seed)

        gen = torch.Generator()
        gen.manual_seed(run_seed)
        train_loader = DataLoader(
            train_pyg,
            batch_size=int(params["batch_size"]),
            shuffle=True,
            generator=gen,
            num_workers=cfg.gnn.num_workers,
        )
        model = build_gnn_from_params(
            node_in_dim=scaler.node_dim,
            edge_in_dim=scaler.edge_dim,
            out_dim=out_dim,
            params=params,
            num_rbf=cfg.gnn.num_rbf,
            rbf_cutoff=rbf_max,
            rbf_cutoff_min=rbf_min,
            global_in_dim=scaler.global_dim,
            use_spatial_bias=cfg.gnn.use_spatial_attn_bias,
        ).to(device)

        criterion = _build_loss_fn(
            cfg.task,
            cfg.gnn,
            tr_y,
            n_classes,
            device,
            selection_metric=cfg.resolved_selection_metric(),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
        )
        # Match inner CV LR trajectory instead of compressing T_max to num_epochs
        scheduler = _make_warmup_cosine_scheduler(
            optimizer, total_epochs=max(num_epochs, cfg.gnn.max_epochs)
        )
        last_finite_state: dict[str, torch.Tensor] | None = None

        for _ in range(num_epochs):
            loss_val = _train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                task=cfg.task,
                grad_clip=cfg.gnn.grad_clip,
                device=device,
            )
            if not math.isfinite(loss_val):
                if last_finite_state is not None:
                    model.load_state_dict(last_finite_state)
                break
            last_finite_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            scheduler.step()

        model.eval()
        models.append(model)

    return models, scaler


def _fit_single_validated_member_with_retry(
    train_graphs: list[RawMolecularGraph],
    train_y: np.ndarray,
    val_graphs: list[RawMolecularGraph],
    val_y: np.ndarray,
    params: dict[str, Any],
    cfg: ExperimentConfig,
    n_classes: int,
    device: torch.device,
    seed: int,
    val_baseline: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train one validation-monitored member, retrying once at half LR if an initialization diverges."""
    res = _train_gnn_with_validation(
        train_graphs=train_graphs,
        train_y=train_y,
        val_graphs=val_graphs,
        val_y=val_y,
        params=params,
        cfg=cfg,
        n_classes=n_classes,
        device=device,
        seed=seed,
        return_model=True,
        val_baseline=val_baseline,
    )
    if not res["diverged"]:
        return res

    fallback_params = dict(params)
    fallback_params["learning_rate"] = float(params["learning_rate"]) * 0.5
    retry = _train_gnn_with_validation(
        train_graphs=train_graphs,
        train_y=train_y,
        val_graphs=val_graphs,
        val_y=val_y,
        params=fallback_params,
        cfg=cfg,
        n_classes=n_classes,
        device=device,
        seed=derive_seed(seed, 991),
        return_model=True,
        val_baseline=val_baseline,
    )
    if retry["diverged"]:
        raise RuntimeError("GNN validation-monitored training diverged even after LR fallback.")
    return retry


def _fit_gnn_outer_models(
    train_graphs: list[RawMolecularGraph],
    train_y_phys: np.ndarray,
    train_y_fit: np.ndarray,
    train_groups: np.ndarray | None,
    inner_splits: list[FoldSplit],
    params: dict[str, Any],
    fallback_num_epochs: int,
    cfg: ExperimentConfig,
    n_classes: int,
    device: torch.device,
    seed: int,
    train_baseline: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit outer-fold or final-deployment GNN model(s) according to ``cfg.gnn.refit_strategy``."""
    strategy = cfg.gnn.refit_strategy
    sel_metric = cfg.resolved_selection_metric()
    grouped = cfg.data.grouping != "none"
    is_delta = cfg.task == "regression" and train_baseline is not None

    if strategy == "fixed_epochs":
        models, scaler = _refit_gnn_fixed_epochs(
            train_graphs=train_graphs,
            train_y=train_y_fit,
            params=params,
            num_epochs=fallback_num_epochs,
            cfg=cfg,
            n_classes=n_classes,
            device=device,
            seed=seed,
            is_delta=is_delta,
        )
        return {
            "models": models,
            "scalers": [scaler] * len(models),
            "selected_epoch": int(fallback_num_epochs),
            "selected_epochs": [int(fallback_num_epochs)] * len(models),
            "val_metrics": [],
            "refit_val_local_splits": [],
        }

    models: list[nn.Module] = []
    scalers: list[GraphScaler] = []
    selected_epochs: list[int] = []
    val_metrics: list[float] = []
    refit_val_local_splits: list[np.ndarray] = []

    if strategy == "cv_ensemble":
        for seed_idx in range(cfg.gnn.refit_seeds):
            for inner in inner_splits:
                tr_g = [train_graphs[i] for i in inner.train_idx.tolist()]
                tr_y = train_y_fit[inner.train_idx]
                val_g = [train_graphs[i] for i in inner.test_idx.tolist()]
                val_y = train_y_phys[inner.test_idx]
                val_b = (
                    train_baseline[inner.test_idx] if train_baseline is not None else None
                )
                run_seed = derive_seed(seed, seed_idx + 1, inner.fold_id, 313)

                res = _fit_single_validated_member_with_retry(
                    train_graphs=tr_g,
                    train_y=tr_y,
                    val_graphs=val_g,
                    val_y=val_y,
                    params=params,
                    cfg=cfg,
                    n_classes=n_classes,
                    device=device,
                    seed=run_seed,
                    val_baseline=val_b,
                )
                models.append(res["model"])
                scalers.append(res["scaler"])
                selected_epochs.append(int(res["best_epoch"]))
                val_metrics.append(maximize_score_to_metric(sel_metric, res["best_score"]))
                if seed_idx == 0:
                    refit_val_local_splits.append(inner.test_idx)
    else:
        for seed_idx in range(cfg.gnn.refit_seeds):
            split_seed = derive_seed(seed, seed_idx + 1, 505)
            tv_split = make_train_val_split(
                y=train_y_phys,
                groups=train_groups,
                val_ratio=cfg.gnn.val_ratio,
                task=cfg.task,
                grouped=grouped,
                seed=split_seed,
                stratify_regression=cfg.cv.stratify_regression,
            )
            tr_g = [train_graphs[i] for i in tv_split.train_idx.tolist()]
            tr_y = train_y_fit[tv_split.train_idx]
            val_g = [train_graphs[i] for i in tv_split.test_idx.tolist()]
            val_y = train_y_phys[tv_split.test_idx]
            val_b = (
                train_baseline[tv_split.test_idx] if train_baseline is not None else None
            )
            run_seed = derive_seed(seed, seed_idx + 1, 313)

            res = _fit_single_validated_member_with_retry(
                train_graphs=tr_g,
                train_y=tr_y,
                val_graphs=val_g,
                val_y=val_y,
                params=params,
                cfg=cfg,
                n_classes=n_classes,
                device=device,
                seed=run_seed,
                val_baseline=val_b,
            )
            models.append(res["model"])
            scalers.append(res["scaler"])
            selected_epochs.append(int(res["best_epoch"]))
            val_metrics.append(maximize_score_to_metric(sel_metric, res["best_score"]))
            refit_val_local_splits.append(tv_split.test_idx)

    median_epoch = max(1, int(round(float(np.median(selected_epochs)))))
    return {
        "models": models,
        "scalers": scalers,
        "selected_epoch": median_epoch,
        "selected_epochs": selected_epochs,
        "val_metrics": val_metrics,
        "refit_val_local_splits": refit_val_local_splits,
    }


def run_gnn_nested_cv(
    cfg: ExperimentConfig,
    dataset: LoadedDataset,
    run_dir: str | Path,
) -> dict[str, Any]:
    """Execute strict nested CV + full-data refit for 3D MolecularGraphNet models."""
    if cfg.output.ignore_warnings:
        suppress_all_warnings()
    t0 = time.time()
    set_global_seed(cfg.cv.seed)
    out_root = Path(run_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.gnn.device)

    assert dataset.graph_ids is not None
    raw_graphs = load_molecular_graphs(cfg.data.graph_dir, dataset.graph_ids, cfg.gnn, dataset.smiles)
    directed = cfg.gnn.is_dmpnn
    status = input_status(raw_graphs) if directed else {}
    input_report = {}
    if directed:
        input_report = {
            "node_features": raw_graphs[0].node_feature_names,
            "edge_features": raw_graphs[0].edge_feature_names,
            "mismatched_rows": [r for r, s in zip(dataset.data_rows, status["local_status"])
                                if s == "identity_mismatch"],
            "missing_graph_rows": [r for r, s in zip(dataset.data_rows, status["local_status"])
                                   if s == "missing_graph"],
            "orbital_coverage": {k: sum(v) for k, v in status.items() if k.endswith("_available")},
        }
        emit_step_result(f"[D-MPNN] rows with mismatched graphs={input_report['mismatched_rows']} | "
                         f"missing graphs={len(input_report['missing_graph_rows'])} | "
                         f"orbital coverage={input_report['orbital_coverage']}")
        if cfg.data.strict_graph_match and cfg.gnn.needs_graph_files:
            bad = [
                f"data_row={r} graph_id={g.graph_id!r} status={g.local_status}"
                for r, g in zip(dataset.data_rows, raw_graphs)
                if g.local_status != "matched"
            ]
            if bad:
                preview = "; ".join(bad[:5])
                raise ValueError(
                    f"Strict graph matching failed for {len(bad)}/{len(raw_graphs)} training rows: {preview}"
                )
        if cfg.gnn.use_orbital_pooling and not any(input_report["orbital_coverage"].values()):
            raise ValueError("No valid orbital contributions. Check graph alignment and Multiwfn "
                             "data or use --no-orbital-pooling for a topology/local-only run.")

    # Optional Hybrid 2D/3D fusion (RDKit 2D descriptors + MACCS keys) and external quantum columns
    has_smiles_2d_fusion = False
    rdkit_desc_names_used = list(RDKIT_2D_DESCRIPTOR_NAMES)
    if (
        cfg.gnn.use_2d_fusion
        and dataset.smiles is not None
        and all(bool(s and str(s).strip()) for s in dataset.smiles)
    ):
        fusion_mat, fusion_names = compute_2d_fusion_features(
            dataset.smiles,
            include_maccs=cfg.gnn.use_2d_maccs,
            descriptor_names=rdkit_desc_names_used,
        )
        raw_graphs = attach_global_features(raw_graphs, fusion_mat, fusion_names)
        has_smiles_2d_fusion = True

    if dataset.extra_features is not None and dataset.extra_features.shape[1] > 0:
        raw_graphs = attach_global_features(
            raw_graphs, dataset.extra_features, dataset.extra_feature_names
        )

    t_transform = cfg.cv.target_transform if cfg.task == "regression" else "none"
    is_delta = cfg.task == "regression" and dataset.baseline is not None
    baseline = dataset.baseline if is_delta else None
    baseline_feature_added = False
    if is_delta and baseline is not None and cfg.cv.include_baseline_as_feature:
        b_block, b_names = build_baseline_feature_block(
            baseline, dataset.baseline_col or "baseline", transform=t_transform
        )
        raw_graphs = attach_global_features(raw_graphs, b_block, b_names)
        baseline_feature_added = True

    y = dataset.y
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
    grouped = cfg.data.grouping != "none"
    rbf_min, rbf_max = _resolved_rbf_bounds(cfg.gnn)
    resolved_loss = cfg.gnn.resolved_loss_type(cfg.task, selection_metric=sel_metric)
    global_dim_total = (
        int(raw_graphs[0].global_features.size)
        if raw_graphs and raw_graphs[0].global_features is not None
        else 0
    )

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

    oof_preds = (
        np.zeros(n_samples, dtype=np.float64)
        if cfg.task == "regression"
        else np.zeros(n_samples, dtype=np.int64)
    )
    oof_probas = (
        np.zeros((n_samples, n_classes), dtype=np.float64)
        if cfg.task == "classification"
        else None
    )
    outer_fold_assignments = np.zeros(n_samples, dtype=np.int64)
    fold_metrics_list: list[dict[str, Any]] = []
    fold_audit_records: list[dict[str, Any]] = []

    delta_tag = f"DELTA({dataset.baseline_col}, {t_transform})" if is_delta else f"transform={t_transform}"
    emit_step_result(
        f"=== GNN Nested CV | task={cfg.task} | device={get_device_label(str(device))} | "
        f"samples={n_samples} | backbones={cfg.gnn.backbones} | n_trials={cfg.gnn.n_trials} | "
        f"geometry={cfg.gnn.geometry_mode} | geom3d={cfg.gnn.use_3d_geometry_features} | "
        f"spatial_bias={cfg.gnn.use_spatial_attn_bias} | 2d_fusion={has_smiles_2d_fusion} (global_dim={global_dim_total}) | "
        f"{delta_tag} | loss={resolved_loss} | refit={cfg.gnn.refit_strategy} | "
        f"outer={cfg.cv.outer_folds} x inner={cfg.cv.inner_folds} | grouping={cfg.data.grouping} ==="
    )
    if baseline_only_metrics is not None:
        emit_step_result(
            f"  [Physics Baseline Only ({dataset.baseline_col})] {format_metrics_inline(cfg.task, baseline_only_metrics)}"
        )

    # ── Strict Outer Nested CV Loop ────────────────────────────────────────────
    trial_log = out_root / "inner_trials.jsonl" if directed else None
    if trial_log is not None:
        trial_log.write_text("", encoding="utf-8")
        emit_step_result(
            f"[D-MPNN] search={cfg.gnn.dmpnn_search} | seeds per inner fold={cfg.gnn.tuning_seeds} | "
            f"refit seeds={cfg.gnn.refit_seeds} | max epochs={cfg.gnn.max_epochs} | trial log={trial_log}"
        )
    for fold_plan in plan:
        f_id = fold_plan.outer_fold
        t_fold = time.time()
        stage_lbl = f"Outer {f_id}/{cfg.cv.outer_folds}"
        tr_idx = fold_plan.outer_train_idx
        te_idx = fold_plan.outer_test_idx
        outer_fold_assignments[te_idx] = f_id

        tr_graphs = [raw_graphs[i] for i in tr_idx.tolist()]
        tr_y_phys = y[tr_idx]
        tr_y_fit = y_fit_all[tr_idx]
        tr_b = baseline[tr_idx] if baseline is not None else None
        tr_groups = dataset.groups[tr_idx]
        te_graphs = [raw_graphs[i] for i in te_idx.tolist()]
        te_y_phys = y[te_idx]
        te_b = baseline[te_idx] if baseline is not None else None

        # 1. Inner CV selects hyperparams using per-fold validation checkpointing on outer_train
        tuned = _tune_gnn_on_split(
            split_graphs=tr_graphs,
            split_y_phys=tr_y_phys,
            split_y_fit=tr_y_fit,
            inner_splits=fold_plan.inner_splits,
            cfg=cfg,
            n_classes=n_classes,
            device=device,
            seed=derive_seed(cfg.cv.seed, f_id, 202),
            stage_label=stage_lbl,
            trial_log=trial_log,
            split_baseline=tr_b,
        )

        # 2. Outer model fitting with validation-monitored best-epoch selection (strictly inside outer_train)
        fitted = _fit_gnn_outer_models(
            train_graphs=tr_graphs,
            train_y_phys=tr_y_phys,
            train_y_fit=tr_y_fit,
            train_groups=tr_groups,
            inner_splits=fold_plan.inner_splits,
            params=tuned["best_params"],
            fallback_num_epochs=tuned["selected_epoch"],
            cfg=cfg,
            n_classes=n_classes,
            device=device,
            seed=derive_seed(cfg.cv.seed, f_id, 404),
            train_baseline=tr_b,
        )

        # 3. Single prediction on outer_test (reconstruct delta residual + binary threshold calibration)
        raw_pred_te, proba_te = predict_gnn_models(
            models=fitted["models"],
            scaler=fitted["scalers"],
            graphs=te_graphs,
            task=cfg.task,
            batch_size=int(tuned["best_params"]["batch_size"]),
            device=device,
            prestage=cfg.gnn.prestage_to_gpu,
        )
        pred_te = (
            reconstruct_from_delta(raw_pred_te, te_b, transform=t_transform)
            if (is_delta and te_b is not None)
            else raw_pred_te
        )
        fold_threshold = 0.5
        if (
            cfg.task == "classification"
            and n_classes == 2
            and cfg.cv.tune_classification_threshold
            and tuned.get("inner_oof_proba") is not None
        ):
            fold_threshold = tune_binary_threshold(
                tr_y_phys, tuned["inner_oof_proba"], selection_metric=sel_metric
            )
            pred_te = apply_binary_threshold(proba_te, pred_te, threshold=fold_threshold)

        oof_preds[te_idx] = pred_te
        if oof_probas is not None and proba_te is not None:
            oof_probas[te_idx] = proba_te

        outer_m = (
            compute_regression_metrics(te_y_phys, pred_te)
            if cfg.task == "regression"
            else compute_classification_metrics(
                te_y_phys, pred_te, y_proba=proba_te, n_classes=n_classes
            )
        )
        fold_metrics_list.append(outer_m)

        refit_val_rows = [
            [dataset.data_rows[int(tr_idx[local_i])] for local_i in split_arr.tolist()]
            for split_arr in fitted["refit_val_local_splits"]
        ]

        fold_audit_records.append(
            {
                "outer_fold": f_id,
                "outer_train_rows": [dataset.data_rows[i] for i in tr_idx.tolist()],
                "outer_test_rows": [dataset.data_rows[i] for i in te_idx.tolist()],
                "inner_validation_rows": [
                    [dataset.data_rows[i] for i in inner_val.tolist()]
                    for inner_val in fold_plan.inner_global_val_indices()
                ],
                "refit_strategy": cfg.gnn.refit_strategy,
                "refit_validation_rows": refit_val_rows,
                "best_params": tuned["best_params"],
                "n_trials": tuned["n_trials"],
                "tuning_seeds": cfg.gnn.tuning_seeds,
                "selected_epoch": int(fitted["selected_epoch"]),
                "selected_epochs": [int(e) for e in fitted["selected_epochs"]],
                "n_ensemble_members": len(fitted["models"]),
                "decision_threshold": float(fold_threshold),
                "inner_metric": tuned["inner_metric_value"],
                "refit_val_metrics": fitted["val_metrics"],
                "inner_epoch_curve": tuned["inner_epoch_curve_natural"],
                "outer_test_eval_count": 1,
                "outer_metrics": outer_m,
            }
        )
        emit_step_result(
            f"[GNN | {stage_lbl} | DONE] backbone={tuned['best_params']['backbone']} | "
            f"strategy={cfg.gnn.refit_strategy} (n={len(fitted['models'])}) | "
            f"best_epochs={fitted['selected_epochs']} | inner_oof {sel_metric}={tuned['inner_metric_value']:.4f} "
            f"-> outer {format_metrics_inline(cfg.task, outer_m)} ({time.time() - t_fold:.2f}s)"
        )

    # ── Aggregate Overall OOF Performance ──────────────────────────────────────
    overall_oof = (
        compute_regression_metrics(y, oof_preds)
        if cfg.task == "regression"
        else compute_classification_metrics(
            y, oof_preds, y_proba=oof_probas, n_classes=n_classes
        )
    )
    fold_summary = summarize_fold_metrics(fold_metrics_list)

    # ── Full-Data Final Selection & Validated Ensemble Fit (For Deployment) ───
    emit_step_result("=== GNN Final Refit (full-data inner CV selection) ===")
    t_final = time.time()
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
    final_tuned = _tune_gnn_on_split(
        split_graphs=raw_graphs,
        split_y_phys=y,
        split_y_fit=y_fit_all,
        inner_splits=full_inner_splits,
        cfg=cfg,
        n_classes=n_classes,
        device=device,
        seed=derive_seed(cfg.cv.seed, 9999),
        stage_label="FinalRefit",
        trial_log=trial_log,
        split_baseline=baseline,
    )
    final_fitted = _fit_gnn_outer_models(
        train_graphs=raw_graphs,
        train_y_phys=y,
        train_y_fit=y_fit_all,
        train_groups=dataset.groups,
        inner_splits=full_inner_splits,
        params=final_tuned["best_params"],
        fallback_num_epochs=final_tuned["selected_epoch"],
        cfg=cfg,
        n_classes=n_classes,
        device=device,
        seed=derive_seed(cfg.cv.seed, 10001),
        train_baseline=baseline,
    )
    final_models = final_fitted["models"]
    final_scalers = final_fitted["scalers"]
    primary_scaler = final_scalers[0]
    final_threshold = 0.5
    if (
        cfg.task == "classification"
        and n_classes == 2
        and cfg.cv.tune_classification_threshold
        and final_tuned.get("inner_oof_proba") is not None
    ):
        final_threshold = tune_binary_threshold(
            y, final_tuned["inner_oof_proba"], selection_metric=sel_metric
        )
    emit_step_result(
        f"[GNN | FinalRefit | DONE] backbone={final_tuned['best_params']['backbone']} | "
        f"strategy={cfg.gnn.refit_strategy} (n={len(final_models)}) | "
        f"best_epochs={final_fitted['selected_epochs']} | thr={final_threshold:.2f} | "
        f"inner_oof {sel_metric}={final_tuned['inner_metric_value']:.4f} ({time.time() - t_final:.2f}s)"
    )

    elapsed_sec = float(time.time() - t0)

    # ── Persist Artifacts ──────────────────────────────────────────────────────
    cfg.to_json(out_root / "config.json")
    cfg.to_yaml(out_root / "config.yaml")

    oof_dict: dict[str, Any] = {
        **status,
        "row_id": dataset.row_ids,
        "data_row": dataset.data_rows,
        "graph_id": dataset.graph_ids,
        "group": dataset.groups.tolist(),
        "outer_fold": outer_fold_assignments.tolist(),
        "observed": y.tolist(),
        "predicted": oof_preds.tolist(),
    }
    if baseline is not None:
        oof_dict["baseline"] = baseline.tolist()
    if cfg.task == "classification" and oof_probas is not None:
        for c in range(n_classes):
            oof_dict[f"prob_class_{c}"] = oof_probas[:, c].tolist()
    oof_df = pd.DataFrame(oof_dict)
    oof_df.to_csv(out_root / "oof_predictions.csv", index=False)

    fold_rows = []
    for rec in fold_audit_records:
        row: dict[str, Any] = {
            "outer_fold": rec["outer_fold"],
            "backbone": rec["best_params"]["backbone"],
            "refit_strategy": rec["refit_strategy"],
            "n_ensemble_members": rec["n_ensemble_members"],
            "selected_epoch": rec["selected_epoch"],
            "inner_metric": rec["inner_metric"],
        }
        for k, v in rec["outer_metrics"].items():
            if k != "confusion_matrix":
                row[k] = v
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(out_root / "fold_metrics.csv", index=False)

    evaluation_payload: dict[str, Any] = {
        "model_type": "gnn",
        "task": cfg.task,
        "seed": cfg.cv.seed,
        "device": str(device),
        "outer_folds": cfg.cv.outer_folds,
        "inner_folds": cfg.cv.inner_folds,
        "grouping": cfg.data.grouping,
        "selection_metric": sel_metric,
        "primary_candidate": "gnn_nested",
        "directed_inputs": input_report,
        "n_samples": n_samples,
        "n_groups": dataset.n_groups,
        "node_in_dim": primary_scaler.node_dim,
        "edge_in_dim": primary_scaler.edge_dim,
        "global_in_dim": primary_scaler.global_dim,
        "geometry_mode": cfg.gnn.geometry_mode,
        "use_radius_edges": cfg.gnn.use_radius_edges,
        "use_3d_geometry_features": cfg.gnn.use_3d_geometry_features,
        "use_spatial_attn_bias": cfg.gnn.use_spatial_attn_bias,
        "has_smiles_2d_fusion": has_smiles_2d_fusion,
        "extra_feature_cols": list(dataset.extra_feature_names),
        "target_transform": cfg.cv.target_transform,
        "delta_learning": {
            "enabled": bool(is_delta),
            "baseline_col": dataset.baseline_col,
            "target_transform": t_transform,
            "include_baseline_as_feature": bool(baseline_feature_added),
        },
        "baseline_only": baseline_only_metrics,
        "loss_type": resolved_loss,
        "refit_strategy": cfg.gnn.refit_strategy,
        "lr_scheduler": cfg.gnn.lr_scheduler,
        "class_names": dataset.class_names,
        "label_mapping": dataset.label_mapping,
        "cutoffs_used": dataset.cutoffs_used,
        "rows_missing_target": dataset.rows_missing_target,
        "rows_invalid_smiles": dataset.rows_invalid_smiles,
        "rows_missing_graph": dataset.rows_missing_graph,
        "rows_missing_baseline": dataset.rows_missing_baseline,
        "elapsed_seconds": elapsed_sec,
        "summary": {
            "gnn_nested": {
                "overall_oof": overall_oof,
                "fold_summary": fold_summary,
            }
        },
        "final_refit": {
            "best_params": final_tuned["best_params"],
            "n_trials": final_tuned["n_trials"],
            "tuning_seeds": cfg.gnn.tuning_seeds,
            "refit_strategy": cfg.gnn.refit_strategy,
            "selected_epoch": int(final_fitted["selected_epoch"]),
            "selected_epochs": [int(e) for e in final_fitted["selected_epochs"]],
            "n_ensemble_members": len(final_models),
            "decision_threshold": float(final_threshold),
            "inner_metric": final_tuned["inner_metric_value"],
            "refit_val_metrics": final_fitted["val_metrics"],
            "inner_epoch_curve": final_tuned["inner_epoch_curve_natural"],
            "refit_seeds": cfg.gnn.refit_seeds,
        },
        "folds": fold_audit_records,
    }
    (out_root / "evaluation.json").write_text(
        json.dumps(evaluation_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    checkpoint = {
        "bundle_version": "2.4" if directed else "2.3",
        "directed_inputs": input_report,
        "model_type": "gnn",
        "task": cfg.task,
        "model_states": [
            {k: v.detach().cpu() for k, v in m.state_dict().items()}
            for m in final_models
        ],
        "params": final_tuned["best_params"],
        "refit_strategy": cfg.gnn.refit_strategy,
        "selected_epoch": int(final_fitted["selected_epoch"]),
        "selected_epochs": [int(e) for e in final_fitted["selected_epochs"]],
        "decision_threshold": float(final_threshold),
        "target_transform": cfg.cv.target_transform,
        "delta_learning": {
            "enabled": bool(is_delta),
            "baseline_col": dataset.baseline_col,
            "target_transform": t_transform,
            "include_baseline_as_feature": bool(baseline_feature_added),
        },
        "node_in_dim": primary_scaler.node_dim,
        "edge_in_dim": primary_scaler.edge_dim,
        "global_in_dim": primary_scaler.global_dim,
        "use_spatial_bias": cfg.gnn.use_spatial_attn_bias,
        "has_smiles_2d_fusion": has_smiles_2d_fusion,
        "use_2d_maccs": cfg.gnn.use_2d_maccs,
        "rdkit_descriptor_names": rdkit_desc_names_used,
        "smiles_col": cfg.data.smiles_col,
        "extra_feature_cols": list(dataset.extra_feature_names),
        "out_dim": 1 if cfg.task == "regression" else n_classes,
        "num_rbf": cfg.gnn.num_rbf,
        "rbf_cutoff": rbf_max,
        "rbf_cutoff_min": rbf_min,
        "scaler": primary_scaler,
        "scalers": final_scalers,
        "gnn_config": cfg.to_dict()["gnn"],
        "class_names": dataset.class_names,
        "label_mapping": dataset.label_mapping,
        "cutoffs_used": dataset.cutoffs_used,
        "target_col": cfg.data.target_col,
        "config": cfg.to_dict(),
        "nested_cv_primary_oof": overall_oof,
    }
    torch.save(checkpoint, out_root / "final_model.pt")

    if cfg.output.save_plots:
        from lumisul_training.plotting import generate_run_plots

        generate_run_plots(
            run_dir=out_root,
            evaluation=evaluation_payload,
            oof_df=oof_df,
            comparison_df=None,
        )

    if baseline_only_metrics is not None:
        emit_step_result(
            f"=== Physics Baseline Only ({dataset.baseline_col}) | {format_metrics_inline(cfg.task, baseline_only_metrics)} ==="
        )
    emit_step_result(
        f"=== GNN Nested-CV Overall OOF | {format_metrics_inline(cfg.task, overall_oof)} ==="
    )
    emit_step_result(
        f"=== GNN Nested CV Complete ({elapsed_sec:.1f}s) | dir={out_root} ==="
    )
    return evaluation_payload
