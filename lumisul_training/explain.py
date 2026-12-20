"""Modern SHAP interpretability analysis (full features + MACCS chemical substructures)."""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lumisul_training.config import ExperimentConfig, FingerprintConfig
from lumisul_training.data import load_dataset
from lumisul_training.features.fingerprints import (
    LEGACY_RDKIT_2D_DESCRIPTOR_NAMES,
    FingerprintFeaturizer,
)
from lumisul_training.metrics import build_baseline_feature_block

logger = logging.getLogger(__name__)


def _extract_tree_components(model_obj) -> tuple[Any, Any]:
    """Unwrap Pipeline / TransformedTargetRegressor into ``(preprocess_or_None, tree_estimator)``."""
    obj = model_obj
    if hasattr(obj, "regressor_"):
        obj = obj.regressor_
    preprocess = None
    if hasattr(obj, "named_steps"):
        preprocess = obj.named_steps.get("preprocess")
        if "estimator" in obj.named_steps:
            obj = obj.named_steps["estimator"]
    return preprocess, obj


def _extract_tree_estimator(model_obj):
    """Unwrap Pipeline / TransformedTargetRegressor to reach the underlying tree estimator."""
    _, estimator = _extract_tree_components(model_obj)
    return estimator


def _get_maccs_smarts_map() -> dict[int, str]:
    try:
        from rdkit.Chem import MACCSkeys

        return {int(bit): str(pattern[0]) for bit, pattern in MACCSkeys.smartsPatts.items()}
    except Exception:
        return {}


def _normalize_shap_output(raw_shap) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(abs_importance_2d, signed_2d_or_none)`` across SHAP 0.45 - 0.51+ shapes."""
    if isinstance(raw_shap, list):
        stacked = np.stack([np.asarray(v, dtype=np.float64) for v in raw_shap], axis=-1)
        return np.abs(stacked).mean(axis=-1), (
            stacked[:, :, 1] if stacked.shape[-1] == 2 else None
        )
    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        # Modern SHAP (N, D, C)
        return np.abs(arr).mean(axis=-1), (arr[:, :, 1] if arr.shape[-1] == 2 else None)
    if arr.ndim == 2:
        return np.abs(arr), arr
    raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")


def run_shap_analysis(
    run_dir: str | Path,
    X: np.ndarray,
    bundle: dict[str, Any],
    model_name: str | None = None,
    max_samples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute SHAP feature importance on a refitted tree model from ``bundle``."""
    import shap

    out_root = Path(run_dir)
    shap_dir = out_root / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    models_map = bundle.get("models", {})
    target_name = model_name or bundle.get("best_tree_name") or bundle.get("winner_name")
    if target_name not in models_map:
        raise KeyError(
            f"Model '{target_name}' not found in saved bundle. Available: {list(models_map.keys())}"
        )

    preprocess, estimator = _extract_tree_components(models_map[target_name])
    feature_names: list[str] = list(bundle["feature_names"])
    block_slices: dict[str, tuple[int, int]] = {
        k: (int(v[0]), int(v[1])) for k, v in bundle["block_slices"].items()
    }

    rng = np.random.default_rng(seed)
    n_sub = min(int(max_samples), len(X))
    idx = rng.choice(len(X), size=n_sub, replace=False) if n_sub < len(X) else np.arange(len(X))
    X_sub = np.asarray(X[idx], dtype=np.float32)
    if preprocess is not None:
        try:
            X_tx = np.asarray(preprocess.transform(X_sub), dtype=np.float32)
            if X_tx.shape == X_sub.shape:
                X_sub = X_tx
        except Exception as exc:
            logger.warning("SHAP preprocessor transform skipped: %s", exc)
    if bool(np.any(~np.isfinite(X_sub))):
        X_sub = np.nan_to_num(X_sub, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    explainer = shap.TreeExplainer(estimator)
    raw_vals = explainer.shap_values(X_sub)
    abs_shap, signed_shap = _normalize_shap_output(raw_vals)

    mean_abs = abs_shap.mean(axis=0)
    full_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    full_csv = shap_dir / f"{target_name}_feature_importance.csv"
    full_df.to_csv(full_csv, index=False)

    # Top-20 all features bar plot
    top20 = full_df.head(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(top20)), top20["mean_abs_shap"].to_numpy(), color="#2b6cb0")
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["feature"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"{target_name} — Top 20 Features (SHAP)")
    fig.tight_layout()
    fig.savefig(shap_dir / f"{target_name}_top20_features.png", dpi=200)
    plt.close(fig)

    outputs: dict[str, Any] = {
        "model_name": target_name,
        "n_samples_explained": int(n_sub),
        "full_importance_csv": str(full_csv),
        "top_features": full_df.head(10).to_dict(orient="records"),
    }

    # MACCS substructure breakdown with RDKit SMARTS descriptions
    if "maccs" in block_slices:
        s_lo, s_hi = block_slices["maccs"]
        maccs_names = feature_names[s_lo:s_hi]
        maccs_imp = mean_abs[s_lo:s_hi]
        smarts_map = _get_maccs_smarts_map()
        maccs_smarts = [smarts_map.get(i, "") for i in range(len(maccs_names))]

        maccs_df = (
            pd.DataFrame(
                {
                    "feature": maccs_names,
                    "bit_index": list(range(len(maccs_names))),
                    "smarts": maccs_smarts,
                    "mean_abs_shap": maccs_imp,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        maccs_csv = shap_dir / f"{target_name}_maccs_importance.csv"
        maccs_df.to_csv(maccs_csv, index=False)

        top_m = maccs_df.head(20)
        labels = [
            f"{r['feature']} ({r['smarts'][:22]})" if r["smarts"] else r["feature"]
            for _, r in top_m.iterrows()
        ]
        fig, ax = plt.subplots(figsize=(10, 6.5))
        ax.barh(range(len(top_m)), top_m["mean_abs_shap"].to_numpy(), color="#2f855a")
        ax.set_yticks(range(len(top_m)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"{target_name} — Top 20 MACCS Substructure Keys (SHAP)")
        fig.tight_layout()
        fig.savefig(shap_dir / f"{target_name}_maccs_top20.png", dpi=200)
        plt.close(fig)

        if signed_shap is not None:
            try:
                plt.figure(figsize=(10, 6.5))
                summary_kwargs: dict[str, Any] = {
                    "feature_names": maccs_names,
                    "max_display": 20,
                    "show": False,
                }
                if "rng" in inspect.signature(shap.summary_plot).parameters:
                    summary_kwargs["rng"] = np.random.default_rng(seed)
                shap.summary_plot(
                    signed_shap[:, s_lo:s_hi],
                    X_sub[:, s_lo:s_hi],
                    **summary_kwargs,
                )
                plt.title(f"{target_name} — MACCS SHAP Summary")
                plt.tight_layout()
                plt.savefig(shap_dir / f"{target_name}_maccs_beeswarm.png", dpi=200, bbox_inches="tight")
                plt.close()
            except Exception as exc:
                logger.warning("Skipping SHAP beeswarm plot: %s", exc)

        outputs["maccs_importance_csv"] = str(maccs_csv)
        outputs["top_maccs"] = maccs_df.head(10).to_dict(orient="records")

    (shap_dir / "shap_summary.json").write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return outputs


def explain_run_directory(
    run_dir: str | Path,
    dataset_path: str | Path | None = None,
    model_name: str | None = None,
    max_samples: int = 500,
) -> dict[str, Any]:
    """Run SHAP interpretability on an already-completed fingerprint run directory."""
    root = Path(run_dir)
    bundle_path = root / "final_model.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Fingerprint bundle not found at {bundle_path}. SHAP TreeExplainer applies to fingerprint tree models."
        )
    bundle = joblib.load(bundle_path)
    cfg = ExperimentConfig.from_dict(bundle["config"])
    if dataset_path is not None:
        cfg.data.dataset_path = str(dataset_path)

    loaded = load_dataset(cfg)
    assert loaded.smiles is not None
    feat_meta = dict(bundle["featurizer_config"])
    desc_names = feat_meta.pop("rdkit_descriptor_names", None)
    if desc_names is None:
        desc_names = list(LEGACY_RDKIT_2D_DESCRIPTOR_NAMES)
    fp_cfg = FingerprintConfig(**feat_meta)
    feat_mat = FingerprintFeaturizer(fp_cfg, descriptor_names=desc_names).transform_smiles(
        loaded.smiles
    )
    X_all = feat_mat.X
    if loaded.extra_features is not None and loaded.extra_features.shape[1] > 0:
        X_all = np.hstack([X_all, np.asarray(loaded.extra_features, dtype=np.float32)]).astype(
            np.float32, copy=False
        )
    delta_cfg = bundle.get("delta_learning") or {}
    if (
        delta_cfg.get("enabled", False)
        and delta_cfg.get("include_baseline_as_feature", False)
        and loaded.baseline is not None
    ):
        b_block, _ = build_baseline_feature_block(
            loaded.baseline,
            str(delta_cfg.get("baseline_col", "baseline")),
            transform=str(delta_cfg.get("target_transform", "none")),
        )
        X_all = np.hstack([X_all, b_block]).astype(np.float32, copy=False)
    return run_shap_analysis(
        run_dir=root,
        X=X_all,
        bundle=bundle,
        model_name=model_name,
        max_samples=max_samples,
        seed=cfg.cv.seed,
    )
