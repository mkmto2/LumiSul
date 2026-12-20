"""Self-contained inference engine for trained Fingerprint (.joblib) and 3D GNN (.pt) bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lumisul_training.config import FingerprintConfig, GNNConfig
from lumisul_training.data import (
    discover_graph_prefixes,
    encode_classification_targets,
    read_tabular_file,
    resolve_id_column,
)
from lumisul_training.features.fingerprints import (
    LEGACY_RDKIT_2D_DESCRIPTOR_NAMES,
    FingerprintFeaturizer,
    compute_2d_fusion_features,
)
from lumisul_training.features.graphs import (
    attach_global_features,
    load_molecular_graphs,
)
from lumisul_training.features.dmpnn import input_status
from lumisul_training.metrics import (
    apply_binary_threshold,
    build_baseline_feature_block,
    compute_classification_metrics,
    compute_regression_metrics,
    reconstruct_from_delta,
)


def _resolve_model_artifact(run_or_model_path: str | Path) -> tuple[str, Path]:
    target = Path(run_or_model_path)
    if target.is_dir():
        fp_path = target / "final_model.joblib"
        gnn_path = target / "final_model.pt"
        if fp_path.is_file():
            return "fingerprint", fp_path
        if gnn_path.is_file():
            return "gnn", gnn_path
        raise FileNotFoundError(
            f"No 'final_model.joblib' or 'final_model.pt' found inside {target}"
        )
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact not found: {target}")
    if target.suffix.lower() in (".pt", ".pth"):
        return "gnn", target
    return "fingerprint", target


def _model_supports_nan_imputation(model_obj: Any) -> bool:
    """Detect whether a trained fingerprint model/ensemble includes built-in median NaN imputation."""
    if model_obj is None:
        return False
    cls_name = type(model_obj).__name__
    if cls_name in ("SafeMedianImputer", "SimpleImputer"):
        return True
    if hasattr(model_obj, "_cont_imputer") and getattr(model_obj, "_cont_imputer", None) is not None:
        return True
    if hasattr(model_obj, "regressor_"):
        return _model_supports_nan_imputation(model_obj.regressor_)
    if hasattr(model_obj, "named_steps"):
        steps = model_obj.named_steps
        if "impute" in steps:
            return True
        if "preprocess" in steps and _model_supports_nan_imputation(steps["preprocess"]):
            return True
        if "columns" in steps and _model_supports_nan_imputation(steps["columns"]):
            return True
        if "estimator" in steps and _model_supports_nan_imputation(steps["estimator"]):
            return True
    if hasattr(model_obj, "transformers_"):
        for _, tx, _ in model_obj.transformers_:
            if _model_supports_nan_imputation(tx):
                return True
    if hasattr(model_obj, "estimators_"):
        ests = model_obj.estimators_
        if isinstance(ests, (list, tuple)) and ests:
            return all(_model_supports_nan_imputation(e) for e in ests)
    return False


def _predict_fingerprint(
    model_path: Path,
    input_path: str | Path,
    smiles_col: str | None,
    target_col: str | None,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    bundle = joblib.load(model_path)
    task = bundle["task"]
    df = read_tabular_file(input_path)

    smi_col = smiles_col or bundle.get("smiles_col")
    if not smi_col or smi_col not in df.columns:
        raise KeyError(
            f"SMILES column '{smi_col}' not found in {input_path}. Available: {list(df.columns)}"
        )

    from rdkit import Chem

    valid_idx: list[int] = []
    valid_smiles: list[str] = []
    for i, smi in enumerate(df[smi_col].tolist()):
        if pd.isna(smi) or str(smi).strip() == "":
            continue
        if Chem.MolFromSmiles(str(smi).strip()) is not None:
            valid_idx.append(i)
            valid_smiles.append(str(smi).strip())

    if not valid_idx:
        raise ValueError("No valid SMILES found for prediction.")

    feat_meta = dict(bundle["featurizer_config"])
    desc_names = feat_meta.pop("rdkit_descriptor_names", None)
    if desc_names is None:
        desc_names = list(LEGACY_RDKIT_2D_DESCRIPTOR_NAMES)
    fp_cfg = FingerprintConfig(**feat_meta)
    feat_mat = FingerprintFeaturizer(fp_cfg, descriptor_names=desc_names).transform_smiles(
        valid_smiles
    )
    model = bundle["winner_model"]

    out_df = df.iloc[valid_idx].copy().reset_index(drop=True)
    X_pred = feat_mat.X
    extra_cols = bundle.get("extra_feature_cols") or []
    if extra_cols:
        missing = [c for c in extra_cols if c not in out_df.columns]
        if missing:
            raise KeyError(
                f"Input table is missing extra feature columns required by this model: {missing}"
            )
        raw_extra = np.column_stack(
            [
                pd.to_numeric(out_df[c], errors="coerce").to_numpy(dtype=np.float32)
                for c in extra_cols
            ]
        ).astype(np.float32)
        if _model_supports_nan_imputation(model):
            extra_arr = np.where(np.isfinite(raw_extra), raw_extra, np.nan).astype(np.float32)
        else:
            # Backward compatibility with legacy bundles trained before SafeMedianImputer
            extra_arr = np.nan_to_num(raw_extra, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32
            )
        X_pred = np.hstack([X_pred, extra_arr]).astype(np.float32, copy=False)

    delta_cfg = bundle.get("delta_learning") or {}
    is_delta = bool(task == "regression" and delta_cfg.get("enabled", False))
    baseline_arr: np.ndarray | None = None
    if is_delta:
        b_col = delta_cfg.get("baseline_col")
        if not b_col or b_col not in out_df.columns:
            raise KeyError(
                f"Input table is missing physics baseline column '{b_col}' required by this delta-learning model."
            )
        baseline_arr = pd.to_numeric(out_df[b_col], errors="raise").to_numpy(dtype=np.float64)
        if delta_cfg.get("include_baseline_as_feature", False):
            b_block, _ = build_baseline_feature_block(
                baseline_arr,
                str(b_col),
                transform=str(delta_cfg.get("target_transform", "none")),
            )
            X_pred = np.hstack([X_pred, b_block]).astype(np.float32, copy=False)

    eval_metrics: dict[str, Any] | None = None

    if task == "regression":
        raw_preds = np.asarray(model.predict(X_pred), dtype=np.float64).reshape(-1)
        if is_delta and baseline_arr is not None:
            preds = reconstruct_from_delta(
                raw_preds,
                baseline_arr,
                transform=str(delta_cfg.get("target_transform", "none")),
            )
            out_df["baseline"] = baseline_arr
            out_df["predicted_residual"] = raw_preds
        else:
            preds = raw_preds
        out_df["predicted"] = preds
        if target_col and target_col in out_df.columns:
            mask = pd.to_numeric(out_df[target_col], errors="coerce").notna()
            if mask.any():
                yt = pd.to_numeric(out_df.loc[mask, target_col]).to_numpy(dtype=np.float64)
                eval_metrics = compute_regression_metrics(yt, preds[mask.to_numpy()])
    else:
        raw_preds = np.asarray(model.predict(X_pred), dtype=np.int64).reshape(-1)
        probs: np.ndarray | None = None
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X_pred), dtype=np.float64)
        decision_threshold = float(bundle.get("decision_threshold", 0.5))
        preds = apply_binary_threshold(probs, raw_preds, threshold=decision_threshold)
        class_names = bundle.get("class_names")
        out_df["predicted_class"] = preds
        if class_names:
            out_df["predicted_label"] = [
                class_names[int(c)] if 0 <= int(c) < len(class_names) else str(c)
                for c in preds
            ]
        if probs is not None:
            out_df["confidence"] = probs.max(axis=1)
            for c in range(probs.shape[1]):
                out_df[f"prob_class_{c}"] = probs[:, c]

        if target_col and target_col in out_df.columns:
            mask = out_df[target_col].notna()
            if mask.any():
                yt, _, _, _ = encode_classification_targets(
                    out_df.loc[mask, target_col],
                    cutoffs=bundle.get("cutoffs_used"),
                )
                n_cls = len(class_names) if class_names else int(max(yt.max(), preds.max()) + 1)
                eval_metrics = compute_classification_metrics(
                    yt,
                    preds[mask.to_numpy()],
                    y_proba=probs[mask.to_numpy()] if probs is not None else None,
                    n_classes=n_cls,
                )

    return out_df, eval_metrics


def _predict_gnn(
    model_path: Path,
    graph_dir: str | Path | None,
    input_path: str | Path | None,
    smiles_col: str | None,
    id_col: str | None,
    target_col: str | None,
    device_spec: str,
    batch_size: int,
    strict_graph_match: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    import torch

    from lumisul_training.models.gnn import build_gnn_from_params
    from lumisul_training.trainers.gnn_trainer import (
        _predict_single_model,
        resolve_device,
    )
    from torch_geometric.loader import DataLoader

    device = resolve_device(device_spec)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    task = ckpt["task"]
    # Earlier 3D bundles rounded coordinates before computing geometric descriptors.
    gnn_cfg = GNNConfig(**{"geometry_float64": False, **ckpt["gnn_config"]})
    model_states = ckpt["model_states"]
    scalers = ckpt.get("scalers")
    if not scalers or len(scalers) != len(model_states):
        scalers = [ckpt["scaler"]] * len(model_states)

    available = set()
    if gnn_cfg.needs_graph_files:
        if graph_dir is None:
            raise ValueError("This GNN requires --graph-dir containing '*_nodes.csv'/'*_edges.csv'.")
        available = discover_graph_prefixes(graph_dir)
        if not available:
            raise ValueError(f"No '*_nodes.csv' + '*_edges.csv' pairs found in {graph_dir}")
    if gnn_cfg.is_dmpnn:
        if input_path is None:
            raise ValueError("D-MPNN requires --input with SMILES for the covalent topology.")
    id_col = id_col or ckpt.get("config", {}).get("data", {}).get("id_col")

    meta_df: pd.DataFrame | None = None
    graph_ids: list[str]
    if input_path is not None:
        raw_df = read_tabular_file(input_path)
        if id_col is None or gnn_cfg.is_dmpnn or id_col in raw_df.columns:
            id_col = resolve_id_column(raw_df, id_col)
        kept_rows: list[int] = []
        graph_ids = []
        for idx in range(len(raw_df)):
            if id_col and id_col in raw_df.columns:
                raw_id = raw_df.iloc[idx][id_col]
                if gnn_cfg.is_dmpnn and (pd.isna(raw_id) or not str(raw_id).strip()):
                    raw_id = idx + 1
                gid = (
                    str(int(raw_id))
                    if isinstance(raw_id, (float, np.floating)) and float(raw_id).is_integer()
                    else str(raw_id).strip()
                )
            else:
                gid = str(idx + 1)
            if gid in available or gnn_cfg.is_dmpnn:
                kept_rows.append(idx)
                graph_ids.append(gid)
        if not graph_ids:
            raise ValueError("No rows in input table matched graph files in graph_dir.")
        meta_df = raw_df.iloc[kept_rows].copy().reset_index(drop=True)
    else:
        graph_ids = sorted(
            available, key=lambda s: (0, int(s)) if s.isdigit() else (1, s)
        )

    smiles = None
    if gnn_cfg.is_dmpnn:
        smi_col = smiles_col or ckpt.get("smiles_col")
        if not smi_col or smi_col not in meta_df:
            raise KeyError(f"D-MPNN SMILES column {smi_col!r} not found.")
        smiles = [str(s).strip() for s in meta_df[smi_col]]
    raw_graphs = load_molecular_graphs(graph_dir, graph_ids, gnn_cfg, smiles)
    if gnn_cfg.is_dmpnn:
        schema = ckpt["directed_inputs"]
        if (raw_graphs[0].node_feature_names != schema["node_features"]
                or raw_graphs[0].edge_feature_names != schema["edge_features"]):
            raise ValueError("D-MPNN feature schema differs from the saved model.")
        if strict_graph_match and gnn_cfg.needs_graph_files:
            bad = [
                f"row={i} graph_id={g.graph_id!r} status={g.local_status} file={Path(graph_dir) / f'{g.graph_id}_nodes.csv'}"
                for i, g in enumerate(raw_graphs)
                if g.local_status != "matched"
            ]
            if bad:
                preview = "; ".join(bad[:5])
                raise ValueError(
                    f"Strict graph matching failed for {len(bad)}/{len(raw_graphs)} rows: {preview}"
                )
        for key, values in input_status(raw_graphs).items():
            meta_df[key] = values

    if ckpt.get("has_smiles_2d_fusion", False):
        if meta_df is None:
            raise ValueError(
                "This Hybrid 2D/3D GNN checkpoint was trained with SMILES 2D fusion; "
                "please pass `--input` pointing to a table containing the SMILES column."
            )
        smi_col = smiles_col or ckpt.get("smiles_col")
        if not smi_col or smi_col not in meta_df.columns:
            raise KeyError(
                f"SMILES column '{smi_col}' required for Hybrid 2D/3D GNN inference not found. "
                f"Available: {list(meta_df.columns)}"
            )
        smi_list = [str(s).strip() for s in meta_df[smi_col].tolist()]
        desc_names = ckpt.get("rdkit_descriptor_names") or list(LEGACY_RDKIT_2D_DESCRIPTOR_NAMES)
        fusion_mat, fusion_names = compute_2d_fusion_features(
            smi_list,
            include_maccs=bool(ckpt.get("use_2d_maccs", True)),
            descriptor_names=desc_names,
        )
        raw_graphs = attach_global_features(raw_graphs, fusion_mat, fusion_names)

    extra_cols = ckpt.get("extra_feature_cols") or []
    if extra_cols:
        if meta_df is None:
            raise ValueError(
                f"This GNN checkpoint requires extra feature columns {extra_cols}; please pass `--input`."
            )
        missing = [c for c in extra_cols if c not in meta_df.columns]
        if missing:
            raise KeyError(
                f"Input table is missing extra feature columns required by this GNN model: {missing}"
            )
        extra_arr = np.column_stack(
            [
                pd.to_numeric(meta_df[c], errors="coerce").to_numpy(dtype=np.float32)
                for c in extra_cols
            ]
        )
        raw_graphs = attach_global_features(raw_graphs, extra_arr, list(extra_cols))

    delta_cfg = ckpt.get("delta_learning") or {}
    is_delta = bool(task == "regression" and delta_cfg.get("enabled", False))
    baseline_arr: np.ndarray | None = None
    if is_delta:
        b_col = delta_cfg.get("baseline_col")
        if meta_df is None or not b_col or b_col not in meta_df.columns:
            raise KeyError(
                f"This delta-learning GNN checkpoint requires `--input` containing baseline column '{b_col}'."
            )
        baseline_arr = pd.to_numeric(meta_df[b_col], errors="raise").to_numpy(dtype=np.float64)
        if delta_cfg.get("include_baseline_as_feature", False):
            b_block, b_names = build_baseline_feature_block(
                baseline_arr,
                str(b_col),
                transform=str(delta_cfg.get("target_transform", "none")),
            )
            raw_graphs = attach_global_features(raw_graphs, b_block, b_names)

    models = []
    for state in model_states:
        m = build_gnn_from_params(
            node_in_dim=ckpt["node_in_dim"],
            edge_in_dim=ckpt["edge_in_dim"],
            out_dim=ckpt["out_dim"],
            params=ckpt["params"],
            num_rbf=ckpt["num_rbf"],
            rbf_cutoff=ckpt["rbf_cutoff"],
            rbf_cutoff_min=float(ckpt.get("rbf_cutoff_min", 0.0)),
            global_in_dim=int(ckpt.get("global_in_dim", 0)),
            use_spatial_bias=bool(ckpt.get("use_spatial_bias", False)),
        ).to(device)
        m.load_state_dict(state)
        m.eval()
        models.append(m)

    loader_cache: dict[int, DataLoader] = {}

    def _loader_for(sc) -> DataLoader:
        key = id(sc)
        if key not in loader_cache:
            pyg_list = sc.transform_many(raw_graphs, targets=None)
            loader_cache[key] = DataLoader(pyg_list, batch_size=batch_size, shuffle=False)
        return loader_cache[key]

    out_df = meta_df if meta_df is not None else pd.DataFrame({"graph_id": graph_ids})
    if "graph_id" not in out_df.columns:
        out_df.insert(0, "graph_id", graph_ids)
    elif out_df["graph_id"].astype(str).tolist() != graph_ids:
        out_df.insert(1, "loaded_graph_id", graph_ids)

    eval_metrics: dict[str, Any] | None = None
    if task == "regression":
        seed_raw_preds = np.stack(
            [
                _predict_single_model(m, _loader_for(sc), sc, task, device)[0]
                for m, sc in zip(models, scalers)
            ],
            axis=0,
        )
        mean_raw = seed_raw_preds.mean(axis=0)
        if is_delta and baseline_arr is not None:
            d_tr = str(delta_cfg.get("target_transform", "none"))
            mean_pred = reconstruct_from_delta(mean_raw, baseline_arr, transform=d_tr)
            out_df["baseline"] = baseline_arr
            out_df["predicted_residual"] = mean_raw
            out_df["predicted"] = mean_pred
            if len(models) > 1:
                member_phys = np.stack(
                    [reconstruct_from_delta(sp, baseline_arr, transform=d_tr) for sp in seed_raw_preds],
                    axis=0,
                )
                out_df["prediction_std"] = member_phys.std(axis=0)
        else:
            mean_pred = mean_raw
            out_df["predicted"] = mean_pred
            if len(models) > 1:
                out_df["prediction_std"] = seed_raw_preds.std(axis=0)

        if target_col and target_col in out_df.columns:
            mask = pd.to_numeric(out_df[target_col], errors="coerce").notna()
            if mask.any():
                yt = pd.to_numeric(out_df.loc[mask, target_col]).to_numpy(dtype=np.float64)
                eval_metrics = compute_regression_metrics(yt, mean_pred[mask.to_numpy()])
    else:
        seed_probs = np.stack(
            [
                _predict_single_model(m, _loader_for(sc), sc, task, device)[1]
                for m, sc in zip(models, scalers)
            ],
            axis=0,
        )
        mean_prob = seed_probs.mean(axis=0)
        decision_threshold = float(ckpt.get("decision_threshold", 0.5))
        preds = apply_binary_threshold(
            mean_prob, mean_prob.argmax(axis=1).astype(np.int64), threshold=decision_threshold
        )
        class_names = ckpt.get("class_names")
        out_df["predicted_class"] = preds
        if class_names:
            out_df["predicted_label"] = [
                class_names[int(c)] if 0 <= int(c) < len(class_names) else str(c)
                for c in preds
            ]
        out_df["confidence"] = mean_prob.max(axis=1)
        for c in range(mean_prob.shape[1]):
            out_df[f"prob_class_{c}"] = mean_prob[:, c]

        if target_col and target_col in out_df.columns:
            mask = out_df[target_col].notna()
            if mask.any():
                yt, _, _, _ = encode_classification_targets(
                    out_df.loc[mask, target_col],
                    cutoffs=ckpt.get("cutoffs_used"),
                )
                n_cls = int(ckpt["out_dim"])
                eval_metrics = compute_classification_metrics(
                    yt,
                    preds[mask.to_numpy()],
                    y_proba=mean_prob[mask.to_numpy()],
                    n_classes=n_cls,
                )

    return out_df, eval_metrics


def predict_from_run(
    run_or_model_path: str | Path,
    input_path: str | Path | None = None,
    graph_dir: str | Path | None = None,
    smiles_col: str | None = None,
    id_col: str | None = None,
    target_col: str | None = None,
    output_csv: str | Path | None = None,
    device: str = "cuda",
    batch_size: int = 32,
    strict_graph_match: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Run inference from any saved Fingerprint or GNN training run."""
    from lumisul_training.runtime import suppress_all_warnings

    suppress_all_warnings()
    model_type, artifact_path = _resolve_model_artifact(run_or_model_path)

    if model_type == "fingerprint":
        if input_path is None:
            raise ValueError("Fingerprint prediction requires `--input` CSV/Excel path.")
        out_df, eval_metrics = _predict_fingerprint(
            model_path=artifact_path,
            input_path=input_path,
            smiles_col=smiles_col,
            target_col=target_col,
        )
    else:
        out_df, eval_metrics = _predict_gnn(
            model_path=artifact_path,
            graph_dir=graph_dir,
            input_path=input_path,
            smiles_col=smiles_col,
            id_col=id_col,
            target_col=target_col,
            device_spec=device,
            batch_size=batch_size,
            strict_graph_match=strict_graph_match,
        )

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        if eval_metrics is not None:
            metrics_path = out_path.with_suffix(".metrics.json")
            metrics_path.write_text(
                json.dumps(eval_metrics, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    return out_df, eval_metrics
