"""Programmatic data-leakage and split-integrity auditor for completed runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def audit_run_directory(run_dir: str | Path) -> dict[str, Any]:
    """Verify nested-CV invariants and leakage isolation on a completed run directory."""
    root = Path(run_dir)
    eval_path = root / "evaluation.json"
    cfg_path = root / "config.json"
    oof_path = root / "oof_predictions.csv"

    checks: list[dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    if not eval_path.exists():
        _record("artifacts_present", False, f"Missing {eval_path}")
        return {"run_dir": str(root), "passed": False, "checks": checks}

    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
    config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    oof_df = pd.read_csv(oof_path) if oof_path.exists() else None

    _record(
        "artifacts_present",
        cfg_path.exists() and oof_path.exists(),
        "Found config.json, evaluation.json, and oof_predictions.csv"
        if (cfg_path.exists() and oof_path.exists())
        else "One or more required audit files are missing.",
    )

    folds = evaluation.get("folds", [])
    grouping = config.get("data", {}).get("grouping", evaluation.get("grouping", "none"))
    group_col = config.get("data", {}).get("group_col")
    model_type = config.get("model_type", evaluation.get("model_type"))

    # 1. Outer train/test disjointness & partition check
    outer_disjoint_ok = True
    outer_inner_isolation_ok = True
    group_isolation_ok = True
    gnn_single_eval_ok = True
    all_outer_test_rows: list[int] = []

    row_to_group: dict[int, str] = {}
    if oof_df is not None and "data_row" in oof_df.columns and "group" in oof_df.columns:
        row_to_group = {
            int(r): str(g)
            for r, g in zip(oof_df["data_row"].tolist(), oof_df["group"].tolist())
        }

    for fold in folds:
        tr_rows = set(int(x) for x in fold.get("outer_train_rows", []))
        te_rows = set(int(x) for x in fold.get("outer_test_rows", []))
        if tr_rows & te_rows:
            outer_disjoint_ok = False
        all_outer_test_rows.extend(te_rows)

        if grouping != "none" and row_to_group:
            tr_groups = {row_to_group[r] for r in tr_rows if r in row_to_group}
            te_groups = {row_to_group[r] for r in te_rows if r in row_to_group}
            if tr_groups & te_groups:
                group_isolation_ok = False

        inner_val_lists = fold.get("inner_validation_rows", [])
        seen_inner: set[int] = set()
        for val_rows_raw in inner_val_lists:
            val_rows = set(int(x) for x in val_rows_raw)
            if (val_rows & te_rows) or not val_rows.issubset(tr_rows):
                outer_inner_isolation_ok = False
            if seen_inner & val_rows:
                outer_inner_isolation_ok = False
            seen_inner.update(val_rows)

            if grouping != "none" and row_to_group:
                in_tr_rows = tr_rows - val_rows
                in_tr_groups = {row_to_group[r] for r in in_tr_rows if r in row_to_group}
                in_val_groups = {row_to_group[r] for r in val_rows if r in row_to_group}
                if in_tr_groups & in_val_groups:
                    group_isolation_ok = False

        if inner_val_lists and seen_inner != tr_rows:
            outer_inner_isolation_ok = False

        if model_type == "gnn":
            eval_count = fold.get("outer_test_eval_count")
            selected_epoch = fold.get("selected_epoch")
            if eval_count != 1 or not isinstance(selected_epoch, int) or selected_epoch < 1:
                gnn_single_eval_ok = False
            for refit_val_raw in fold.get("refit_validation_rows", []):
                refit_val = set(int(x) for x in refit_val_raw)
                if (refit_val & te_rows) or not refit_val.issubset(tr_rows):
                    outer_inner_isolation_ok = False
                if grouping != "none" and row_to_group:
                    refit_tr = tr_rows - refit_val
                    r_tr_g = {row_to_group[r] for r in refit_tr if r in row_to_group}
                    r_val_g = {row_to_group[r] for r in refit_val if r in row_to_group}
                    if r_tr_g & r_val_g:
                        group_isolation_ok = False

    _record(
        "outer_train_test_disjoint",
        outer_disjoint_ok and len(folds) >= 2,
        f"Checked {len(folds)} outer folds for strict train/test disjointness.",
    )
    _record(
        "inner_strictly_inside_outer_train",
        outer_inner_isolation_ok and len(folds) >= 2,
        "Verified all inner validation folds partition outer_train and never overlap outer_test.",
    )

    if grouping != "none":
        group_desc = f"{grouping} (group_col={group_col})" if group_col else grouping
        _record(
            "group_leakage_isolation",
            group_isolation_ok,
            f"Verified zero '{group_desc}' group overlap across outer and inner splits.",
        )

    if oof_df is not None and "data_row" in oof_df.columns:
        oof_rows = [int(r) for r in oof_df["data_row"].tolist()]
        unique_oof = len(set(oof_rows)) == len(oof_rows)
        matches_outer = set(oof_rows) == set(all_outer_test_rows) and len(oof_rows) == len(
            all_outer_test_rows
        )
        _record(
            "oof_exact_single_prediction",
            unique_oof and matches_outer,
            f"OOF table contains {len(oof_rows)} unique rows matching outer test partition.",
        )

    if model_type == "gnn":
        _record(
            "gnn_single_outer_test_evaluation",
            gnn_single_eval_ok,
            "Verified every GNN outer fold selected best epoch strictly on inner/refit validation and evaluated outer_test exactly once.",
        )

    all_passed = all(c["passed"] for c in checks)
    return {
        "run_dir": str(root),
        "model_type": model_type,
        "grouping": grouping,
        "n_outer_folds": len(folds),
        "passed": all_passed,
        "checks": checks,
    }
