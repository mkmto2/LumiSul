"""Leakage-isolation proofs and nested-CV split integrity unit tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lumisul_training.audit import audit_run_directory
from lumisul_training.config import (
    CVConfig,
    DataConfig,
    ExperimentConfig,
    FingerprintConfig,
    GNNConfig,
    OutputConfig,
)
from lumisul_training.data import LoadedDataset, load_dataset
from lumisul_training.features.graphs import load_molecular_graphs
from lumisul_training.splits import build_nested_cv_plan
from lumisul_training.trainers.fingerprint_trainer import run_fingerprint_nested_cv
from lumisul_training.trainers.gnn_trainer import (
    _refit_gnn_fixed_epochs,
    _tune_gnn_on_split,
    predict_gnn_models,
    resolve_device,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASET = REPO_ROOT / "molecular_data" / "dataset.csv"
REAL_GRAPHS = REPO_ROOT / "molecular_data" / "new_multiwfn_E_curated"


class TestSplitsAndLeakage(unittest.TestCase):
    def test_nested_cv_plan_zero_overlap_and_group_isolation(self) -> None:
        cfg = ExperimentConfig(
            model_type="fingerprint",
            task="regression",
            data=DataConfig(
                dataset_path=str(REAL_DATASET),
                smiles_col="Pre-binding SMILES",
                target_col="Pre-binding Absorption Peak",
                grouping="molecule",
            ),
            cv=CVConfig(outer_folds=5, inner_folds=4, seed=42),
        )
        ds = load_dataset(cfg)
        self.assertLess(ds.n_groups, ds.n_samples)  # confirms duplicates exist

        plan = build_nested_cv_plan(
            y=ds.y,
            groups=ds.groups,
            outer_folds=5,
            inner_folds=4,
            task="regression",
            grouped=True,
            seed=42,
        )
        self.assertEqual(len(plan), 5)

        for fold in plan:
            tr_g = set(ds.groups[fold.outer_train_idx].tolist())
            te_g = set(ds.groups[fold.outer_test_idx].tolist())
            self.assertEqual(len(tr_g & te_g), 0)
            for inner in fold.inner_splits:
                in_tr_g = set(ds.groups[fold.outer_train_idx[inner.train_idx]].tolist())
                in_val_g = set(ds.groups[fold.outer_train_idx[inner.test_idx]].tolist())
                self.assertEqual(len(in_tr_g & in_val_g), 0)

    def test_scaffold_grouping_isolation(self) -> None:
        cfg = ExperimentConfig(
            model_type="fingerprint",
            task="classification",
            data=DataConfig(
                dataset_path=str(REAL_DATASET),
                smiles_col="Pre-binding SMILES",
                target_col="Response Time",
                cutoffs=[60.0],
                grouping="scaffold",
            ),
            cv=CVConfig(outer_folds=5, inner_folds=3, seed=7),
        )
        ds = load_dataset(cfg)
        plan = build_nested_cv_plan(
            y=ds.y,
            groups=ds.groups,
            outer_folds=5,
            inner_folds=3,
            task="classification",
            grouped=True,
            seed=7,
        )
        self.assertEqual(len(plan), 5)

    def test_fingerprint_outer_test_poison_canary_zero_leakage(self) -> None:
        """Poisoning outer_test targets on fold 1 must NOT alter fold 1 predictions at all."""
        cfg = ExperimentConfig(
            model_type="fingerprint",
            task="regression",
            data=DataConfig(
                dataset_path=str(REAL_DATASET),
                smiles_col="Pre-binding SMILES",
                target_col="Pre-binding Absorption Peak",
                grouping="molecule",
            ),
            cv=CVConfig(
                outer_folds=3,
                inner_folds=2,
                seed=123,
                selection_metric="mae",
                remove_outliers_train_only=True,
            ),
            fingerprint=FingerprintConfig(
                use_ecfp4=True,
                ecfp4_bits=256,
                use_tt=True,
                tt_bits=256,
                use_maccs=True,
                models=["ridge", "rf"],
                n_trials=2,
                enable_ensembles=True,
                top_n_ensemble=2,
                n_jobs=1,
            ),
            output=OutputConfig(save_plots=False, run_shap=False),
        )
        ds_clean = load_dataset(cfg)
        plan = build_nested_cv_plan(
            y=ds_clean.y,
            groups=ds_clean.groups,
            outer_folds=3,
            inner_folds=2,
            task="regression",
            grouped=True,
            seed=123,
        )
        fold1_test_idx = plan[0].outer_test_idx

        # Create a copy with extreme poison targets on fold 1's outer_test rows ONLY
        y_poison = ds_clean.y.copy()
        y_poison[fold1_test_idx] = 1e9
        ds_poison = LoadedDataset(
            row_ids=list(ds_clean.row_ids),
            data_rows=list(ds_clean.data_rows),
            y=y_poison,
            raw_targets=y_poison.copy(),
            groups=ds_clean.groups.copy(),
            smiles=list(ds_clean.smiles or []),
            canonical_smiles=list(ds_clean.canonical_smiles or []),
            source_rows_total=ds_clean.source_rows_total,
        )

        with tempfile.TemporaryDirectory() as tmp:
            dir_clean = Path(tmp) / "clean"
            dir_poison = Path(tmp) / "poison"
            res_clean = run_fingerprint_nested_cv(cfg, ds_clean, dir_clean)
            # Freeze the clean stratified plan. Re-stratifying on poisoned labels
            # would move held-out molecules into training and compare different folds.
            with patch("lumisul_training.trainers.fingerprint_trainer.build_nested_cv_plan",
                       return_value=plan):
                res_poison = run_fingerprint_nested_cv(cfg, ds_poison, dir_poison)

            oof_clean = pd.read_csv(dir_clean / "oof_predictions.csv")
            oof_poison = pd.read_csv(dir_poison / "oof_predictions.csv")
            np.testing.assert_array_equal(oof_clean.outer_fold, oof_poison.outer_fold)
            np.testing.assert_array_equal(
                np.flatnonzero(oof_clean.outer_fold == 1), np.sort(fold1_test_idx)
            )

            f1_clean = oof_clean.loc[oof_clean["outer_fold"] == 1, "predicted"].to_numpy()
            f1_poison = oof_poison.loc[oof_poison["outer_fold"] == 1, "predicted"].to_numpy()

            np.testing.assert_allclose(f1_clean, f1_poison, rtol=0.0, atol=1e-12)
            self.assertEqual(
                res_clean["folds"][0]["selected_candidate"],
                res_poison["folds"][0]["selected_candidate"],
            )
            self.assertEqual(
                res_clean["folds"][0]["candidates"]["ridge"]["best_params"],
                res_poison["folds"][0]["candidates"]["ridge"]["best_params"],
            )

    def test_gnn_outer_test_poison_canary_zero_leakage(self) -> None:
        """Poisoning outer_test targets on fold 1 must NOT change GNN epoch, hyperparams, or predictions."""
        self._check_gnn_canary("gine", REAL_GRAPHS)

    def test_dmpnn_outer_test_poison_canary_zero_leakage(self) -> None:
        self._check_gnn_canary("dmpnn", REPO_ROOT / "molecular_data/new_multiwfn_E_curated")

    def test_dmpnn_e_outer_test_poison_canary_zero_leakage(self) -> None:
        self._check_gnn_canary("dmpnn", REPO_ROOT / "molecular_data/new_multiwfn_E_curated", expanded=True)

    def _check_gnn_canary(self, backbone: str, graph_dir: Path, expanded: bool = False) -> None:
        # The comparison below uses 1e-12 absolute tolerance. Keep CPU reductions
        # in a fixed order for these paired fits, restoring the caller's setting.
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cfg = ExperimentConfig(
            model_type="gnn",
            task="regression",
            data=DataConfig(
                dataset_path=str(REAL_DATASET),
                smiles_col="Pre-binding SMILES",
                target_col="Pre-binding Absorption Peak",
                graph_dir=str(graph_dir),
                grouping="molecule",
            ),
            cv=CVConfig(outer_folds=3, inner_folds=2, seed=77, selection_metric="mae"),
            gnn=GNNConfig(
                geometry_mode="invariant",
                backbones=[backbone],
                dmpnn_search="expanded" if expanded else "compact",
                tuning_seeds=2 if expanded else 1,
                n_trials=2,
                max_epochs=4,
                min_epochs=2,
                inner_patience=4,
                device="cpu",
            ),
            output=OutputConfig(save_plots=False),
        )
        ds = load_dataset(cfg)
        # Subset to first 24 molecules for rapid deterministic CPU canary verification
        sub_n = 24
        sub_gids = ds.graph_ids[:sub_n]
        sub_y_clean = ds.y[:sub_n].copy()
        sub_groups = ds.groups[:sub_n]
        raw_graphs = load_molecular_graphs(graph_dir, sub_gids, cfg.gnn, ds.smiles[:sub_n])

        plan = build_nested_cv_plan(
            y=sub_y_clean,
            groups=sub_groups,
            outer_folds=3,
            inner_folds=2,
            task="regression",
            grouped=True,
            seed=77,
        )
        fold1 = plan[0]
        device = resolve_device("cpu")

        sub_y_poison = sub_y_clean.copy()
        sub_y_poison[fold1.outer_test_idx] = 1e7

        def _run_fold1(y_vec: np.ndarray):
            tr_g = [raw_graphs[i] for i in fold1.outer_train_idx.tolist()]
            tr_y = y_vec[fold1.outer_train_idx]
            te_g = [raw_graphs[i] for i in fold1.outer_test_idx.tolist()]
            tuned = _tune_gnn_on_split(
                split_graphs=tr_g,
                split_y_phys=tr_y,
                split_y_fit=tr_y,
                inner_splits=fold1.inner_splits,
                cfg=cfg,
                n_classes=1,
                device=device,
                seed=1001,
            )
            models, scaler = _refit_gnn_fixed_epochs(
                train_graphs=tr_g,
                train_y=tr_y,
                params=tuned["best_params"],
                num_epochs=tuned["selected_epoch"],
                cfg=cfg,
                n_classes=1,
                device=device,
                seed=2002,
            )
            preds, _ = predict_gnn_models(
                models=models,
                scaler=scaler,
                graphs=te_g,
                task="regression",
                batch_size=int(tuned["best_params"]["batch_size"]),
                device=device,
            )
            return tuned["selected_epoch"], tuned["best_params"], preds

        ep_c, params_c, pred_c = _run_fold1(sub_y_clean)
        ep_p, params_p, pred_p = _run_fold1(sub_y_poison)

        self.assertEqual(ep_c, ep_p)
        self.assertEqual(params_c, params_p)
        np.testing.assert_allclose(pred_c, pred_p, rtol=0.0, atol=1e-12)

    def test_audit_detects_simulated_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "config.json").write_text(
                json.dumps({"model_type": "gnn", "data": {"grouping": "molecule"}}),
                encoding="utf-8",
            )
            pd.DataFrame(
                {
                    "data_row": [1, 2, 3, 4],
                    "group": ["G1", "G1", "G2", "G3"],
                    "outer_fold": [1, 2, 1, 2],
                    "observed": [1.0, 2.0, 3.0, 4.0],
                    "predicted": [1.1, 2.1, 3.1, 4.1],
                }
            ).to_csv(run_dir / "oof_predictions.csv", index=False)

            # Inject THREE deliberate leakage violations:
            # 1) group G1 split across outer folds 1 and 2
            # 2) inner_validation_rows contains outer_test row 1
            # 3) outer_test_eval_count == 50 (peeking every epoch!)
            leaky_eval = {
                "model_type": "gnn",
                "grouping": "molecule",
                "folds": [
                    {
                        "outer_fold": 1,
                        "outer_train_rows": [2, 4],
                        "outer_test_rows": [1, 3],
                        "inner_validation_rows": [[2, 1], [4]],
                        "selected_epoch": 12,
                        "outer_test_eval_count": 50,
                    },
                    {
                        "outer_fold": 2,
                        "outer_train_rows": [1, 3],
                        "outer_test_rows": [2, 4],
                        "inner_validation_rows": [[1], [3]],
                        "selected_epoch": 10,
                        "outer_test_eval_count": 1,
                    },
                ],
            }
            (run_dir / "evaluation.json").write_text(json.dumps(leaky_eval), encoding="utf-8")

            report = audit_run_directory(run_dir)
            self.assertFalse(report["passed"])
            failed_names = {c["check"] for c in report["checks"] if not c["passed"]}
            self.assertIn("inner_strictly_inside_outer_train", failed_names)
            self.assertIn("group_leakage_isolation", failed_names)
            self.assertIn("gnn_single_outer_test_evaluation", failed_names)


if __name__ == "__main__":
    unittest.main()
