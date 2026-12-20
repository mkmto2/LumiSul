"""End-to-end integration tests across all 4 LumiSul pipelines (train, audit, explain, predict)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from lumisul_training.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASET = REPO_ROOT / "molecular_data" / "dataset.csv"
REAL_GRAPHS = REPO_ROOT / "molecular_data" / "new_multiwfn_E_curated"


class TestEndToEndPipelines(unittest.TestCase):
    def test_fingerprint_regression_train_audit_shap_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "fp_reg"
            pred_csv = Path(tmp) / "preds_fp_reg.csv"

            rc = cli_main(
                [
                    "train",
                    "--model",
                    "fingerprint",
                    "--task",
                    "regression",
                    "--dataset",
                    str(REAL_DATASET),
                    "--smiles",
                    "Pre-binding SMILES",
                    "--target",
                    "Pre-binding Absorption Peak",
                    "--grouping",
                    "molecule",
                    "--models",
                    "ridge",
                    "rf",
                    "lightgbm",
                    "--outer-folds",
                    "3",
                    "--inner-folds",
                    "2",
                    "--n-trials",
                    "2",
                    "--shap",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((run_dir / "final_model.joblib").is_file())
            self.assertTrue((run_dir / "evaluation.json").is_file())
            self.assertTrue((run_dir / "oof_predictions.csv").is_file())
            self.assertTrue((run_dir / "model_comparison.csv").is_file())
            self.assertTrue((run_dir / "plots" / "oof_parity_and_residuals.png").is_file())
            self.assertTrue((run_dir / "plots" / "model_comparison.png").is_file())
            self.assertTrue((run_dir / "shap" / "shap_summary.json").is_file())

            audit_rc = cli_main(["audit", "--run", str(run_dir)])
            self.assertEqual(audit_rc, 0)

            pred_rc = cli_main(
                [
                    "predict",
                    "--run",
                    str(run_dir),
                    "--input",
                    str(REAL_DATASET),
                    "--target-col",
                    "Pre-binding Absorption Peak",
                    "--output",
                    str(pred_csv),
                ]
            )
            self.assertEqual(pred_rc, 0)
            pred_df = pd.read_csv(pred_csv)
            self.assertEqual(len(pred_df), 134)
            self.assertIn("predicted", pred_df.columns)
            self.assertTrue(pred_csv.with_suffix(".metrics.json").is_file())

    def test_fingerprint_classification_train_audit_explain_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "fp_cls"
            pred_csv = Path(tmp) / "preds_fp_cls.csv"

            rc = cli_main(
                [
                    "train",
                    "--model",
                    "fingerprint",
                    "--task",
                    "classification",
                    "--dataset",
                    str(REAL_DATASET),
                    "--smiles",
                    "Pre-binding SMILES",
                    "--target",
                    "Response Time",
                    "--cutoffs",
                    "60",
                    "--grouping",
                    "molecule",
                    "--models",
                    "lr_l2",
                    "rf",
                    "xgboost",
                    "--outer-folds",
                    "3",
                    "--inner-folds",
                    "2",
                    "--n-trials",
                    "2",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((run_dir / "final_model.joblib").is_file())
            self.assertTrue((run_dir / "plots" / "oof_confusion_and_roc.png").is_file())

            # Test standalone `explain` subcommand on completed run
            exp_rc = cli_main(["explain", "--run", str(run_dir), "--max-samples", "64"])
            self.assertEqual(exp_rc, 0)
            self.assertTrue((run_dir / "shap" / "shap_summary.json").is_file())

            pred_rc = cli_main(
                [
                    "predict",
                    "--run",
                    str(run_dir),
                    "--input",
                    str(REAL_DATASET),
                    "--target-col",
                    "Response Time",
                    "--output",
                    str(pred_csv),
                ]
            )
            self.assertEqual(pred_rc, 0)
            pred_df = pd.read_csv(pred_csv)
            self.assertEqual(len(pred_df), 134)
            self.assertIn("predicted_class", pred_df.columns)
            self.assertIn("prob_class_1", pred_df.columns)

    def test_gnn_regression_train_audit_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "gnn_reg"
            pred_csv = Path(tmp) / "preds_gnn_reg.csv"

            rc = cli_main(
                [
                    "train",
                    "--model",
                    "gnn",
                    "--task",
                    "regression",
                    "--dataset",
                    str(REAL_DATASET),
                    "--smiles",
                    "Pre-binding SMILES",
                    "--target",
                    "Pre-binding Absorption Peak",
                    "--graph-dir",
                    str(REAL_GRAPHS),
                    "--grouping",
                    "molecule",
                    "--geometry-mode",
                    "invariant",
                    "--use-radius-edges",
                    "--backbones",
                    "gine",
                    "gps",
                    "--outer-folds",
                    "3",
                    "--inner-folds",
                    "2",
                    "--n-trials",
                    "2",
                    "--max-epochs",
                    "5",
                    "--min-epochs",
                    "2",
                    "--refit-seeds",
                    "2",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((run_dir / "final_model.pt").is_file())
            self.assertTrue((run_dir / "plots" / "oof_parity_and_residuals.png").is_file())
            self.assertTrue((run_dir / "plots" / "gnn_inner_epoch_curves.png").is_file())

            eval_data = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_data["n_samples"], 134)
            for fold in eval_data["folds"]:
                self.assertEqual(fold["outer_test_eval_count"], 1)
                self.assertGreaterEqual(fold["selected_epoch"], 2)

            pred_rc = cli_main(
                [
                    "predict",
                    "--run",
                    str(run_dir),
                    "--graph-dir",
                    str(REAL_GRAPHS),
                    "--input",
                    str(REAL_DATASET),
                    "--target-col",
                    "Pre-binding Absorption Peak",
                    "--output",
                    str(pred_csv),
                ]
            )
            self.assertEqual(pred_rc, 0)
            pred_df = pd.read_csv(pred_csv)
            self.assertEqual(len(pred_df), 134)
            self.assertIn("predicted", pred_df.columns)
            self.assertIn("prediction_std", pred_df.columns)

    def test_gnn_classification_train_audit_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "gnn_cls"
            pred_csv = Path(tmp) / "preds_gnn_cls.csv"

            rc = cli_main(
                [
                    "train",
                    "--model",
                    "gnn",
                    "--task",
                    "classification",
                    "--dataset",
                    str(REAL_DATASET),
                    "--smiles",
                    "Pre-binding SMILES",
                    "--target",
                    "Response Time",
                    "--cutoffs",
                    "60",
                    "--graph-dir",
                    str(REAL_GRAPHS),
                    "--grouping",
                    "molecule",
                    "--geometry-mode",
                    "invariant",
                    "--backbones",
                    "gatv2",
                    "transformer",
                    "--outer-folds",
                    "3",
                    "--inner-folds",
                    "2",
                    "--n-trials",
                    "2",
                    "--max-epochs",
                    "5",
                    "--min-epochs",
                    "2",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((run_dir / "final_model.pt").is_file())
            self.assertTrue((run_dir / "plots" / "oof_confusion_and_roc.png").is_file())
            self.assertTrue((run_dir / "plots" / "gnn_inner_epoch_curves.png").is_file())

            pred_rc = cli_main(
                [
                    "predict",
                    "--run",
                    str(run_dir),
                    "--graph-dir",
                    str(REAL_GRAPHS),
                    "--input",
                    str(REAL_DATASET),
                    "--output",
                    str(pred_csv),
                ]
            )
            self.assertEqual(pred_rc, 0)
            pred_df = pd.read_csv(pred_csv)
            self.assertEqual(len(pred_df), 134)
            self.assertIn("predicted_class", pred_df.columns)
            self.assertIn("confidence", pred_df.columns)


if __name__ == "__main__":
    unittest.main()
