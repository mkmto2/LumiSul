"""Release-level integrity, poison-canary leakage, inference, and hygiene tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.emission_dual.data import HERE as EM_DIR, LABELS as EM_LABELS, POST as EM_POST, PRE as EM_PRE, TABLE as EM_TABLE, columns as em_columns, load_frame as em_load_frame, make_graphs as em_make_graphs, plans as em_plans, targets as em_targets
from analysis.emission_dual.evaluate import classify as em_classify, embedding as em_embedding, metrics as em_metrics
from analysis.emission_dual.train import batch as em_batch, fit as em_fit, fit_pair_scalers
from analysis.response_hybrid.explain import (
    DEFAULT_OUT as RH_EXPLAIN_DIR,
    build_fingerprints as rh_build_fingerprints,
    exact_linear_qc_shap as rh_exact_linear_qc_shap,
    exact_rbf_qc_shap as rh_exact_rbf_qc_shap,
    load_unique_dataset as rh_load_unique,
    tanimoto_block_shap as rh_tanimoto_block_shap,
)
from analysis.response_hybrid.model import FOLDER as RH_MODELS_DIR, KERNELS as RH_KERNELS, predict as rh_predict, read_kernel as rh_read_kernel
from analysis.response_hybrid.train import HERE as RH_DIR
from analysis.response_kinetics.data import HERE as RK_DIR
from analysis.response_kinetics.train import jobs as rh_jobs
from analysis.response_rank.train import SETTINGS as RH_SETTINGS
from analysis.response_spatial.data import GRAPHS as RS_GRAPHS, QC as RS_QC, SITES as RS_SITES, SMI as RS_SMI, SOURCE as RS_SOURCE
from analysis.response_spatial.short_time import PROTOCOL as RS_PROTOCOL, can as rs_can, scenarios as rs_scenarios
from lumisul_training.audit import audit_run_directory
from lumisul_training.config import ExperimentConfig
from lumisul_training.inference import predict_from_run
from lumisul_training.models.response_fusion import kernel as tanimoto_kernel
from lumisul_training.models.response_hybrid import CAP as RH_CAP, FIXED as RH_FIXED, FP as RH_FP, fit_kernel, molecules as rh_molecules, predict_kernel, tune as rh_tune
from lumisul_training.models.response_rank import relevance as rh_relevance

ROOT = Path(__file__).resolve().parents[1]

PUBLISHED_RUNS = [
    "fp-curated-smiles-only-scaffold-20261214-154100",
    "fp-curated-stddft-v2-delta-scaffold-20261214-172714",
    "fp-curated-stddft-v2-delta-molecule-20261215-092800",
    "dmpnn-curated-stddft-v2-delta-molecule-20261215-101541",
    "fp-post-absorption-smiles-only-joint-20261216-144717",
    "fp-post-absorption-stddft-v2-direct-joint-20261216-145814",
    "fp-post-emission-smiles-only-joint-20261216-150928",
    "fp-post-emission-stddft-v2-delta-joint-20261216-152003",
    "fp-post-emission-stddft-v2-direct-joint-20261216-153100",
    "dmpnn-post-emission-stddft-v2-direct-joint-20261216-144733",
    "dmpnn-post-absorption-stddft-v2-direct-joint-20261218-164944",
    "dmpnn-pre-emission-stddft-v2-direct-molecule-20261218-164956",
    "fp-pre-emission-smiles-only-molecule-20261218-165403",
    "fp-pre-emission-stddft-v2-direct-molecule-20261218-165418",
]


class TestReleaseIntegrity(unittest.TestCase):
    def test_all_published_runs_audit_and_label_free_predict(self) -> None:
        """Every published run in runs/ must pass audit and run label-free inference cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for run_name in PUBLISHED_RUNS:
                run_dir = ROOT / "runs" / run_name
                with self.subTest(run=run_name):
                    self.assertTrue(run_dir.is_dir(), f"Missing published run: {run_dir}")
                    audit = audit_run_directory(run_dir)
                    self.assertTrue(audit["passed"], f"Audit failed for {run_name}: {audit}")

                    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                    ds_path = ROOT / cfg["data"]["dataset_path"]
                    self.assertTrue(ds_path.is_file(), f"Missing dataset for {run_name}: {ds_path}")
                    df = pd.read_csv(ds_path).iloc[:5].copy()
                    target_col = cfg["data"]["target_col"]
                    if target_col in df.columns:
                        df = df.drop(columns=[target_col])
                    in_csv = tmp_dir / f"{run_name}_in.csv"
                    df.to_csv(in_csv, index=False)

                    gdir = cfg["data"].get("graph_dir")
                    gpath = (ROOT / gdir) if gdir else None
                    pred_df, _ = predict_from_run(
                        run_dir,
                        input_path=in_csv,
                        graph_dir=gpath,
                        device="cpu",
                    )
                    self.assertEqual(len(pred_df), 5)
                    self.assertIn("predicted", pred_df.columns)
                    self.assertTrue(np.isfinite(pred_df["predicted"].to_numpy(float)).all())

    def test_emission_dual_outer_test_poison_canary(self) -> None:
        """Poisoning outer_test labels must produce bit-exact identical fold scalers, D-MPNN, and kernel probs."""
        torch.set_num_threads(1)
        df = em_load_frame()
        pairs = em_make_graphs(df)
        y_clean = em_targets(df, "type")
        _, _, _, folds = next(p for p in em_plans(df) if p[0] == "type" and p[1] == "joint10")
        tr = np.flatnonzero(folds != 1)
        te = np.flatnonzero(folds == 1)

        y_poison = y_clean.copy()
        y_poison[te] = (y_poison[te] + 1) % 3

        scales_c = fit_pair_scalers([pairs[0][i] for i in tr], [pairs[1][i] for i in tr])
        scales_p = fit_pair_scalers([pairs[0][i] for i in tr], [pairs[1][i] for i in tr])
        tr_b_c, te_b_c = em_batch(scales_c, pairs, tr), em_batch(scales_c, pairs, te)
        tr_b_p, te_b_p = em_batch(scales_p, pairs, tr), em_batch(scales_p, pairs, te)

        p_gnn_c = em_fit(scales_c, tr_b_c, y_clean[tr], 3, True, 42010, te_b_c)
        p_gnn_p = em_fit(scales_p, tr_b_p, y_poison[tr], 3, True, 42010, te_b_p)
        np.testing.assert_allclose(p_gnn_c, p_gnn_p, rtol=0.0, atol=1e-12)

        K = 0.5 * (tanimoto_kernel(df[EM_PRE].tolist()) + tanimoto_kernel(df[EM_POST].tolist()))
        x = df[em_columns()].to_numpy(float)
        emb_tr, emb_te = em_embedding(K, x, tr, te)
        p_ker_c = em_classify(emb_tr, y_clean[tr], emb_te)
        p_ker_p = em_classify(emb_tr, y_poison[tr], emb_te)
        np.testing.assert_allclose(p_ker_c, p_ker_p, rtol=0.0, atol=1e-12)

    def test_emission_dual_artifacts_and_bundle_consistency(self) -> None:
        """Saved emission_dual bundles and summary CSVs must match current data and oof.csv exactly."""
        expected_sha = hashlib.sha256(EM_TABLE.read_bytes()).hexdigest()
        for task in ("type", "mode"):
            bundle = joblib.load(EM_DIR / f"dual_{task}.joblib")
            self.assertEqual(bundle["version"], 2)
            self.assertEqual(bundle["dataset_sha256"], expected_sha)
            self.assertEqual(bundle["columns"], em_columns())
            self.assertIn("kernel", bundle)
            self.assertIn("single_states", bundle)

        oof = pd.read_csv(EM_DIR / "oof.csv")
        summary = pd.read_csv(EM_DIR / "summary.csv")
        roc_by_cls = pd.read_csv(EM_DIR / "roc_auc_by_class.csv")
        self.assertEqual(len(summary), 30)
        self.assertEqual(len(roc_by_cls), 30)

        # Recompute summary metrics directly from oof.csv and verify exact match
        for _, row in summary.iterrows():
            sub = oof[
                (oof.task == row.task) & (oof.protocol == row.protocol) & (oof.model == row.model)
            ]
            n_cls = len(EM_LABELS[row.task])
            pcols = [f"p{i}" for i in range(n_cls)]
            ms = [
                em_metrics(g.observed.to_numpy(), g[pcols].to_numpy(), g.predicted.to_numpy())
                for _, g in sub.groupby("seed")
            ]
            avg = pd.DataFrame(ms).mean()
            self.assertAlmostEqual(float(avg["macro"]), float(row["macro"]), places=6)
            self.assertAlmostEqual(float(avg["auc"]), float(row["auc"]), places=6)
            self.assertAlmostEqual(float(avg["logloss"]), float(row["logloss"]), places=6)

    def test_response_hybrid_exported_predictors_and_fold_repro(self) -> None:
        """Verify response_hybrid exported QC10/gated models and exact recomputation on 9 held-out folds."""
        warnings.filterwarnings("ignore", message="The usage of .*scatter.* can be accelerated.*")
        raw = pd.read_csv(RS_SOURCE, usecols=[RS_SMI, *RS_QC])
        raw.insert(0, "graph_id", np.arange(1, len(raw) + 1))
        kin = RK_DIR / "kinetics.csv"
        q = raw.iloc[[34, 121, 39, 111, 54, 87, 38, 99]].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            for case in ("original", "shorter"):
                q.to_csv(path, index=False)
                out = rh_predict(path, "gated", case, RS_GRAPHS, RS_SITES, kin)
                self.assertEqual(len(out), 7)
                self.assertTrue(out.in_training.all())
                self.assertTrue(out.score.is_monotonic_decreasing)
                self.assertTrue((out.graph_delta.abs() <= RH_CAP + 1e-7).all())
                np.testing.assert_allclose(out.prior + out.graph_delta, out.score, atol=1e-7)

                pred = out.set_index("canonical").sort_index()
                q.iloc[::-1].assign(**{"Response Time": 9999}).to_csv(path, index=False)
                alt = rh_predict(path, "gated", case, RS_GRAPHS, RS_SITES, kin).set_index("canonical").sort_index()
                np.testing.assert_allclose(pred.score, alt.score, atol=1e-5)

                q[[RS_SMI, *RS_QC]].to_csv(path, index=False)
                for key in RH_KERNELS:
                    c = rh_predict(path, key, case).set_index("canonical").sort_index()
                    self.assertTrue(np.isfinite(c.score).all())
                    if key == "nested_mix":
                        np.testing.assert_allclose(c.score, pred.prior, atol=1e-8)

                q.drop(columns=[RS_QC[0]]).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    rh_predict(path, "fixed_mix", case)

        # Independently recompute 1 fold per (scheme, case, protocol) = 9 held-out folds
        K = tanimoto_kernel(raw[RS_SMI].tolist())
        x = raw[RS_QC].to_numpy(float)
        labs = rs_scenarios()
        seen = set()
        for split, seed, scheme, case, f, tr, te, grp in rh_jobs(RH_SETTINGS):
            key = (scheme, case, RS_PROTOCOL[split])
            if key in seen:
                continue
            seen.add(key)
            s, first, _ = rh_molecules(K[np.ix_(tr, tr)], x[tr], rs_can[tr], grp[tr], labs[case][tr])
            fit, _ = rh_tune(s)
            d = pd.read_csv(RH_DIR / "oof" / f"{scheme}_{case}.csv")
            o = d[(d.protocol == RS_PROTOCOL[split]) & (d.seed == seed) & (d.fold == f)].sort_values("data_row")
            np.testing.assert_array_equal(te + 1, o.data_row)
            for name, info in [
                ("nested_mix", fit),
                ("fixed_mix", fit_kernel(s.K, s.x, rh_relevance(s.times), RH_FIXED)),
                ("intercept_fp", fit_kernel(s.K, s.x, rh_relevance(s.times), RH_FP)),
            ]:
                a = predict_kernel(info, K[np.ix_(te, tr[first])], x[te])
                np.testing.assert_allclose(a, o[name], atol=1e-10, rtol=0)
        self.assertEqual(len(seen), 9)

    def test_response_hybrid_shap_and_substructure_explain(self) -> None:
        """Verify exact SHAP additivity (<1e-12) and published response_hybrid explain outputs."""
        _, data, _, _, smiles, _, _, _ = rh_load_unique()
        fit_fix, smi_fix = rh_read_kernel(RH_MODELS_DIR / "original_fixed_mix.npz")
        fit_nes, smi_nes = rh_read_kernel(RH_MODELS_DIR / "original_nested_mix.npz")
        self.assertEqual(smiles, smi_fix)
        self.assertEqual(smiles, smi_nes)

        # 1. Exact closed-form linear QC10 SHAP and exact 2^10 RBF QC10 SHAP
        _, _, err_lin, _ = rh_exact_linear_qc_shap(fit_fix, data.x)
        _, _, err_rbf = rh_exact_rbf_qc_shap(fit_nes, data.x)
        self.assertLess(err_lin, 1e-12)
        self.assertLess(err_rbf, 1e-12)

        # 2. Exact-efficiency Tanimoto bit SHAP on ECFP4 (1 antithetic pair)
        _, mats, _ = rh_build_fingerprints(smiles)
        _, _, err_fp = rh_tanimoto_block_shap(mats["ECFP4"], fit_fix["alpha"], 2.0, n_antithetic_pairs=1, seed=7)
        self.assertLess(err_fp, 1e-12)

        # 3. Saved explain tables, metadata, and publication figures
        meta_path = RH_EXPLAIN_DIR / "explain_meta.json"
        self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["n_unique_molecules"], 125)
        self.assertEqual(meta["n_fast_le_60s"], 72)
        self.assertEqual(meta["n_slow_gt_60s"], 53)
        self.assertLess(meta["fixed_full_6154_additivity_err"], 1e-12)
        self.assertLess(meta["nested_full_6154_additivity_err"], 1e-12)
        self.assertLess(meta["gnn_ig_completeness_err"], 0.01)

        for fname in (
            "qc10_shap_summary.csv",
            "qc10_shap_values.csv",
            "fp_bit_shap_summary.csv",
            "model_block_decomposition.csv",
            "gnn_feature_importance.csv",
            "gnn_element_importance.csv",
            "gnn_functional_group_importance.csv",
            "substructure_frequency.csv",
            "extracted_substructures.csv",
            "panel_A_shap_beeswarm.png",
            "panel_B_functional_groups.png",
            "panel_C_feature_importance.png",
            "panel_D_element_importance.png",
            "panel_E_substructure_freq.png",
            "panel_F_extracted_substructures.png",
            "response_time_interpretability_full.png",
            "response_time_interpretability_full.svg",
        ):
            self.assertTrue((RH_EXPLAIN_DIR / fname).is_file(), f"Missing explain artifact: {fname}")

        sub_df = pd.read_csv(RH_EXPLAIN_DIR / "extracted_substructures.csv")
        self.assertEqual(len(sub_df), 16)
        self.assertEqual(set(sub_df["group"]), {"ECFP4", "FCFP4", "AtomPair", "QC10 & D-MPNN Motifs"})

    def test_all_configs_valid_and_paths_exist(self) -> None:
        cfgs = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(cfgs), 15)
        for p in cfgs:
            with self.subTest(config=p.name):
                cfg = ExperimentConfig.from_yaml(p)
                cfg.validate()
                self.assertTrue((ROOT / cfg.data.dataset_path).is_file(), f"Missing dataset in {p.name}")
                if cfg.data.graph_dir:
                    self.assertTrue((ROOT / cfg.data.graph_dir).is_dir(), f"Missing graph_dir in {p.name}")

    def test_release_hygiene_size_and_no_personal_paths(self) -> None:
        """Ensure GitHub-safe file sizes, zero stray scratch/manuscripts, and zero hardcoded local paths."""
        forbidden_exts = {".docx", ".pptx", ".chk", ".fch", ".fchk"}
        personal_pat = re.compile(
            r"(?:[a-z]:[\\/]+(?:users|anaconda|LumiSul|Orca|xtb|Multiwfn)[\\/]|/home/[^/\s]+/)",
            re.IGNORECASE,
        )
        max_bytes = 50 * 1024 * 1024  # 50 MB soft cap (GitHub hard cap is 100 MB)
        for root, dirs, files in os.walk(ROOT):
            if ".git" in Path(root).parts:
                continue
            for fn in files:
                p = Path(root) / fn
                ext = p.suffix.lower()
                self.assertNotIn(ext, forbidden_exts, f"Forbidden binary/manuscript in release: {p}")
                self.assertLess(p.stat().st_size, max_bytes, f"File exceeds 50 MB GitHub threshold: {p}")
                if ext in {".py", ".yaml", ".yml", ".md", ".ps1", ".log", ".json", ".jsonl"} and p.name != "test_release_integrity.py":
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    m = personal_pat.search(txt)
                    if m is not None:
                        self.fail(f"Hardcoded local path {m.group(0)!r} found in {p.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
