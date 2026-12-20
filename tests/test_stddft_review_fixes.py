"""Regression tests for stddft_code_review fixes:
  - Exact heavy-atom bond-pair topology checker (blocks rewired graphs)
  - Cryptographic ORCA cache manifest validation (rejects unrelated inputs)
  - D-MPNN subset inference auto-resolving graph_id and strict_graph_match guard
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis.dmpnn_E_review import curate_dataset as cur_mod
from analysis.dmpnn_E_review import run_orca_stddft_all as orca_all
from analysis.dmpnn_E_review import run_orca_stddft_microspecies as orca_ms
from analysis.dmpnn_E_review import run_orca_stddft_post as orca_post
from lumisul_training.config import ExperimentConfig
from lumisul_training.data import canonicalize_smiles, load_dataset
from lumisul_training.features.graphs import load_molecular_graphs
from lumisul_training.inference import predict_from_run
from lumisul_training.splits import build_nested_cv_plan, verify_nested_plan_integrity
from lumisul_training.trainers.gnn_trainer import run_gnn_nested_cv

ROOT = Path(__file__).resolve().parents[1]


class TestStddftReviewFixes(unittest.TestCase):
    def test_bond_pair_topology_rejects_rewired_graph(self):
        # True linear C1-C2-C3-O4
        good = [("C", 0.0, 0.0, 0.0), ("C", 1.5, 0.0, 0.0), ("C", 3.0, 0.0, 0.0), ("O", 4.4, 0.0, 0.0)]
        ok_good, n3d, nrd = orca_ms.check_heavy_topology(good, "CCCO")
        self.assertTrue(ok_good)
        self.assertEqual((n3d, nrd), (3, 3))

        # Rewired C1-C2-O4-C3 has identical contact count (3 == 3) but wrong bond pairs
        rewired = [("C", 0.0, 0.0, 0.0), ("C", 1.5, 0.0, 0.0), ("C", 4.4, 0.0, 0.0), ("O", 2.95, 0.0, 0.0)]
        ok_bad, n3d_b, nrd_b = orca_ms.check_heavy_topology(rewired, "CCCO")
        self.assertFalse(ok_bad)
        self.assertEqual((n3d_b, nrd_b), (3, 3))

    def test_orca_cache_rejects_unrelated_input(self):
        src_out = orca_all.WORK_DIR / "mol_001" / "job.out"
        good_ccco = [("C", 0.0, 0.0, 0.0), ("C", 1.5, 0.0, 0.0), ("C", 3.0, 0.0, 0.0), ("O", 4.4, 0.0, 0.0)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            folder = p / "mol_001"
            folder.mkdir()
            if src_out.is_file():
                shutil.copyfile(src_out, folder / "job.out")
            else:
                (folder / "job.out").write_text(
                    "FINAL SINGLE POINT ENERGY -100.0\n****ORCA TERMINATED NORMALLY****\n",
                    encoding="utf-8",
                )
            with patch.object(orca_all, "WORK_DIR", p), \
                 patch.object(orca_all.subprocess, "run", side_effect=RuntimeError("blocked_live_orca")):
                res = orca_all.run_molecule(
                    dict(rep_row=1, charge=0, coords=good_ccco, can_smiles="CCCO", raw_smiles="CCCO")
                )
            self.assertNotEqual(res["status"], "cached")
            self.assertEqual(res["feats"], {})
            self.assertIn("blocked_live_orca", res["status"])

    def test_dmpnn_subset_inference_auto_graph_id_and_strict_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ExperimentConfig.from_yaml(ROOT / "configs/dmpnn_absorption_regression_quick.yaml")
            src = pd.read_csv(ROOT / cfg.data.dataset_path).iloc[:20].copy()
            src.to_csv(root / "train.csv", index=False)
            cfg.data.dataset_path = str(root / "train.csv")
            cfg.data.graph_dir = str(ROOT / cfg.data.graph_dir)
            cfg.cv.outer_folds = cfg.cv.inner_folds = 2
            cfg.gnn.n_trials = cfg.gnn.min_epochs = cfg.gnn.refit_seeds = 1
            cfg.gnn.max_epochs = 2
            cfg.gnn.device = "cpu"
            cfg.gnn.prestage_to_gpu = False
            cfg.output.save_plots = cfg.output.log_each_trial = False
            ds = load_dataset(cfg)
            run_gnn_nested_cv(cfg, ds, root / "run")

            full_blind = src.drop(columns=[cfg.data.target_col]).copy()
            full_blind.insert(0, "graph_id", np.arange(1, len(full_blind) + 1))
            full_blind.to_csv(root / "full.csv", index=False)
            pred_full, _ = predict_from_run(
                root / "run", input_path=root / "full.csv", graph_dir=cfg.data.graph_dir, device="cpu"
            )

            # Sub-slice rows [14, 9, 4] (1-based graph_ids 15, 10, 5) with id_col=None
            sel = [14, 9, 4]
            sub = full_blind.iloc[sel].copy()
            sub.to_csv(root / "sub.csv", index=False)
            pred_auto, _ = predict_from_run(
                root / "run", input_path=root / "sub.csv", graph_dir=cfg.data.graph_dir,
                id_col=None, device="cpu", strict_graph_match=True,
            )
            pred_explicit, _ = predict_from_run(
                root / "run", input_path=root / "sub.csv", graph_dir=cfg.data.graph_dir,
                id_col="graph_id", device="cpu", strict_graph_match=True,
            )
            self.assertTrue((pred_auto["local_status"] == "matched").all())
            np.testing.assert_allclose(pred_auto["predicted"], pred_explicit["predicted"], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(pred_auto["predicted"], pred_full.iloc[sel]["predicted"], rtol=1e-4, atol=1e-4)

            # Corrupt graph_id to force mismatch -> strict_graph_match=True must raise ValueError
            bad = sub.copy()
            bad["graph_id"] = [1, 2, 3]
            bad.to_csv(root / "bad.csv", index=False)
            with self.assertRaises(ValueError):
                predict_from_run(
                    root / "run", input_path=root / "bad.csv", graph_dir=cfg.data.graph_dir,
                    id_col=None, device="cpu", strict_graph_match=True,
                )

    def test_tanimoto_estimators_sklearn_tags(self) -> None:
        from sklearn.base import is_classifier, is_regressor
        from sklearn.ensemble import VotingClassifier
        from sklearn.pipeline import Pipeline
        from lumisul_training.models.tabular import (
            TanimotoKernelRidge,
            TanimotoSVC,
            TanimotoSVR,
        )

        self.assertTrue(is_classifier(TanimotoSVC()))
        self.assertTrue(is_regressor(TanimotoSVR()))
        self.assertTrue(is_regressor(TanimotoKernelRidge()))

        X = np.random.RandomState(42).rand(24, 6)
        y = np.array([0, 1] * 12)
        pipe = Pipeline([("model", TanimotoSVC(continuous_indices=[0, 1]))])
        self.assertTrue(is_classifier(pipe))
        vc = VotingClassifier(estimators=[("tanimoto", pipe)], voting="soft")
        vc.fit(X, y)
        self.assertEqual(vc.predict_proba(X[:3]).shape, (3, 2))

    def test_explicit_ez_stereo_preserves_row58_e_configuration(self) -> None:
        smi_e = "CN1C=C(/C=C/c2cc[n+](C)c3ccccc23)C(S(=O)(=O)[O-])c2ccccc21"
        coords = orca_post.generate_post_conformer_rdkit(smi_e, seed=2084, n_confs=20)
        ok_ez, flags = orca_all.check_explicit_ez_stereo(coords, smi_e)
        self.assertTrue(ok_ez, f"Expected E conformer, got flags={flags}")
        ok_full, reason = orca_post.check_full_topology_with_h(coords, smi_e)
        self.assertTrue(ok_full, f"Expected valid topology+E/Z, got {reason}")

        # Opposite Z SMILES must be rejected against the E 3D coordinates
        smi_z = smi_e.replace("/C=C/", "/C=C\\")
        ok_z, flags_z = orca_all.check_explicit_ez_stereo(coords, smi_z)
        self.assertFalse(ok_z)
        self.assertTrue(len(flags_z) > 0)

    def test_xtb_failure_never_reuses_stale_output(self) -> None:
        smi = "CCCO"
        original = [
            ("C", 0.0, 0.0, 0.0), ("C", 1.5, 0.0, 0.0),
            ("C", 3.0, 0.0, 0.0), ("O", 4.4, 0.0, 0.0),
        ]
        stale_opt = [(s, x + 0.05, y, z) for s, x, y, z in original]
        changed = [(s, x + 1.0, y, z) for s, x, y, z in original]
        for fn in (orca_post.run_xtb_opt_post, orca_ms.run_xtb_opt_safe, orca_all._xtb_opt_geometry):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "xtb_opt"
                d.mkdir()
                for fname, xyz in [("input.xyz", original), ("xtbopt.xyz", stale_opt)]:
                    (d / fname).write_text(
                        f"{len(xyz)}\nold q=0\n{orca_all._format_xyz_block(xyz)}\n",
                        encoding="utf-8",
                    )
                with patch.object(
                    subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "failure")
                ) as mock_run:
                    out1, ok1, why1 = fn(1, 0, changed, smi, Path(tmp))
                    out2, ok2, why2 = fn(1, 0, changed, smi, Path(tmp))
                self.assertEqual(mock_run.call_count, 2, msg=fn.__name__)
                self.assertFalse(ok1, msg=fn.__name__)
                self.assertFalse(ok2, msg=fn.__name__)
                self.assertFalse(orca_all._coords_close(out1, stale_opt), msg=fn.__name__)
                self.assertFalse(orca_all._coords_close(out2, stale_opt), msg=fn.__name__)
                self.assertTrue(why1.startswith("fallback_xtb_failed"), msg=f"{fn.__name__}: {why1}")
                self.assertTrue(why2.startswith("fallback_xtb_failed"), msg=f"{fn.__name__}: {why2}")
                self.assertFalse((d / "xtbopt.xyz").exists(), msg=fn.__name__)

    def test_orca_coords_sha256_canonical_precision(self) -> None:
        # 12-decimal xTB float near a .5f rounding boundary vs its 14.8f ORCA echoed float
        raw_xtb = [("C", 1.234549998123, -0.000004999999, 2.500005001234)]
        echoed = [
            (s, float(f"{x:14.8f}"), float(f"{y:14.8f}"), float(f"{z:14.8f}"))
            for s, x, y, z in raw_xtb
        ]
        self.assertEqual(orca_all.coords_sha256(raw_xtb), orca_all.coords_sha256(echoed))

    def test_load_dataset_auto_resolves_graph_id_and_joint_group_col(self) -> None:
        post_csv = ROOT / "molecular_data/dataset_multiwfn_E_curated_stddft_post_v2.csv"
        if not post_csv.is_file():
            self.skipTest("Post-binding dataset not present")
        df = pd.read_csv(post_csv)
        with tempfile.TemporaryDirectory() as tmp:
            sub_csv = Path(tmp) / "sub.csv"
            sub = df.iloc[[14, 9, 4]].copy()
            sub.insert(0, "graph_id", [15, 10, 5])
            sub.to_csv(sub_csv, index=False)

            cfg = ExperimentConfig.from_yaml(ROOT / "configs/dmpnn_absorption_regression_stddft_v2.yaml")
            cfg.data.dataset_path = str(sub_csv)
            cfg.data.graph_dir = str(ROOT / cfg.data.graph_dir)
            cfg.data.id_col = None
            ds = load_dataset(cfg)
            self.assertEqual(ds.graph_ids, ["15", "10", "5"])
            graphs = load_molecular_graphs(cfg.data.graph_dir, ds.graph_ids, cfg.gnn, ds.smiles)
            self.assertEqual([g.local_status for g in graphs], ["matched", "matched", "matched"])

            # Test group_col isolates both Pre-binding and Post-binding identities
            grp_csv = Path(tmp) / "joint.csv"
            df_joint = df.copy()
            df_joint["joint_mol_group"] = orca_post.compute_joint_mol_groups(
                df_joint, "Pre-binding SMILES", "post_can_smiles"
            )
            df_joint.to_csv(grp_csv, index=False)
            cfg_p = ExperimentConfig.from_yaml(ROOT / "configs/fp_post_emission_stddft_v2_direct.yaml")
            cfg_p.data.dataset_path = str(grp_csv)
            cfg_p.data.group_col = "joint_mol_group"
            ds_p = load_dataset(cfg_p)
            self.assertEqual(ds_p.n_samples, 115)
            self.assertEqual(ds_p.n_groups, 107)
            plan = build_nested_cv_plan(
                ds_p.y, ds_p.groups, outer_folds=10, inner_folds=5, task="regression", grouped=True, seed=42
            )
            pre_keys = np.array([canonicalize_smiles(s) for s in ds_p.dataframe["Pre-binding SMILES"]])
            post_keys = np.array([canonicalize_smiles(s) for s in ds_p.dataframe["post_can_smiles"]])
            verify_nested_plan_integrity(plan=plan, n_samples=ds_p.n_samples, groups=pre_keys, grouped=True)
            verify_nested_plan_integrity(plan=plan, n_samples=ds_p.n_samples, groups=post_keys, grouped=True)

    def test_recompute_node_geometry_features_matches_distances(self) -> None:
        node_p = ROOT / "molecular_data/new_multiwfn_E_curated/1_nodes.csv"
        edge_p = ROOT / "molecular_data/new_multiwfn_E_curated/1_edges.csv"
        if not node_p.is_file():
            self.skipTest("Curated graph 1 not present")
        nd = pd.read_csv(node_p)
        ed = pd.read_csv(edge_p)
        nd_scaled = nd.copy()
        nd_scaled[["x", "y", "z"]] = nd_scaled[["x", "y", "z"]] * 1.15
        out = cur_mod._recompute_node_geometry_features(nd_scaled, ed)
        np.testing.assert_allclose(out["max_dist"], nd["max_dist"] * 1.15, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out["min_neighbor_dist"], nd["min_neighbor_dist"] * 1.15, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out["mean_bond_angle"], nd["mean_bond_angle"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out["coordination_num"], nd["coordination_num"], rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
