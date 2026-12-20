"""Directed message, orbital pooling, graph alignment, and bundle round trips."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from lumisul_training.audit import audit_run_directory
from lumisul_training.config import ExperimentConfig, GNNConfig
from lumisul_training.data import load_dataset
from lumisul_training.features.dmpnn import directed_graph
from lumisul_training.features.graphs import GraphScaler
from lumisul_training.inference import predict_from_run
from lumisul_training.models.dmpnn import DirectedMPNN, incoming_messages, orbital_pool, reverse_bonds
from lumisul_training.trainers.gnn_trainer import run_gnn_nested_cv

ROOT = Path(__file__).resolve().parents[1]


class TestDirectedGraph(unittest.TestCase):
    def test_shuffled_reverse_and_no_immediate_return(self):
        # Edges 1→2, 0→1, 2→1, 1→0. Only the two full paths should survive.
        edges = torch.tensor([[1, 0, 2, 1], [2, 1, 1, 0]])
        h = torch.tensor([[1.], [2.], [3.], [4.]])
        rev = reverse_bonds(edges, 3)
        torch.testing.assert_close(rev, torch.tensor([2, 3, 0, 1]))
        messages = incoming_messages(h, edges[1], 3)[edges[0]] - h[rev]
        torch.testing.assert_close(messages.flatten(), torch.tensor([2., 0., 0., 3.]))
        with self.assertRaises(ValueError):
            reverse_bonds(edges[:, :3], 3)

    def test_pool_is_per_graph_and_per_orbital(self):
        x = torch.tensor([[1.], [5.], [9.], [15.]])
        batch = torch.tensor([0, 0, 1, 1])
        raw = torch.tensor([[3., 0.], [1., 2.], [0., 4.], [0., 2.]])
        mean = torch.tensor([[3.], [12.]])
        h, l = orbital_pool(x, batch, raw, mean)
        torch.testing.assert_close(h, torch.tensor([[2.], [12.]]))
        torch.testing.assert_close(l, torch.tensor([[5.], [11.]]))
        for z in orbital_pool(x, batch, torch.zeros_like(raw), mean):
            torch.testing.assert_close(z, mean)

    def test_local_mapping_and_unscaled_weights(self):
        cfg = GNNConfig(backbones=["dmpnn"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nodes = pd.DataFrame(dict(atomic_num=[6, 6, 8], mwfn_charge=[-.1, .4, -.3],
                                      mwfn_homo_contrib=[.1, .6, .2], mwfn_lumo_contrib=[.4, .3, .1]))
            nodes.to_csv(root / "7_nodes.csv", index=False)
            pd.DataFrame(dict(source_atom_idx=[2, 1], target_atom_idx=[1, 0], bond_type=[1., 1.],
                              mwfn_mayer_bo=[1.1, 1.3])).to_csv(root / "7_edges.csv", index=False)
            graph = directed_graph("CCO", "7", root, cfg)
            self.assertEqual(graph.local_status, "matched")
            j = graph.edge_feature_names.index("mwfn_mayer_bo")
            np.testing.assert_allclose(graph.edge_features[:, j], [1.3, 1.3, 1.1, 1.1])
            wrong = directed_graph("CCN", "7", root, cfg)
            self.assertEqual(wrong.local_status, "identity_mismatch")
            self.assertTrue(np.isnan(wrong.node_features[:, wrong.node_feature_names.index("mwfn_charge")]).all())
            self.assertFalse(wrong.orbital_weights.any())
            self.assertEqual(directed_graph("C", "8", root, cfg).local_status, "missing_graph")
            scaler = GraphScaler(scaler_type="standard").fit([graph])
            data = scaler.transform_graph(graph)
            np.testing.assert_allclose(data.orbital_weights[:, 0], [.1, .6, .2])
            self.assertFalse(scaler.transform_graph(wrong).orbital_weights.any())
            nodes.loc[0, "mwfn_homo_contrib"] = np.nan
            nodes.to_csv(root / "7_nodes.csv", index=False)
            partial = directed_graph("CCO", "7", root, cfg)
            self.assertFalse(partial.orbital_weights[:, 0].any())
            self.assertTrue(partial.orbital_weights[:, 1].any())
            self.assertTrue(torch.isfinite(scaler.transform_graph(partial).x).all())

    def test_batch_invariance_gradient_and_single_atom(self):
        cfg = GNNConfig(backbones=["dmpnn"])
        folder = ROOT / "molecular_data/new_multiwfn_E_curated"
        src = pd.read_csv(ROOT / "molecular_data/dataset_multiwfn_E_curated.csv")
        valid = directed_graph(src.iloc[0, 0], "1", folder, cfg)
        isolated = directed_graph("C", "missing", folder, cfg)
        sc = GraphScaler().fit([valid])
        one, other = sc.transform_many([valid, isolated])
        model = DirectedMPNN(sc.node_dim, sc.edge_dim, hidden_dim=32).eval()
        single = model(one)
        batch = Batch.from_data_list([other, one])
        result = model(batch)
        torch.testing.assert_close(result[1:], single)
        self.assertTrue(torch.isfinite(model(other)).all())
        shuffle = torch.randperm(batch.edge_index.size(1))
        batch.edge_index = batch.edge_index[:, shuffle]
        batch.edge_attr = batch.edge_attr[shuffle]
        torch.testing.assert_close(model(batch), result)
        result.sum().backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(model.orbital_projection.weight.grad.abs().sum()), 0.)

    def test_expanded_and_quick_presets(self):
        for task in ("absorption_regression", "response_classification"):
            base = ROOT / "configs" / f"dmpnn_{task}"
            quick = ExperimentConfig.from_yaml(str(base) + "_quick.yaml")
            full = ExperimentConfig.from_yaml(str(base) + ".yaml")
            self.assertEqual(full.data, quick.data)
            self.assertEqual(full.cv, quick.cv)
            self.assertEqual((quick.gnn.dmpnn_search, quick.gnn.tuning_seeds), ("compact", 1))
            self.assertEqual((full.gnn.dmpnn_search, full.gnn.tuning_seeds), ("expanded", 2))
            self.assertGreater(full.gnn.n_trials, quick.gnn.n_trials)
            full.gnn.tuning_seeds = 0
            with self.assertRaises(ValueError):
                full.validate()

    def test_ablation_config(self):
        cfg = ExperimentConfig.from_yaml(ROOT / "configs/dmpnn_absorption_regression.yaml")
        cfg.gnn.backbones = ["mpnn", "dmpnn"]
        with self.assertRaises(ValueError):
            cfg.validate()
        cfg.gnn.backbones = ["dmpnn"]
        cfg.gnn.use_local_electronic_features = cfg.gnn.use_orbital_pooling = False
        cfg.data.graph_dir = None
        cfg.validate()
        g = directed_graph("CCO", "a", None, cfg.gnn)
        self.assertEqual((g.node_features.shape, g.edge_features.shape), ((3, 20), (4, 8)))
        self.assertIsNone(g.orbital_weights)

    def test_nested_cv_reload_predictions_and_missing_graph(self):
        for preset in ["absorption_regression", "response_classification"]:
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = ExperimentConfig.from_yaml(ROOT / f"configs/dmpnn_{preset}.yaml")
                source = pd.read_csv(ROOT / cfg.data.dataset_path).iloc[:24].copy()
                source["mid"] = np.arange(1, 25)
                source.loc[0, "mid"] = 99999
                source.loc[21, "Pre-binding SMILES"] = "CCN"
                source.to_csv(root / "tiny.csv", index=False)
                cfg.data.id_col = "mid"
                cfg.data.dataset_path = str(root / "tiny.csv")
                cfg.data.graph_dir = str(ROOT / cfg.data.graph_dir)
                cfg.cv.outer_folds = cfg.cv.inner_folds = 2
                cfg.gnn.n_trials = cfg.gnn.min_epochs = cfg.gnn.refit_seeds = 1
                cfg.gnn.device = "cpu"
                cfg.gnn.max_epochs = 2
                cfg.output.save_plots = cfg.output.log_each_trial = False
                ds = load_dataset(cfg)
                self.assertEqual(ds.n_samples, 24)
                report = run_gnn_nested_cv(cfg, ds, root)
                self.assertTrue(audit_run_directory(root)["passed"])
                history = [json.loads(line) for line in (root / "inner_trials.jsonl").read_text().splitlines()]
                self.assertEqual([r["stage"] for r in history], ["Outer 1/2", "Outer 2/2", "FinalRefit"])
                for row in history:
                    self.assertEqual(row["status"], "COMPLETE")
                    self.assertEqual(len(row["best_epochs_by_fold_then_seed"]), 4)
                    self.assertEqual(row["tuning_seeds"], 2)
                    self.assertTrue(np.isfinite(row["inner_metric"]))
                self.assertEqual(report["directed_inputs"]["missing_graph_rows"], [1])
                self.assertEqual(report["directed_inputs"]["mismatched_rows"], [22])
                source.drop(columns=[cfg.data.target_col]).to_csv(root / "predict.csv", index=False)
                args = dict(input_path=root / "predict.csv", graph_dir=cfg.data.graph_dir, device="cpu")
                pred, _ = predict_from_run(root, batch_size=7, **args)
                again, _ = predict_from_run(root / "final_model.pt", batch_size=1, **args)
                self.assertEqual(len(pred), len(source))
                self.assertEqual(pred.local_status.iloc[0], "missing_graph")
                self.assertFalse(pred.homo_available.iloc[21])
                col = "predicted" if cfg.task == "regression" else "prob_class_1"
                self.assertTrue(np.isfinite(pred[col]).all())
                np.testing.assert_allclose(pred[col], again[col], rtol=1e-5, atol=1e-6)
