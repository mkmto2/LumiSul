"""Tests for RDKit fingerprint featurization, misnamed xlsx reading, and SE(3)-invariant 3D graphs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from lumisul_training.config import FingerprintConfig, GNNConfig
from lumisul_training.data import read_tabular_file
from lumisul_training.features.fingerprints import FingerprintFeaturizer, RDKIT_2D_DESCRIPTOR_NAMES
from lumisul_training.features.graphs import GraphScaler, load_raw_molecular_graph

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASET = REPO_ROOT / "molecular_data" / "dataset.csv"
REAL_GRAPHS = REPO_ROOT / "molecular_data" / "new_multiwfn_E_curated"


class TestFeatures(unittest.TestCase):
    def test_read_misnamed_xlsx_dataset_csv(self) -> None:
        df = read_tabular_file(REAL_DATASET)
        self.assertEqual(len(df), 134)
        self.assertIn("Pre-binding SMILES", df.columns)
        self.assertIn("Pre-binding Absorption Peak", df.columns)

    def test_fingerprints_atom_order_invariant_and_tt_hashed(self) -> None:
        cfg = FingerprintConfig(
            use_ecfp4=True,
            ecfp4_bits=1024,
            use_tt=True,
            tt_bits=1024,
            tt_counts=True,
            use_maccs=True,
            use_rdkit_descriptors=True,
        )
        featurizer = FingerprintFeaturizer(cfg)
        # Same aspirin molecule written with two different atom orderings, plus caffeine
        smiles = [
            "CC(=O)Oc1ccccc1C(=O)O",
            "O=C(O)c1ccccc1OC(C)=O",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        ]
        mat = featurizer.transform_smiles(smiles)
        self.assertEqual(mat.n_samples, 3)
        self.assertEqual(mat.n_features, 1024 + 1024 + 167 + len(RDKIT_2D_DESCRIPTOR_NAMES))

        # Identical molecule with different SMILES ordering must give identical fingerprint vectors
        np.testing.assert_allclose(mat.X[0], mat.X[1], rtol=0.0, atol=1e-6)

        # Verify TT features are genuinely hashed across the 1024 vector (not packed into 0..k-1!)
        lo, hi = mat.block_slices["tt"]
        tt_aspirin = mat.X[0, lo:hi]
        nonzero_positions = np.where(tt_aspirin > 0)[0]
        self.assertGreater(len(nonzero_positions), 3)
        self.assertGreater(int(nonzero_positions.max()), len(nonzero_positions) + 10)

    def test_graph_loader_se3_invariance(self) -> None:
        """Rotating & translating x,y,z + angle_x/y/z must NOT alter invariant graph features."""
        nodes_df = pd.read_csv(REAL_GRAPHS / "1_nodes.csv")
        edges_df = pd.read_csv(REAL_GRAPHS / "1_edges.csv")
        dists_df = pd.read_csv(REAL_GRAPHS / "1_distances.csv")

        # Arbitrary 3D rotation matrix (90 deg around Z then 45 deg around X) + translation
        theta = np.pi / 4.0
        rot = np.array(
            [
                [0.0, -1.0, 0.0],
                [np.cos(theta), 0.0, -np.sin(theta)],
                [np.sin(theta), 0.0, np.cos(theta)],
            ],
            dtype=np.float64,
        )
        shift = np.array([17.3, -42.1, 9.8], dtype=np.float64)

        rot_nodes = nodes_df.copy()
        xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        xyz_rot = xyz @ rot.T + shift
        rot_nodes[["x", "y", "z"]] = xyz_rot

        rot_edges = edges_df.copy()
        rot_edges[["angle_x", "angle_y", "angle_z"]] = (
            edges_df[["angle_x", "angle_y", "angle_z"]] + 1.23
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rot_nodes.to_csv(tmp_dir / "1_nodes.csv", index=False)
            rot_edges.to_csv(tmp_dir / "1_edges.csv", index=False)
            dists_df.to_csv(tmp_dir / "1_distances.csv", index=False)

            for use_radius in (False, True):
                gnn_cfg = GNNConfig(
                    geometry_mode="invariant",
                    use_radius_edges=use_radius,
                    radius_cutoff=4.0,
                )
                g_orig = load_raw_molecular_graph(REAL_GRAPHS, "1", gnn_cfg)
                g_rot = load_raw_molecular_graph(tmp_dir, "1", gnn_cfg)

                np.testing.assert_allclose(g_orig.node_features, g_rot.node_features, atol=1e-6)
                np.testing.assert_array_equal(g_orig.edge_index, g_rot.edge_index)
                np.testing.assert_allclose(g_orig.edge_features, g_rot.edge_features, atol=1e-6)
                np.testing.assert_allclose(g_orig.edge_distances, g_rot.edge_distances, atol=1e-5)

    def test_graph_scaler_strictly_fit_on_training_graphs(self) -> None:
        gnn_cfg = GNNConfig(geometry_mode="invariant")
        g1 = load_raw_molecular_graph(REAL_GRAPHS, "1", gnn_cfg)
        g2 = load_raw_molecular_graph(REAL_GRAPHS, "2", gnn_cfg)
        g3 = load_raw_molecular_graph(REAL_GRAPHS, "3", gnn_cfg)

        scaler = GraphScaler(scaler_type="standard", target_scaler_type="standard", task="regression")
        scaler.fit([g1, g2], np.array([400.0, 500.0]))
        pyg_test = scaler.transform_graph(g3, target=600.0)

        # Target scaler fitted on [400, 500] has mean=450, std=50 -> 600 maps to +3.0
        self.assertAlmostEqual(float(pyg_test.y.item()), 3.0, places=5)
        inv = scaler.inverse_transform_targets(np.array([3.0]))
        self.assertAlmostEqual(float(inv[0]), 600.0, places=5)


if __name__ == "__main__":
    unittest.main()
