"""Unit tests for all 5 modern PyG MolecularGraphNet backbones and edge cases."""

from __future__ import annotations

import unittest

import torch
from torch_geometric.data import Batch, Data

from lumisul_training.config import DEFAULT_GNN_BACKBONES
from lumisul_training.models.gnn import MolecularGraphNet


def _make_dummy_graph(num_nodes: int, node_dim: int, edge_dim: int, with_edges: bool = True) -> Data:
    x = torch.randn(num_nodes, node_dim)
    if with_edges and num_nodes >= 2:
        src = torch.arange(0, num_nodes - 1, dtype=torch.long)
        dst = torch.arange(1, num_nodes, dtype=torch.long)
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        num_e = edge_index.size(1)
        edge_attr = torch.randn(num_e, edge_dim)
        edge_dist = torch.rand(num_e) * 2.0 + 1.0
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, edge_dim), dtype=torch.float32)
        edge_dist = torch.empty((0,), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_dist=edge_dist)


class TestGNNModels(unittest.TestCase):
    def test_all_backbones_forward_and_backward_regression_and_classification(self) -> None:
        torch.manual_seed(0)
        batch_multi = Batch.from_data_list(
            [_make_dummy_graph(6, 21, 4), _make_dummy_graph(9, 21, 4)]
        )
        batch_single = Batch.from_data_list([_make_dummy_graph(5, 21, 4)])
        batch_no_edges = Batch.from_data_list([_make_dummy_graph(1, 21, 4, with_edges=False)])

        for backbone in DEFAULT_GNN_BACKBONES:
            for norm_type in ("graph", "layer"):
                for readout in ("mean_max_add", "mean_max", "attention"):
                    # Regression
                    reg_model = MolecularGraphNet(
                        node_in_dim=21,
                        edge_in_dim=4,
                        out_dim=1,
                        backbone=backbone,
                        hidden_dim=32,
                        num_layers=2,
                        num_heads=4,
                        dropout=0.1,
                        norm_type=norm_type,
                        readout=readout,
                    )
                    reg_model.train()
                    out_multi = reg_model(batch_multi)
                    self.assertEqual(tuple(out_multi.shape), (2,))
                    loss = out_multi.pow(2).mean()
                    loss.backward()
                    for p in reg_model.parameters():
                        if p.grad is not None:
                            self.assertTrue(torch.isfinite(p.grad).all())

                    # Singleton batch & zero-edge graph safety (no BatchNorm crashes!)
                    reg_model.eval()
                    with torch.no_grad():
                        out_single = reg_model(batch_single)
                        self.assertEqual(tuple(out_single.shape), (1,))
                        out_zero_e = reg_model(batch_no_edges)
                        self.assertEqual(tuple(out_zero_e.shape), (1,))
                        self.assertTrue(torch.isfinite(out_zero_e).all())

            # Classification (3 classes)
            cls_model = MolecularGraphNet(
                node_in_dim=21,
                edge_in_dim=4,
                out_dim=3,
                backbone=backbone,
                hidden_dim=32,
                num_layers=2,
                num_heads=4,
            )
            logits = cls_model(batch_multi)
            self.assertEqual(tuple(logits.shape), (2, 3))
            self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
