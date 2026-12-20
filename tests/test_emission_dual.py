"""Data corrections, branch alignment, fold isolation and deployment checks."""
import unittest
import numpy as np
import pandas as pd
import torch

from analysis.dmpnn_E_review.emission_corrections import PRE as PRE_NM, POST as POST_NM, corrected, PEAKS, OFF_ROWS
from analysis.dmpnn_E_review.build_emission_type_dataset import emission_types
from analysis.emission_dual.data import (HERE, ROOT, PRE, POST, LABELS, columns, load_frame,
    make_graphs, targets, plans, aligned_pairs, extract_murcko_scaffold)
from analysis.emission_dual.train import fit_pair_scalers, scale_graphs, network, batch
from analysis.emission_dual.predict import predict, MODELS


class TestDual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.df = load_frame()
        cls.small = cls.df.iloc[[0,1,33,113,125]][["graph_id",PRE,POST,*columns()]]
        cls.pairs = make_graphs(cls.small)

    def test_label_semantics(self):
        x = pd.DataFrame({PRE_NM:[0,500,500,0,None,None],POST_NM:[450,0,450,0,None,450]})
        y = emission_types(x)
        self.assertEqual(list(y[:3]),["Turn-On","Turn-Off","Ratiometric"])
        self.assertTrue(pd.isna(y[3:5]).all())
        self.assertEqual(y[5],"Turn-On")
        x.loc[0,PRE_NM] = -1
        with self.assertRaises(ValueError):
            emission_types(x)

    def test_corrections_and_stale_row(self):
        df = self.df
        self.assertEqual(np.bincount(targets(df,"type")).tolist(),[79,19,36])
        self.assertEqual(np.bincount(targets(df,"mode")).tolist(),[79,55])
        self.assertEqual(df.groupby("joint_mol_group").emission_type.nunique().max(),1)
        self.assertEqual(df.joint_mol_group.nunique(),125)
        self.assertTrue(df.set_index("graph_id").loc[list(OFF_ROWS),"emission_type"].eq("Turn-Off").all())
        for i,v in PEAKS.items():
            self.assertEqual(df[PRE_NM].iloc[i-1],v)
        pd.testing.assert_frame_equal(corrected(df),df)
        with self.assertRaises(ValueError):
            corrected(df.iloc[::-1].reset_index(drop=True))
        src_v2 = pd.read_csv(ROOT/"molecular_data/dataset_multiwfn_E_curated_stddft_post_v2.csv")
        pd.testing.assert_frame_equal(df[src_v2.columns], src_v2, check_exact=False, rtol=1e-10, atol=1e-10)
        self.assertTrue(np.array_equal(df.emission_type,emission_types(df)))

    def test_no_label_inputs_and_order(self):
        pre,post = self.pairs
        self.assertIsNotNone(pre[0].orbital_weights)
        self.assertIsNone(post[0].orbital_weights)
        self.assertEqual(len(pre[0].global_features),64)
        with self.assertRaises(ValueError):
            aligned_pairs(pre,post[::-1])
        with self.assertRaises(ValueError):
            make_graphs(pd.concat([self.small,self.small]))
        with self.assertRaises(KeyError):
            make_graphs(self.small.drop(columns=POST))

    def test_product_and_reactant_gradients(self):
        torch.manual_seed(42)
        scales = fit_pair_scalers(*self.pairs)
        # Product scaler must share exact scaling statistics with reactant on shared topological channels.
        n_node_shared = self.pairs[1][0].node_features.shape[1]
        n_edge_shared = self.pairs[1][0].edge_features.shape[1]
        np.testing.assert_array_equal(scales[1].node_scale_mask, scales[0].node_scale_mask[:n_node_shared])
        np.testing.assert_array_equal(scales[1].edge_scale_mask, scales[0].edge_scale_mask[:n_edge_shared])
        k_node = int(scales[1].node_scale_mask.sum())
        np.testing.assert_allclose(scales[1].node_scaler.mean_, scales[0].node_scaler.mean_[:k_node])
        np.testing.assert_allclose(scales[1].node_scaler.scale_, scales[0].node_scaler.scale_[:k_node])

        a,b = batch(scales,self.pairs,np.arange(len(self.small)))
        a.x.requires_grad_()
        b.x.requires_grad_()
        net = network(scales[0],3,True).eval()
        scores = net(a,b)
        self.assertEqual(tuple(scores.shape),(len(self.small),3))
        scores[:,0].sum().backward()
        for g in (a.x.grad,b.x.grad,net.reaction[0].weight.grad,net.reaction_scale.grad):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.abs().sum()),0.)
        _,changed = batch(scales,self.pairs,[1,0,2,3,4])
        scores2 = net(a,changed)
        self.assertFalse(torch.allclose(scores[0],scores2[0]))
        torch.testing.assert_close(scores[2:],scores2[2:])

        # Symmetric topological delta must vanish identically when product topology equals reactant topology.
        with torch.no_grad():
            same_topo = net.encode_topology(a, n_node_shared, n_edge_shared)
            a_slice = a.clone()
            a_slice.x = a.x[:, :n_node_shared].detach()
            a_slice.edge_attr = a.edge_attr[:, :n_edge_shared].detach()
            a_slice.orbital_weights = None
            post_same = net.encode_topology(a_slice, n_node_shared, n_edge_shared)
            torch.testing.assert_close(same_topo, post_same)

    def test_splits(self):
        df = self.df
        keys = [df[c].map(extract_murcko_scaffold) for c in (PRE,POST)]
        for task,protocol,_,fold in plans(df):
            self.assertEqual(pd.Series(fold).groupby(df.joint_mol_group).nunique().max(),1)
            if protocol=="scaffold5":
                for key in keys:
                    self.assertEqual(pd.Series(fold).groupby(key).nunique().max(),1)
            for k in np.unique(fold):
                self.assertEqual(set(targets(df,task)[fold!=k]),set(range(len(LABELS[task]))))

    def test_refit_without_labels(self):
        for task,names in LABELS.items():
            if not (HERE/f"dual_{task}.joblib").exists():
                self.skipTest("Run full-data refit to check deployment")
            by_model = {}
            for model in MODELS:
                out = predict(self.small,task,model=model)
                np.testing.assert_array_equal(out.graph_id,self.small.graph_id)
                x = out[["p_"+n for n in names]].to_numpy()
                np.testing.assert_allclose(x.sum(1),1,atol=1e-6)
                by_model[model] = x
                # Only graph IDs, SMILES and the 50 raw quantum/structural columns.
                solo = predict(self.small.iloc[[0]][["graph_id", PRE, POST, *columns()[:50]]],task,model=model)
                np.testing.assert_allclose(x[0],solo.filter(like="p_").to_numpy()[0],atol=1e-5)
            np.testing.assert_allclose(by_model["dual_mix"], 0.5*(by_model["dual"]+by_model["kernel"]), atol=1e-6)
            np.testing.assert_allclose(by_model["single_mix"], 0.5*(by_model["single"]+by_model["kernel"]), atol=1e-6)
