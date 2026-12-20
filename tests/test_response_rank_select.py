"""Invariants of the inner screening proxy and fixed-width masks."""
from types import SimpleNamespace
import unittest

import numpy as np
from sklearn.metrics import ndcg_score

from analysis.response_rank_select.screen import (
    COLUMNS,POLICIES,INNER_SEEDS,candidates,screen_metrics,select,masked,matrix
)
from lumisul_training.models.response_rank import prepare_ranking,relevance,top_count


class SelectionTests(unittest.TestCase):
    def test_filter_constant_and_duplicate(self):
        rng=np.random.default_rng(131)
        x=rng.normal(size=(70,len(COLUMNS)))
        x[:,4]=2*x[:,2]
        x[:,7]=1.
        variants=candidates(x,x[:,2])
        self.assertEqual(set(variants),set(POLICIES))
        for tag,cols in variants.items():
            self.assertNotIn(7,cols)
            if tag in ("reduced","residual4","residual8"):
                self.assertIn(2,cols)
                self.assertNotIn(4,cols)

    def test_tie_metrics_match_ndcg(self):
        s=np.array([1.,1.,1.,0.,0.,-2.])
        credit=np.array([1.,.5,0.,1.,1.,0.])
        y=relevance([1.,15.,300.,50.,45.,90.])
        p,n=screen_metrics(s,credit,y)
        self.assertAlmostEqual(p,.5)
        self.assertAlmostEqual(n,ndcg_score(y[None,:],s[None,:],k=top_count(len(s))))

    def test_repeated_selection_no_mutation(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(44,len(COLUMNS)))
        orig=x.copy()
        ids=np.arange(44)
        group=ids//2
        t=np.exp(x[:,2]+4.)
        k=np.eye(len(t))
        tr=np.arange(40)
        def fit():
            pair=prepare_ranking(k[np.ix_(tr,tr)],ids[tr],group[tr],t[tr])
            return select(pair,x[tr],t[tr])
        label,cols,trace=fit()
        np.testing.assert_array_equal(orig,x)
        self.assertEqual(len(trace),len(POLICIES))
        self.assertEqual(sum(r["selected"] for r in trace),1)
        self.assertTrue(all(r["n_inner"]==4*len(INNER_SEEDS) for r in trace))
        x[40:]=1.e6
        t[40:]=.001
        self.assertEqual((label,cols,trace),fit())

    def test_reject_invalid_mask_or_order(self):
        with self.assertRaises(ValueError):
            masked([],["Response Time"])
        with self.assertRaises(ValueError):
            matrix([SimpleNamespace(global_feature_names=list(reversed(COLUMNS)))])


if __name__=="__main__":
    unittest.main()
