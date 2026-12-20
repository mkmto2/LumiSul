"""Rank loss direction, tie handling, duplicate pooling and prior leakage checks."""
import unittest
import numpy as np
import torch
from lumisul_training.models.response_rank import (
    prepare_ranking,relevance,discounts,rank_loss,PRIOR_MULTIPLIER
)


class ResponseRankingTests(unittest.TestCase):
    def test_gain_and_direction(self):
        gain = torch.as_tensor(relevance([20.,59.,61.,300.]))
        self.assertTrue(torch.all(gain[:-1]>gain[1:]))
        self.assertLess(gain[1]-gain[2],.01)
        self.assertLess(rank_loss(gain,gain,2),rank_loss(-gain,gain,2))
        z = torch.zeros(4,requires_grad=True)
        rank_loss(z,gain,2).backward()
        self.assertLess(z.grad[0],0.)
        self.assertGreater(z.grad[-1],0.)
        self.assertAlmostEqual(float(z.grad.sum()),0.,places=6)

    def test_ties_share_discount_and_equal_times_have_zero_loss(self):
        s = torch.tensor([2.,1.,1.,-3.])
        d = discounts(s,2)
        self.assertAlmostEqual(float(d[0]),1.)
        self.assertAlmostEqual(float(d[1]),.5/np.log2(3),places=6)
        self.assertEqual(d[1],d[2])
        self.assertEqual(float(d[3]),0.)
        self.assertEqual(float(rank_loss(s,torch.ones(4),2)),0.)
        p = torch.tensor([3,1,0,2])
        gain = torch.tensor([.4,.9,.8,.5])
        self.assertAlmostEqual(float(rank_loss(s,gain,2)),float(rank_loss(s[p],gain[p],2)),places=6)

    def test_duplicate_and_group_isolation(self):
        mat = np.array([[1,.1,.2,.6],[.1,1,.4,.1],[.2,.4,1,.3],[.6,.1,.3,1.]])
        idx = np.array([0,0,1,2,3])
        K = mat[np.ix_(idx,idx)]
        ids,groups = list("aabcd"),list("xxxyz")
        t = np.array([100.,60.,45.,20.,240.])
        a = prepare_ranking(K,ids,groups,t)
        np.testing.assert_allclose(a.times,[80.,45.,20.,240.])
        np.testing.assert_allclose(a.pool@np.arange(5),[.5,2,3,4])
        for g in set(groups):
            keep = a.group!=g
            v = relevance(a.times[keep])
            beta = np.linalg.solve(mat[np.ix_(keep,keep)]+np.eye(keep.sum()),v-v.mean())
            expected = PRIOR_MULTIPLIER*mat[np.ix_(~keep,keep)]@beta
            np.testing.assert_allclose(a.prior[~keep],expected,atol=1e-12)
        # The entire pair and all repeat reports must be invisible to their own priors.
        t[:3] = [30,2000,800]
        b = prepare_ranking(K,ids,groups,t)
        np.testing.assert_allclose(a.prior[:2],b.prior[:2],atol=1e-12)
        with self.assertRaises(ValueError):
            prepare_ranking(K,ids,list("xyxyz"),t)
        with self.assertRaises(ValueError):
            prepare_ranking(K,ids,groups,np.ones(5))

    def test_invalid_times(self):
        for x in [0.,-1.,float("nan"),float("inf")]:
            with self.assertRaises(ValueError):
                relevance([1,x])


if __name__=="__main__":
    unittest.main()
