"""Numerical and group-isolation tests for composite response kernels."""
import unittest

import numpy as np
import torch
from sklearn.metrics import ndcg_score

from lumisul_training.models.response_hybrid import (
    CAP,FIXED,FP,SEEDS,WEIGHTS,Sample,crossfit,fit_kernel,grouped,intercept_ridge,
    molecules,objective,predict_kernel,qc_kernel
)
from lumisul_training.models.response_rank import graph_correction,relevance,top_count


class CompositeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(719)
        self.q=rng.normal(size=(48,10))
        self.q[:,8]=1.
        x=rng.normal(size=(48,12))
        self.k=x@x.T/12
        self.t=np.exp(rng.normal(4,1,48))
        self.g=np.repeat(np.arange(24),2)
        self.y=relevance(self.t)

    def test_intercept_saddle_system_and_shift(self):
        n=len(self.t)
        k=self.k
        a,b=intercept_ridge(k,self.y,.3)
        system=np.block([[k+.3*np.eye(n),np.ones((n,1))],
                         [np.ones((1,n)),np.zeros((1,1))]])
        expected=np.linalg.solve(system,np.r_[self.y,0.])
        np.testing.assert_allclose(np.r_[a,b],expected,atol=2.e-12)
        self.assertAlmostEqual(a.sum(),0.,places=12)
        u,v=intercept_ridge(k,self.y+2.7,.3)
        self.assertAlmostEqual(v,b+2.7,places=11)
        np.testing.assert_allclose(a,u,atol=2.e-12)
        with self.assertRaises(ValueError):
            intercept_ridge(k,self.y,0)

    def test_fixed_formula_training_scaler_and_constant_features(self):
        tr=slice(0,30)
        fit=fit_kernel(self.k[tr,tr],self.q[tr],self.y[tr],FIXED)
        mu=self.q[tr].mean(0)
        sd=self.q[tr].std(0)
        sd[8]=1
        z=np.clip((self.q-mu)/sd,-4,4)
        k=.75*self.k+.25*z@z.T/10.
        a,b=intercept_ridge(k[tr,tr],self.y[tr],1)
        estimated=predict_kernel(fit,self.k[30:,tr],self.q[30:])
        np.testing.assert_allclose(estimated,8*(b+k[30:,tr]@a),atol=1e-11)
        np.testing.assert_allclose(np.diag(qc_kernel(z,z,"rbf")),1.)
        fit=fit_kernel(self.k,self.q,self.y,FP)
        np.testing.assert_allclose(predict_kernel(fit,self.k,self.q),
                                   predict_kernel(fit,self.k,self.q*100))

    def test_group_outcomes_cannot_affect_own_nested_offsets(self):
        d=Sample(self.k,self.q,self.t,(self.t<=60).astype(float),self.g)
        tr,va=next(grouped(d,SEEDS[0]))
        alt=self.t.copy()
        alt[va]=10000.
        changed=Sample(self.k,self.q,alt,(alt<=60).astype(float),self.g)
        y,blocks=crossfit(d)
        u,other=crossfit(changed)
        np.testing.assert_allclose(y[va],u[va],atol=1.e-12)
        np.testing.assert_allclose(blocks[0][2],other[0][2],atol=1.e-12)
        for i,(a,b,offset) in enumerate(blocks):
            self.assertFalse(set(d.group[a])&set(d.group[b]))
            self.assertEqual(len(offset),len(a))

    def test_duplicate_median_and_split_guard(self):
        ids=np.arange(48)
        ids[1]=0
        d,first,pool=molecules(self.k,self.q,ids,self.g,self.t)
        self.assertEqual(len(first),47)
        self.assertAlmostEqual(d.times[0],self.t[:2].mean())
        np.testing.assert_allclose(d.x[0],self.q[:2].mean(0))
        np.testing.assert_allclose(pool.sum(1),1.)
        with self.assertRaises(ValueError):
            molecules(self.k,self.q,ids,np.arange(48),self.t)

    def test_ranking_ties_and_bounded_backward_compatibility(self):
        s=np.array([1.,1.,1.,0.,.5,.3])
        y=np.array([1.,.5,0.,0.,1.,0.])
        gain=self.y[:len(y)]
        ndcg=ndcg_score(gain[None,:],s[None,:],k=top_count(len(s)))
        np.testing.assert_allclose(objective(s,y,gain),.5*(.5+ndcg))
        raw=torch.tensor([-1.e4,-.2,0.,.4,1.e4],requires_grad=True)
        self.assertTrue(torch.equal(raw,graph_correction(raw)))
        out=graph_correction(raw,CAP)
        self.assertLessEqual(out.abs().max(),CAP)
        out.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertEqual(WEIGHTS[0],0.)


if __name__=="__main__":
    unittest.main()
