"""Invariants of reactant-only geometry and the cross-fitted fingerprint prior."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.special import expit

from lumisul_training.features.site_spatial import (
    coordinate_digest,describe,face_geometry,parse_fukui,xtb_fukui
)
from lumisul_training.models.response_fusion import fit_prior,kernel


class SiteSpaceTests(unittest.TestCase):
    def setUp(self):
        self.mol = Chem.AddHs(Chem.MolFromSmiles("COc1ccccc1C=C(C)C#N"))
        self.assertEqual(AllChem.EmbedMolecule(self.mol,randomSeed=42),0)
        self.xyz = self.mol.GetConformer().GetPositions()
        self.weights = np.ones(len(self.xyz))*.01
        self.weights[2:6] = [.12,.09,.07,.07]

    def test_frame_and_atom_permutation_invariance(self):
        rng = np.random.default_rng(215)
        order = rng.permutation(len(self.xyz))
        m2 = Chem.RenumberAtoms(self.mol,order.tolist())
        rot,_ = np.linalg.qr(rng.normal(size=(3,3)))
        a,detail = describe(self.mol,self.xyz,self.weights)
        self.assertAlmostEqual(detail.weight.sum(),1)
        self.assertEqual((detail.weight>0).sum(),4)
        for sign in (1,-1):
            xyz = sign*self.xyz[order]@rot+np.array([8,10,6])
            b,_ = describe(m2,xyz,self.weights[order])
            np.testing.assert_allclose(list(a.values()),list(b.values()),atol=1e-10)

    def test_steric_obstruction_changes_one_face(self):
        angles = np.arange(3)*2*np.pi/3
        xyz = np.vstack(([0.,0.,0.],np.stack([np.cos(angles),np.sin(angles),np.zeros(3)],axis=1)*1.45))
        a = face_geometry(xyz,np.full(4,1.7),0,[1,2,3])
        b = face_geometry(np.vstack([xyz,[0.,0.,3.8]]),np.full(5,1.7),0,[1,2,3])
        self.assertEqual(a[0],a[1])
        self.assertAlmostEqual(a[0],b[0])
        self.assertGreater(a[1],b[1])
        self.assertGreater(b[3],a[3])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            describe(self.mol,self.xyz,np.full(len(self.xyz),np.nan))
        with self.assertRaises(ValueError):
            describe(self.mol,self.xyz[:-1],self.weights)
        with self.assertRaises(ValueError):
            describe(self.mol,self.xyz,-self.weights)
        self.assertNotEqual(coordinate_digest(self.mol,self.xyz),coordinate_digest(self.mol,self.xyz+.1))

    def test_failed_xtb_is_not_cached(self):
        with TemporaryDirectory() as d, patch("shutil.which",return_value=__file__), \
             patch("subprocess.run",side_effect=TimeoutError()):
            with self.assertRaises(TimeoutError):
                xtb_fukui(self.mol,self.xyz,d)
            self.assertFalse(list(Path(d).glob("*.log")))

    def test_xtb_validation(self):
        out = ("convergence criteria satisfied\nnet charge 0\nFukui functions:\n# f(+) f(-) f(0)\n"
               "1C 0.7 0.6 0.65\n2O 0.3 0.4 0.35\n\nnormal termination of xtb")
        self.assertEqual(parse_fukui(out,["C","O"],0)[0,0],.7)
        for text in (out.replace("normal termination","failed termination"),out.replace("2O","2N"),
                     out.replace("charge 0","charge 1"),out.replace("0.3 ","0.8 ")):
            with self.assertRaises(ValueError):
                parse_fukui(text,["C","O"],0)


class PriorTests(unittest.TestCase):
    def test_prior_matches_explicit_holdout_and_excludes_labels(self):
        s = ["CCC","CCO","CCN","COC","CCO","CN","CO"]
        grp = np.array([1,2,2,3,2,4,1])
        y = np.array([1,0,1,0,1,1,0])
        K = kernel(s)
        np.testing.assert_allclose(K[:3],kernel(s[:3],s))
        alpha,train = fit_prior(K,y,grp)
        np.testing.assert_allclose(alpha,np.linalg.solve(K+np.eye(len(y)),y-y.mean()))
        for g in np.unique(grp):
            te = grp==g
            tr = ~te
            coef = np.linalg.solve(K[np.ix_(tr,tr)]+np.eye(tr.sum()),y[tr]-y[tr].mean())
            np.testing.assert_allclose(K[np.ix_(te,tr)]@coef,train[te],atol=1e-12)
            changed = np.where(te,1-y,y)
            np.testing.assert_array_equal(train[te],fit_prior(K,changed,grp)[1][te])

    def test_reject_single_group(self):
        with self.assertRaises(ValueError):
            fit_prior(np.eye(3),np.array([0,1,0]),np.ones(3))
