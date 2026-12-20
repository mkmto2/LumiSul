"""Test reaction-coordinate descriptors independently of the project data or xTB executable."""
from copy import deepcopy
import unittest

import numpy as np
from rdkit import Chem

from analysis.response_kinetics.features import summarize
from analysis.response_kinetics.scan import D,KCAL,place,control


class ReactionScanTests(unittest.TestCase):
    def record(self):
        frames = []
        for d,e in zip(D,[0,-2,-1,1,0,-2,2,5]):
            xyz = [[0.,0.,0.],[0.,0.,d],[1.,0.,d+.6],[-.5,1.,d+.6],[-.5,-1.,d+.6]]
            frames.append(dict(target=d,actual=d,energy=-33.+e/KCAL,iterations=4,bias_kcal=1.,
                cs_wbo=.3 if d>2 else .65,other_wbo=.01,so3_charge=-2 if d>2.5 else -1.5,
                max_bond_ratio=1.04,max_so=1.54,xyz=xyz,probe=-12.+(3/KCAL if d==2.3 else 0),
                so3=-20.+(1/KCAL if d==2.3 else 0)))
        return dict(status="ok",atom_1based=1,symbols=list("CSOOO"),frames=frames)

    def test_excursion_from_preceding_minimum_and_decomposition(self):
        r = self.record()
        result,_ = summarize(r)
        self.assertEqual(result["qc"],"ok")
        self.assertAlmostEqual(result["cs_rise"],3.)
        self.assertAlmostEqual(result["cs_work_2p5"],1.)
        self.assertAlmostEqual(result["cs_strain_2p3"],4.)
        self.assertAlmostEqual(result["cs_interaction_2p3"],-4.)
        self.assertAlmostEqual(result["cs_dq_2p3"],.5)
        shifted = deepcopy(r)
        for f in shifted["frames"]:
            f["energy"] += 8
            f["bias_kcal"] += 5
        after,_ = summarize(shifted)
        self.assertAlmostEqual(result["cs_rise"],after["cs_rise"])

    def test_reject_partial_or_mismatched_geometry(self):
        r = self.record()
        r["frames"] = r["frames"][:-1]
        with self.assertRaises(ValueError):
            summarize(r)
        r = self.record()
        r["frames"][0]["xyz"][1][2] -= .2
        with self.assertRaises(ValueError):
            summarize(r)

    def test_screen_alternate_bond(self):
        r = self.record()
        r["frames"][3]["other_wbo"] = .8
        self.assertEqual(summarize(r)[0]["qc"],"other_bond")

    def test_incoming_sulfur_and_orientation(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C=O"))
        xyz = np.array([[0.,0.,0.],[1.2,0.,0.],[-.55,.95,0.],[-.55,-.95,0.]])
        nb,x = place(mol,xyz,0)
        self.assertEqual(nb,[1,2,3])
        self.assertAlmostEqual(np.linalg.norm(x[4]-x[0]),D[0])
        self.assertTrue(np.all((x[5:]-x[4])@(x[4]-x[0])>0))
        self.assertEqual(control(0,4,nb,D[0]).count("angle:"),6)
        self.assertIn("distance: 1,5,3.4",control(0,4,nb,D[0]))


if __name__=="__main__":
    unittest.main()
