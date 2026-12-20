"""Unit and data-integrity tests for analysis/site_response (94-molecule OW Fukui study)."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from rdkit import Chem

from analysis.site_response.analyze import candidates, partner, skeleton

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "analysis" / "site_response"


class TestSiteResponse(unittest.TestCase):
    def test_synthetic_michael_addition_site_mapping(self) -> None:
        # Simple conjugated enone: C=C-C=O + SO3H -> beta-sulfonate addition on terminal sp2 C
        pre = Chem.MolFromSmiles("C=CC(=O)C")
        post = Chem.MolFromSmiles("O=S(=O)([O-])CCC(=O)C")
        hits, status = candidates(pre, post)
        self.assertEqual(status, "ok")
        self.assertEqual(hits, [(0,)])
        j, bond_kind = partner(pre, 0)
        self.assertEqual(j, 1)
        self.assertEqual(bond_kind, "C=C")

        # Skeleton strips bond order & formal charge while preserving heavy-atom connectivity
        skel, kept = skeleton(pre, {0})
        self.assertEqual(skel.GetNumAtoms(), pre.GetNumAtoms() - 1)
        self.assertEqual(len(kept), pre.GetNumAtoms() - 1)

    def test_rejects_invalid_and_unsaturated_products(self) -> None:
        pre = Chem.MolFromSmiles("C=CC(=O)C")
        # Missing product
        self.assertEqual(candidates(pre, None), ([], "invalid_or_missing_product"))
        # Wrong atom delta (not a multiple of 4 for SO3 addition)
        self.assertEqual(
            candidates(pre, Chem.MolFromSmiles("CCC(=O)C")),
            ([], "not_only_SO3_added"),
        )
        # Sulfonate attached to sp2 (still unsaturated) carbon -> rejected as unsaturated_product_site
        post_unsat = Chem.MolFromSmiles("O=S(=O)([O-])C=CC(=O)C")
        _, status_unsat = candidates(pre, post_unsat)
        self.assertEqual(status_unsat, "unsaturated_product_site")

    def test_published_site_response_tables_and_fukui_conservation(self) -> None:
        mols = pd.read_csv(SITE_DIR / "molecules.csv")
        ranks = pd.read_csv(SITE_DIR / "site_ranks.csv")
        assoc = pd.read_csv(SITE_DIR / "associations.csv")
        ow = pd.read_csv(SITE_DIR / "ow_check.csv")

        # 94 unique aligned single-site probes (108 raw single-site rows before deduplication)
        self.assertEqual(len(mols), 94)
        self.assertEqual(mols["canonical"].nunique(), 94)
        self.assertEqual(len(ranks), 108)
        self.assertEqual(len(ow), 106)

        # OW Fukui f+ and f- integral conservation across all 106 wavefunctions
        for col in ("sum_plus", "sum_minus"):
            vals = ow[col].to_numpy(float)
            self.assertTrue(np.all((vals >= 0.9995) & (vals <= 1.0005)),
                            f"OW Fukui sum out of tolerance in {col}: [{vals.min()}, {vals.max()}]")

        # BH-FDR q-values must always be >= raw p-values, within [0, 1], and >= 0.05 (manuscript claim)
        for pcol, qcol in (("p_time_perm", "q_time"), ("p_fast_mw", "q_fast")):
            p_vals = assoc[pcol].to_numpy(float)
            q_vals = assoc[qcol].to_numpy(float)
            self.assertTrue(np.all(np.isfinite(p_vals)) and np.all(np.isfinite(q_vals)))
            self.assertTrue(np.all(q_vals + 1e-12 >= p_vals))
            self.assertTrue(np.all((q_vals >= 0.0) & (q_vals <= 1.0)))
            self.assertTrue(np.all(q_vals >= 0.05))

        # Verify published site-localization hits across 94 unique primary molecules (worst rank on ties/duplicates)
        prim = ranks[ranks["primary"]].groupby("canonical", as_index=False)[["rank_ow", "rank_lumo"]].max()
        self.assertEqual(len(prim), 94)
        self.assertEqual(int((prim["rank_ow"] <= 1).sum()), 60)
        self.assertEqual(int((prim["rank_ow"] <= 3).sum()), 91)
        self.assertEqual(int((prim["rank_lumo"] <= 1).sum()), 61)
        self.assertEqual(int((prim["rank_lumo"] <= 3).sum()), 90)


if __name__ == "__main__":
    unittest.main()
