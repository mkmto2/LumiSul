"""Check the release guide, virtual library and published predictions."""
import json
from pathlib import Path
import re
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "runs" / "virtual_library_focused"
PREDICTIONS = ROOT / "runs" / "virtual_library_focused_predictions"


class TestReleaseTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = pd.read_csv(PREDICTIONS / "predictions_all.csv").set_index(
            "candidate_id", verify_integrity=True
        )
        cls.meta = json.loads((PREDICTIONS / "summary.json").read_bytes())

    def test_release_guide_links(self):
        guide = (ROOT / "RELEASE_DATA.md").read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", guide):
            path = target.split("#", 1)[0]
            if path and "://" not in path:
                with self.subTest(path=path):
                    self.assertTrue((ROOT / path).exists(), f"Missing release file: {path}")

    def test_library_and_supplied_candidate(self):
        library = pd.read_csv(LIBRARY / "candidates.csv").set_index(
            "candidate_id", verify_integrity=True
        )
        summary = json.loads((LIBRARY / "summary.json").read_bytes())
        self.assertEqual(len(library), summary["candidates"])
        self.assertEqual(len(self.full), self.meta["n_candidates"])
        self.assertEqual(len(self.full), len(library) + 1)
        generated = self.full[self.full["source"] == "virtual_library_focused"]
        pd.testing.assert_series_equal(generated["smiles"].sort_index(), library["smiles"].sort_index())
        supplied = self.full[self.full["source"] == "user"]
        self.assertEqual(list(supplied.index), ["USER-001"])
        self.assertTrue(pd.notna(supplied.at["USER-001", "smiles"]))

    def test_optical_coverage_and_shifts(self):
        rules = self.full["post_rule"]
        self.assertEqual(rules.value_counts().to_dict(), self.meta["post_rule_counts"])
        ambiguous = rules.eq("ambiguous_beta")
        for endpoint in ("abs", "em"):
            with self.subTest(endpoint=endpoint):
                pre = self.full[f"pre_{endpoint}_pred_nm"]
                post = self.full[f"post_{endpoint}_pred_nm"]
                for side, values in (("pre", pre), ("post", post)):
                    model = self.meta["models"][f"{side}_{endpoint}"]
                    self.assertEqual(values.count(), model["n_predicted"])
                self.assertTrue(pre.notna().all())
                self.assertTrue(post.isna().equals(ambiguous))
                np.testing.assert_allclose(
                    self.full[f"{endpoint}_shift_pred_nm"], post - pre,
                    rtol=0, atol=1e-8, equal_nan=True,
                )

    def test_response_ranks(self):
        for case in ("original", "shorter"):
            with self.subTest(case=case):
                scores = self.full[f"resp_{case}_score"]
                self.assertTrue(scores.notna().all())
                expected = scores.rank(ascending=False, method="min")
                np.testing.assert_array_equal(self.full[f"resp_{case}_rank"], expected)
