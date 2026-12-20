"""BRICS probe generation and four-endpoint screening regression tests."""

from itertools import combinations_with_replacement
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from rdkit import Chem

from Pre_treatment import molecular_generator as gen
from Pre_treatment import screen_candidates as screen


class LibraryTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def generate(self, parents, *options):
        path = self.root / "input.csv"
        pd.DataFrame({"p": parents}).to_csv(path, index=False)
        args = gen.parser().parse_args([
            "--input", str(path), "--output-dir", str(self.root), "--limit", "0", *options,
        ])
        with patch.object(gen, "sa_scorer", return_value=None):
            summary = gen.generate(args)
        self.assertEqual(summary["error_examples"], [])
        return pd.read_csv(self.root / "candidates.csv"), summary

    def test_pair_coverage_and_seed(self):
        for n in range(10):
            order = list(gen.pairs(range(n), 12))
            self.assertEqual(order, list(gen.pairs(range(n), 12)))
            self.assertEqual(sorted(tuple(sorted(p)) for p in order),
                             list(combinations_with_replacement(range(n), 2)))

    def test_inputs_parent_exclusion_and_limit(self):
        parents = ["Oc1ccc(/C=C/c2ccccc2)cc1", "Clc1ccc(C=Cc2ccc(F)cc2)cc1",
                   "Oc1ccc(/C=C/c2ccccc2)cc1.[Cl-]", "bad_smiles", None,
                   "[7*]=Cc1ccccc1", "CC.CC", "[CH3]", "O"]
        data, summary = self.generate(parents, "--stereo", "both")
        self.assertEqual(summary["unique_parent_connectivities"], 2)
        self.assertEqual(summary["unique_fragments"], 4)
        self.assertEqual(summary["rows_with_fragments"], 3)
        self.assertEqual(summary["counts"]["parent_pairs"], 2)
        self.assertEqual(summary["parent_status"]["dummy_or_radical"], 2)
        self.assertIn("1|3", pd.read_csv(self.root / "fragments.csv").native_rows.tolist())
        self.assertEqual(len(data), 16)
        self.assertTrue(data.smiles.is_unique and data.candidate_id.is_unique)
        self.assertFalse(data.smiles.str.contains(r"[*.]").any())
        self.assertEqual(set(data.bridge_stereo), {"E", "Z"})
        self.assertTrue(data.sa_score.isna().all())
        limited, info = self.generate(parents, "--stereo", "both", "--limit", "3")
        self.assertTrue(info["limit_reached"])
        pd.testing.assert_frame_equal(limited, data.head(3))

    def test_opposite_motifs_and_explicit_insertion(self):
        parents = ["CCOc1ccc(O)cc1", "CCOc1ccc(F)cc1"]
        with self.assertRaisesRegex(ValueError, "No products"):
            self.generate(parents)
        data, _ = self.generate(parents, "--cuts", "extended", "--pair-smarts", "Oc", "Fc",
                                "--require-smarts", "C=C", "--exclude-smarts", "Cl")
        self.assertEqual(data.smiles.tolist(), [
            Chem.MolToSmiles(Chem.MolFromSmiles("Oc1ccc(/C=C/c2ccc(F)cc2)cc1"))
        ])
        with self.assertRaisesRegex(ValueError, "No products"):
            self.generate(parents, "--cuts", "extended", "--pair-smarts", "Oc", "Fc",
                          "--exclude-smarts", "Fc")
        with self.assertRaisesRegex(ValueError, "No products"):
            self.generate(parents, "--cuts", "extended", "--max-mw", "100")

    def test_new_bond_requires_conjugation_on_both_sides(self):
        left = gen.Fragment.parse("A", "[7*]=Cc1ccc(/C=C/c2ccccc2)cc1")
        right = gen.Fragment.parse("B", "[7*]=CCC")
        self.assertIsNone(gen.assemble(left, right))

    def test_exported_bridge_indices_preserve_substituents_and_other_double_bonds(self):
        for left, right, expected in [
            ("[7*]=C(C#N)C#N", "[7*]=Cc1ccccc1", {"nonstereogenic"}),
            ("[7*]=C(C#N)c1ccccc1", "[7*]=Cc1ccc(F)cc1", {"E", "Z"}),
            ("[7*]=C/C=C/c1ccccc1", "[7*]=C/C=C\\c1ccc(F)cc1", {"E", "Z"}),
        ]:
            a, b = gen.Fragment.parse("A", left), gen.Fragment.parse("B", right)
            mol, idx = gen.assemble(a, b)
            labels = []
            for product, label in gen.stereoisomers(mol, idx, "both"):
                labels.append(label)
                smiles, i, j = gen.serialize(product, idx, label)
                reread = Chem.MolFromSmiles(smiles)
                bond = reread.GetBondBetweenAtoms(i, j)
                self.assertTrue(bond.GetIsConjugated())
                self.assertEqual(bond.GetBondType(), Chem.BondType.DOUBLE)
                pieces = Chem.FragmentOnBonds(reread, [bond.GetIdx()], dummyLabels=[(7, 7)])
                self.assertEqual(sorted(Chem.MolToSmiles(f) for f in Chem.GetMolFrags(pieces, asMols=True)),
                                 sorted([Chem.MolToSmiles(a.mol), Chem.MolToSmiles(b.mol)]))
            self.assertCountEqual(labels, expected)


class ScreeningTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "candidate_id": list("abcdefgh"),
            "emission_nm": [501, 500, 460, 459, 600, 600, 600, 510],
            "response_time_s": [59, 30, 30, 30, 60, 30, 30, 59],
            "response_mode": ["Ratiometric "] * 6 + ["turn-on", "ratiometric"],
            "active_site_probability": [0.8] * 5 + [0.79, 0.9, 0.8],
            "sa_score": [3.1] * 7 + [2.1],
        }).set_index("candidate_id")

    def test_strict_thresholds_review_band_and_ranking(self):
        result = screen.rank(self.df)
        self.assertEqual(result.candidate_id.tolist()[:2], ["h", "a"])
        self.assertEqual(result.set_index("candidate_id").tier.sort_index().tolist(), [
            "priority", "review", "review", "below_band",
            "failed_other_criteria", "failed_other_criteria", "failed_other_criteria", "priority",
        ])
        self.assertEqual(screen.rank(self.df, mae_nm=35.9).set_index("candidate_id").tier["c"],
                         "below_band")

    def test_refuse_bad_predictions(self):
        for col, value in [("active_site_probability", 1.1), ("emission_nm", float("inf")),
                           ("response_time_s", -1), ("response_mode", " ")]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                screen.rank(self.df.assign(**{col: value}))

    def test_combined_and_four_separate_outputs_match_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            library = self.df[["sa_score"]].assign(smiles="C")
            library.to_csv(base / "library.csv")
            preds = self.df[screen.PREDICTIONS].iloc[::-1]
            preds.to_csv(base / "combined.csv")
            options = ["--library", str(base / "library.csv"), "--output-dir", tmp]
            combined = screen.parser().parse_args(options + ["--predictions", str(base / "combined.csv")])
            self.assertEqual(screen.screen(combined)["priority"], 2)
            expected = (base / "ranked.csv").read_bytes()
            split = []
            for key, field, name in zip(["emission", "time", "mode", "site"], screen.PREDICTIONS,
                                        ["predicted", "predicted", "predicted_label", "prob_class_0"]):
                path = base / f"{key}.csv"
                preds[[field]].rename(columns={field: name}).to_csv(path)
                split.extend(["--" + key, str(path)])
            with self.assertRaisesRegex(ValueError, "site-col"):
                screen.screen(screen.parser().parse_args(options + split))
            screen.screen(screen.parser().parse_args(options + split + ["--site-col", "prob_class_0"]))
            self.assertEqual(expected, (base / "ranked.csv").read_bytes())
            for bad in [preds.iloc[1:], pd.concat([preds, preds]), preds.assign(smiles="N")]:
                bad.to_csv(base / "combined.csv")
                with self.assertRaises(ValueError):
                    screen.screen(combined)


if __name__ == "__main__":
    unittest.main()
