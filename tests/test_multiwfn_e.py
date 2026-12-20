"""E/EE source selection, leakage guards, cache isolation and local features."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from lumisul_training.quantum.e_inputs import discover_e_files, source_cache
from lumisul_training.quantum.multiwfn import (
    _enrich_graph_files_for_molecule, extract_multiwfn_for_dataset, resolve_qc_id_mapping,
)


class TestEInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.qc = self.root / "fchk"
        self.qc.mkdir()
        self.work = self.root / "multiwfn_work_E"

    def test_only_e_inputs_and_matching_logs(self):
        (self.work / "formchk").mkdir(parents=True)
        (self.work / "formchk/25E.fch").touch()
        (self.qc / "SP_TZVP").mkdir()
        for name in ("4e.fch", "4E.LOG", "25E.LOG", "64E.fch", "64E.LOG", "64E2.fch",
                     "SP_TZVP/64EE.fchk", "11.fch", "11.log", "12E.LOG"):
            (self.qc / name).touch()
        found = discover_e_files(self.qc, self.work)
        self.assertEqual(set(found), {"4", "25", "64", "64_alt"})
        self.assertEqual(found["4"]["fchk"].name, "4e.fch")
        self.assertEqual(found["25"]["log"].name, "25E.LOG")
        self.assertEqual(found["64"]["fchk"].name, "64EE.fchk")
        self.assertNotIn("log", found["64"])
        self.assertEqual(found["64_alt"]["log"].name, "64E.LOG")

    def test_changed_inputs_never_reuse_old_logs(self):
        source = self.qc / "4E.fch"
        source.write_bytes(b"one")
        cache = self.work / "4"
        cache.mkdir(parents=True)
        (cache / "old.log").touch()
        first = source_cache(cache, source)
        self.assertNotEqual(first[0], cache)
        self.assertEqual(first, source_cache(cache, source))
        source.write_bytes(b"two")
        self.assertNotEqual(first[0], source_cache(cache, source)[0])

    def test_label_changes_do_not_reassign_duplicate_structures(self):
        data = pd.DataFrame({"SMILES": ["CO", "CO"], "Absorption": [375, 500]})
        path = self.root / "index.csv"
        data.to_csv(path, index=False)
        data["Absorption"] = [500, 375]
        self.assertEqual(resolve_qc_id_mapping(data, qc_index_csv=path)[1], ["2", "3"])

    def test_cm5_is_replaced_or_missing(self):
        src, dst = self.root, self.root / "enriched"
        pd.DataFrame({"atomic_num": [6], "cm5_charge": [99.0]}).to_csv(src / "1_nodes.csv", index=False)
        pd.DataFrame(columns=["source_atom_idx", "target_atom_idx"]).to_csv(src / "1_edges.csv", index=False)
        for payload in [None, {"atomic_nums": [6], "cm5_charges": {1: -0.2}}]:
            _enrich_graph_files_for_molecule("1", src, dst, ["cm5_charge"], [], payload)
            cm5 = pd.read_csv(dst / "1_nodes.csv").cm5_charge.iloc[0]
            if payload:
                self.assertAlmostEqual(cm5, -0.2)
            else:
                self.assertTrue(pd.isna(cm5))

    def test_nonstandard_job_is_retained_and_charge_conflict_archived(self):
        dataset = self.root / "dataset.csv"
        pd.DataFrame({"SMILES": ["C", "C", "C"], "qc_stale": [1, 1, 1]}).to_csv(dataset, index=False)
        for name, charge in (("1E", 0), ("2E", 1), ("3", 0), ("4E", 0)):
            (self.qc / (name + ".fch")).write_text(
                f"title\nFOpt RB3LYP 6-31G(d)\nCharge   I   {charge}\nMultiplicity I 1\n"
                "Atomic numbers  I   N=   1\n 6\nCurrent cartesian coordinates  R   N=  3\n 0 0 0\n"
                "SCF Energy   R   -40.123\n", encoding="utf-8"
            )
        output = self.root / "output.csv"
        info = extract_multiwfn_for_dataset(
            dataset, self.qc, output, tasks=["none"], skip_charge_mismatch=True, include_unmapped_e=True
        )
        result = pd.read_csv(output)
        self.assertNotIn("qc_stale", result.columns)
        self.assertEqual(result.qc_scf_energy_hartree.notna().tolist(), [True, False, False])
        audit = pd.read_csv(info["alignment_audit_csv"])
        self.assertEqual(audit.skipped_reason.tolist()[1:], ["charge_mismatch", "missing_E_wavefunction"])
        sources = pd.read_csv(info["source_exports"]["sources"])
        self.assertEqual(sources.qc_file.tolist(), ["1E.fch", "2E.fch", "4E.fch"])
        self.assertEqual(sources.qc_job_type.tolist(), ["FOpt"] * 3)
        self.assertTrue(sources.qc_scf_energy_hartree.notna().all())
