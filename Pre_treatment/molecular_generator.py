"""Generate a traceable library of conjugated probes from BRICS attachment sites."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import runpy
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, rdBase
from rdkit.Chem import BRICS, Descriptors, rdFingerprintGenerator, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from lumisul_training.data import read_tabular_file

FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
COLUMNS = [
    "candidate_id", "smiles", "fragment_a", "fragment_b",
    "bridge_atom_a", "bridge_atom_b", "bridge_stereo", "mol_wt", "formal_charge",
    "aromatic_rings", "sa_score", "nearest_parent_row", "max_parent_tanimoto",
]


def structure_key(mol):
    """Do not count a change of parent stereochemistry as a novel structure."""
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    return Chem.MolToSmiles(copy)


def read_parent(raw):
    if pd.isna(raw) or not str(raw).strip():
        return None, "missing"
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(str(raw).strip())
    if mol is None or not mol.GetNumAtoms():
        return None, "invalid_smiles"
    parts = Chem.GetMolFrags(mol, asMols=True)
    organic = [p for p in parts if any(a.GetAtomicNum() == 6 for a in p.GetAtoms())]
    if len(organic) != 1:
        return None, "multiple_organic_components" if organic else "no_carbon"
    mol = organic[0]
    for atom in mol.GetAtoms():
        if not atom.GetAtomicNum() or atom.GetNumRadicalElectrons():
            return None, "dummy_or_radical"
        atom.SetAtomMapNum(0)
    return mol, "stripped_counterion" if len(parts) > 1 else "ok"


def half_bridges(mol, cuts):
    """Make a single cut per copy. Each returned fragment has exactly one [7*]=C end."""
    for cut in BRICS.FindBRICSBonds(mol):
        native = cut[1] == ("7", "7")
        if not native and (cuts == "native" or not {"14", "16"}.intersection(cut[1])):
            continue
        broken = BRICS.BreakBRICSBonds(mol, [cut])
        for part in Chem.GetMolFrags(broken, asMols=True):
            dummy, = (a for a in part.GetAtoms() if not a.GetAtomicNum())
            if native:
                yield Chem.MolToSmiles(part), "native"
                continue
            # Optional extension at an aromatic C site from a BRICS single bond.
            # Replace its dummy with CH and add a terminal double-bond marker.
            anchor, = dummy.GetNeighbors()
            if (dummy.GetIsotope() not in (14, 16) or not anchor.GetIsAromatic()
                    or anchor.GetAtomicNum() != 6):
                continue
            rw = Chem.RWMol(part)
            idx = dummy.GetIdx()
            rw.ReplaceAtom(idx, Chem.Atom(6))
            marker = Chem.Atom(0)
            marker.SetIsotope(7)
            rw.AddBond(idx, rw.AddAtom(marker), Chem.BondType.DOUBLE)
            Chem.SanitizeMol(rw)
            yield Chem.MolToSmiles(rw), "inserted"


@dataclass
class Fragment:
    name: str
    mol: Chem.Mol
    dummy: int
    carbon: int

    @classmethod
    def parse(cls, name, smiles):
        mol = Chem.MolFromSmiles(smiles)
        marker, = (a for a in mol.GetAtoms() if not a.GetAtomicNum())
        carbon, = marker.GetNeighbors()
        if (marker.GetIsotope() != 7 or carbon.GetAtomicNum() != 6
                or marker.GetBonds()[0].GetBondType() != Chem.BondType.DOUBLE):
            raise ValueError(f"Expected a single [7*]=C end in {smiles}")
        return cls(name, mol, marker.GetIdx(), carbon.GetIdx())


def collect_fragments(series, cuts, output):
    parents, reference, keys = [], {}, set()
    sources = defaultdict(lambda: {"native": set(), "inserted": set()})
    for row, raw in enumerate(series, 1):
        mol, status = read_parent(raw)
        smiles = ""
        n_ends = 0
        if mol is not None:
            smiles = Chem.MolToSmiles(mol)
            key = structure_key(mol)
            if key not in keys:
                keys.add(key)
                reference[row] = FP.GetFingerprint(mol)
            for end, method in half_bridges(mol, cuts):
                sources[end][method].add(row)
                n_ends += 1
        parents.append((row, raw, status, smiles, n_ends))

    pd.DataFrame(parents, columns=[
        "row", "input_smiles", "status", "parent_smiles", "half_bridge_count"
    ]).to_csv(output / "parents.csv", index=False)
    fragments, rows = [], []
    for number, smiles in enumerate(sorted(sources), 1):
        f = Fragment.parse(f"F{number:05}", smiles)
        fragments.append(f)
        provenance = ["|".join(map(str, sorted(sources[smiles][kind])))
                      for kind in ("native", "inserted")]
        rows.append((f.name, smiles, *provenance, Chem.GetFormalCharge(f.mol),
                     rdMolDescriptors.CalcNumAromaticRings(f.mol)))
    pd.DataFrame(rows, columns=[
        "fragment_id", "half_smiles", "native_rows", "inserted_rows",
        "formal_charge", "aromatic_rings"
    ]).to_csv(output / "fragments.csv", index=False)
    counts = {
        "input_rows": len(series), "unique_parent_connectivities": len(keys),
        "parent_status": dict(Counter(p[2] for p in parents)),
        "rows_with_fragments": sum(p[4] > 0 for p in parents),
        "unique_fragments": len(fragments),
    }
    return fragments, keys, reference, counts


def pairs(fragments, seed):
    """Walk cyclic distances in shuffled order, covering each unordered pair once."""
    rng = random.Random(seed)
    order = list(fragments)
    rng.shuffle(order)
    n = len(order)
    distances = list(range(1, n // 2 + 1))
    rng.shuffle(distances)
    for step in distances:
        # At half a turn each pair would otherwise appear in both directions.
        for i in range(n // 2 if step * 2 == n else n):
            yield order[i], order[(i + step) % n]
    for f in order:
        yield f, f


def assemble(a, b):
    """Join the two existing bridge carbons and return the specific new bond index."""
    offset = a.mol.GetNumAtoms()
    rw = Chem.RWMol(Chem.CombineMols(a.mol, b.mol))
    rw.AddBond(a.carbon, offset + b.carbon, Chem.BondType.DOUBLE)
    rw.RemoveAtom(offset + b.dummy)
    rw.RemoveAtom(a.dummy)
    Chem.SanitizeMol(rw)
    # Both markers were terminal. The new bond is still the last bond.
    bridge = rw.GetBondWithIdx(rw.GetNumBonds() - 1)
    if (bridge.IsInRing() or not bridge.GetIsConjugated()
            or bridge.GetBondType() != Chem.BondType.DOUBLE):
        return None
    # Require a conjugated continuation on BOTH sides of this alkene.
    for end in (bridge.GetBeginAtom(), bridge.GetEndAtom()):
        if not any(bond.GetBondType() == Chem.BondType.SINGLE and bond.GetIsConjugated()
                   for bond in end.GetBonds()):
            return None
    if any(not a.GetAtomicNum() or a.GetNumRadicalElectrons() for a in rw.GetAtoms()):
        return None
    return rw, bridge.GetIdx()


def stereoisomers(mol, index, stereo):
    """Vary only the new alkene. Determine E/Z by CIP even on substituted ends."""
    potential = any(s.type == Chem.StereoType.Bond_Double and s.centeredOn == index
                    for s in Chem.FindPotentialStereo(mol))
    if not potential:
        yield mol, "nonstereogenic"
        return
    bond = mol.GetBondWithIdx(index)
    ends = (bond.GetBeginAtom(), bond.GetEndAtom())
    neighbors = [next(n.GetIdx() for n in end.GetNeighbors()
                      if n.GetIdx() != bond.GetOtherAtomIdx(end.GetIdx())) for end in ends]
    for relative in (Chem.BondStereo.STEREOTRANS, Chem.BondStereo.STEREOCIS):
        product = Chem.Mol(mol)
        bridge = product.GetBondWithIdx(index)
        bridge.SetStereoAtoms(*neighbors)
        bridge.SetStereo(relative)
        Chem.AssignCIPLabels(product, [], [index])
        if not bridge.HasProp("_CIPCode"):
            raise ValueError("Cannot assign bridge CIP label")
        label = bridge.GetProp("_CIPCode")
        if stereo in ("both", label):
            Chem.SetDoubleBondNeighborDirections(product)
            yield product, label
            if stereo != "both":
                return


def serialize(mol, index, label):
    """Report bridge atom indices in the exported SMILES, not the assembly order."""
    smiles = Chem.MolToSmiles(mol)
    order = list(mol.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    bridge = mol.GetBondWithIdx(index)
    i, j = order.index(bridge.GetBeginAtomIdx()), order.index(bridge.GetEndAtomIdx())
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None or "." in smiles or "*" in smiles:
        raise ValueError("Invalid product SMILES")
    check = parsed.GetBondBetweenAtoms(i, j)
    if check is None or check.GetBondType() != Chem.BondType.DOUBLE or not check.GetIsConjugated():
        raise ValueError("Lost bridge during serialization")
    if label != "nonstereogenic":
        Chem.AssignCIPLabels(parsed, [], [check.GetIdx()])
        if not check.HasProp("_CIPCode") or check.GetProp("_CIPCode") != label:
            raise ValueError("Lost bridge stereochemistry during serialization")
    return smiles, i, j


def sa_scorer():
    folder = Path(RDConfig.RDContribDir) / "SA_Score"
    if (folder / "sascorer.py").is_file() and (folder / "fpscores.pkl.gz").is_file():
        return runpy.run_path(str(folder / "sascorer.py"))["calculateScore"]
    return None


def query(text):
    pattern = Chem.MolFromSmarts(text)
    if not text or pattern is None:
        raise ValueError(f"Invalid SMARTS: {text!r}")
    return pattern


def generate(args):
    if (args.limit < 0 or args.max_abs_charge < 0
            or not math.isfinite(args.max_mw) or args.max_mw <= 0):
        raise ValueError("Use nonnegative limit/charge and a positive finite max-mw.")
    required = [query(q) for q in args.require_smarts]
    excluded = [query(q) for q in args.exclude_smarts]
    partners = [query(q) for q in args.pair_smarts]
    data = read_tabular_file(args.input)
    col = args.smiles_col or next(
        (c for c in ("Pre-binding SMILES", "smiles", "SMILES", "p") if c in data), None
    )
    if col not in data:
        raise ValueError(f"Select --smiles-col from {list(data.columns)}")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.input.resolve() in {(output / name).resolve() for name in
                                ("parents.csv", "fragments.csv", "candidates.csv", "summary.json")}:
        raise ValueError("Choose a different output directory to preserve the input file.")
    fragments, known, reference, summary = collect_fragments(data[col], args.cuts, output)
    if partners:
        left, right = [{f.name for f in fragments if f.mol.HasSubstructMatch(pattern)}
                       for pattern in partners]
    ref_rows, ref_fps = list(reference), list(reference.values())
    score = sa_scorer()
    summary.update({
        "settings": {**vars(args), "smiles_col": col}, "rdkit_version": rdBase.rdkitVersion,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "sa_score_available": score is not None,
        "possible_pairs": len(fragments) * (len(fragments) + 1) // 2,
    })
    seen, connectivities = set(), set()
    counts, examples = Counter(), []
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for a, b in pairs(fragments, args.seed):
            counts["tested_pairs"] += 1
            if partners and not ((a.name in left and b.name in right)
                                 or (b.name in left and a.name in right)):
                counts["partner_mismatch"] += 1
                continue
            try:
                assembled = assemble(a, b)
                if assembled is None:
                    counts["failed_bridge_check"] += 1
                    continue
                mol, index = assembled
                charge = Chem.GetFormalCharge(mol)
                rings = rdMolDescriptors.CalcNumAromaticRings(mol)
                mw = Descriptors.MolWt(mol)
                if not rings or mw > args.max_mw or abs(charge) > args.max_abs_charge:
                    counts["outside_structure_limits"] += 1
                    continue
                if (not all(mol.HasSubstructMatch(q) for q in required)
                        or any(mol.HasSubstructMatch(q) for q in excluded)):
                    counts["smarts_rejected"] += 1
                    continue
                connectivity = structure_key(mol)
                if connectivity in known:
                    counts["parent_pairs"] += 1
                    continue
                for product, label in stereoisomers(mol, index, args.stereo):
                    smiles, i, j = serialize(product, index, label)
                    if smiles in seen:
                        counts["duplicate_products"] += 1
                        continue
                    similarity = DataStructs.BulkTanimotoSimilarity(FP.GetFingerprint(product), ref_fps)
                    best = max(similarity)
                    with rdBase.BlockLogs():  # Older Contrib versions warn on every Morgan call.
                        sa = round(score(product), 4) if score else ""
                    candidate_id = "LS-" + hashlib.sha256(smiles.encode()).hexdigest()[:16]
                    writer.writerow([candidate_id, smiles, a.name, b.name, i, j, label,
                                     round(mw, 3), charge, rings, sa,
                                     ref_rows[similarity.index(best)], round(best, 5)])
                    seen.add(smiles)
                    connectivities.add(connectivity)
                    counts[label] += 1
                    if args.limit and len(seen) >= args.limit:
                        break
            except (ValueError, RuntimeError) as exc:
                counts["chemistry_errors"] += 1
                if len(examples) < 10:
                    examples.append({"fragments": [a.name, b.name], "message": str(exc)})
            if args.limit and len(seen) >= args.limit:
                break

    summary.update({
        "counts": dict(counts), "error_examples": examples, "candidates": len(seen),
        "unique_candidate_connectivities": len(connectivities),
        "limit_reached": bool(args.limit and len(seen) >= args.limit),
    })
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    if not seen:
        raise ValueError(f"No products. Inspect {output / 'summary.json'} and parents.csv. "
                         "Try --cuts extended or review your structure filters.")
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", type=Path, default=ROOT / "molecular_data" / "dataset_curated.csv",
                   help="Parent CSV or Excel file")
    p.add_argument("--smiles-col", help="Parent column, auto-detect Pre-binding SMILES/smiles/SMILES/p")
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "virtual_library",
                   help="Directory for the library, provenance and summary")
    p.add_argument("--cuts", choices=("native", "extended"), default="native",
                   help="Use BRICS 7=7 cuts, optionally also extend aromatic BRICS 14/16 ends")
    p.add_argument("--stereo", choices=("E", "Z", "both"), default="E",
                   help="New double bond geometry where stereogenic")
    p.add_argument("--limit", type=int, default=3000, help="Maximum unique products, 0 for exhaustive")
    p.add_argument("--seed", type=int, default=42, help="Reproducible fragment pairing order")
    p.add_argument("--max-mw", type=float, default=750, help="Maximum molecular weight (Da)")
    p.add_argument("--max-abs-charge", type=int, default=2, help="Maximum absolute net formal charge")
    p.add_argument("--pair-smarts", nargs=2, default=[], metavar=("A", "B"),
                   help="Require motifs A and B in opposite bridge halves, in either orientation")
    p.add_argument("--require-smarts", action="append", default=[], help="Required motif, repeat for AND")
    p.add_argument("--exclude-smarts", action="append", default=[], help="Excluded motif, repeat for OR")
    return p


if __name__ == "__main__":
    cli = parser()
    options = cli.parse_args()
    try:
        result = generate(options)
    except (OSError, ValueError) as error:
        cli.error(str(error))
    print(f"{result['unique_fragments']} fragments, {result['candidates']} candidates, "
          f"{result['counts'].get('chemistry_errors', 0)} chemistry errors. "
          f"See {options.output_dir}")
