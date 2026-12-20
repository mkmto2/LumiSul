"""Label-free predictions for runs/virtual_library_focused/candidates.csv.

Only models whose inputs can be derived from SMILES alone are applied:
  * pre-binding absorption / emission  (FP SMILES-only runs, input = candidate SMILES)
  * post-binding absorption / emission (FP SMILES-only runs, input = heuristic sulfite adduct)
  * fast-response ranking              (response_hybrid intercept_fp, original + shorter scenarios)

Models that need sTD-DFT / Multiwfn / ORCA descriptors or 3D graphs (delta / direct sTD-DFT runs,
D-MPNN runs, emission_dual classifiers, nested/fixed_mix response kernels) are NOT applied.

Run from the repository root:
    python runs/virtual_library_focused_predictions/run_predictions.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lumisul_training.inference import predict_from_run  # noqa: E402
from analysis.response_hybrid.model import predict as response_predict  # noqa: E402

OUT = Path(__file__).resolve().parent
LIB = ROOT / "runs" / "virtual_library_focused" / "candidates.csv"
PRE_DATA = ROOT / "molecular_data" / "dataset_multiwfn_E_curated_stddft_v2.csv"
POST_DATA = ROOT / "molecular_data" / "dataset_multiwfn_E_curated_stddft_post_v2.csv"

RUNS = {
    "pre_abs": ("fp-curated-smiles-only-scaffold-20261214-154100", "pre"),
    "pre_em": ("fp-pre-emission-smiles-only-molecule-20261218-165403", "pre"),
    "post_abs": ("fp-post-absorption-smiles-only-joint-20261216-144717", "post"),
    "post_em": ("fp-post-emission-smiles-only-joint-20261216-150928", "post"),
}

# User-supplied extra probes (bridge atoms auto-detected as the vinyl C=C next to the acceptor)
EXTRA = {
    "USER-001": "CC[N+]1=C(/C=C/C2=C(C=CC3=CC=C4)C5=C3C4=CC=C5C=C2)SC6=CC=CC=C61",
}
BRIDGE_SMARTS = ["[#6;a,$(C=C)]-[CH]=[CH]-[#6]=[N+]", "[#6;a]-[CH]=[CH]-[c]:[n+]",
                 "[#6;a]-[CH]=[C]-C#N", "[#6;a]-[CH]=[CH]-[#6]"]


def extra_rows() -> pd.DataFrame:
    from rdkit.Chem import Descriptors
    rows = []
    for cid, smi in EXTRA.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid extra SMILES {cid}: {smi}")
        can = Chem.MolToSmiles(mol)
        mol = Chem.MolFromSmiles(can)  # atom indices refer to the canonical SMILES
        hit = None
        for patt in BRIDGE_SMARTS:
            m = mol.GetSubstructMatches(Chem.MolFromSmarts(patt))
            if m:
                hit = m[0][1:3]
                break
        if hit is None:
            raise ValueError(f"No vinyl bridge found for {cid}")
        rows.append(dict(candidate_id=cid, smiles=can, bridge_atom_a=hit[0], bridge_atom_b=hit[1],
                         mol_wt=round(Descriptors.MolWt(mol), 3), formal_charge=Chem.GetFormalCharge(mol),
                         source="user"))
    return pd.DataFrame(rows)


# ───────────────────────── heuristic sulfite adduct ─────────────────────────
def _acceptor_atoms(mol: Chem.Mol) -> list[int]:
    idx: set[int] = set()
    for patt in ("[n+]", "[N+]=C", "C#N"):
        q = Chem.MolFromSmarts(patt)
        for m in mol.GetSubstructMatches(q):
            idx.add(m[0])
    # exclude nitro / azide N+ (no electrophilic C=N+)
    out = []
    for i in idx:
        a = mol.GetAtomWithIdx(i)
        if a.GetSymbol() == "N" and a.GetFormalCharge() == 1 and any(
            n.GetSymbol() == "O" and n.GetFormalCharge() == -1 for n in a.GetNeighbors()
        ):
            continue
        out.append(i)
    return out


def _alt_path(mol: Chem.RWMol, alpha: int, beta: int, max_len: int = 9):
    """Path alpha-X1=X2-...=N+ of alternating single/double bonds in a kekulized molecule."""
    best = None
    stack = [(alpha, [alpha], 1)]  # next bond needed: 1 = single, 2 = double
    while stack:
        cur, path, need = stack.pop()
        if len(path) > max_len:
            continue
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            j = nb.GetIdx()
            if j in path or j == beta:
                continue
            b = mol.GetBondBetweenAtoms(cur, j)
            order = b.GetBondTypeAsDouble()
            if order != need:
                continue
            new = path + [j]
            if need == 2 and nb.GetSymbol() == "N" and nb.GetFormalCharge() == 1:
                if best is None or len(new) < len(best):
                    best = new
                continue
            stack.append((j, new, 2 if need == 1 else 1))
    return best


def sulfite_adduct(smiles: str, a: int, b: int):
    """Add SO3- to the bridge carbon farther from the acceptor (Michael beta carbon).

    Iminium / pyridinium acceptors conjugated to the alpha carbon: 1,4-type adduct (neutral enamine),
    as in most curated post_can_smiles. Otherwise 1,2-addition across the bridge C=C.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "invalid", None
    acc = _acceptor_atoms(mol)
    if not acc:
        return None, "no_acceptor", None
    dm = Chem.GetDistanceMatrix(mol)
    da = min(dm[a][x] for x in acc)
    db = min(dm[b][x] for x in acc)
    if da == db:
        return None, "ambiguous_beta", None
    alpha, beta = (a, b) if da < db else (b, a)

    rw = Chem.RWMol(mol)
    Chem.Kekulize(rw, clearAromaticFlags=True)
    bond = rw.GetBondBetweenAtoms(alpha, beta)
    if bond is None or bond.GetBondTypeAsDouble() != 2:
        return None, "bridge_not_double", None
    path = _alt_path(rw, alpha, beta)
    mode = "1,2"
    bond.SetBondType(Chem.BondType.SINGLE)
    if path is not None:
        mode = "1,4-conj" if len(path) <= 3 else "1,n-conj"
        for i in range(len(path) - 1):
            bb = rw.GetBondBetweenAtoms(path[i], path[i + 1])
            bb.SetBondType(Chem.BondType.DOUBLE if i % 2 == 0 else Chem.BondType.SINGLE)
        rw.GetAtomWithIdx(path[-1]).SetFormalCharge(0)
    # attach sulfonate to beta carbon
    s = rw.AddAtom(Chem.Atom(16))
    o1, o2, o3 = (rw.AddAtom(Chem.Atom(8)) for _ in range(3))
    rw.AddBond(s, o1, Chem.BondType.DOUBLE)
    rw.AddBond(s, o2, Chem.BondType.DOUBLE)
    rw.AddBond(s, o3, Chem.BondType.SINGLE)
    rw.GetAtomWithIdx(o3).SetFormalCharge(-1)
    rw.AddBond(beta, s, Chem.BondType.SINGLE)
    for i in {alpha, beta, *(path or [])}:
        at = rw.GetAtomWithIdx(i)
        at.SetNoImplicit(False)
        at.SetNumExplicitHs(0)
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        out = Chem.MolToSmiles(m)
        if Chem.MolFromSmiles(out) is None:
            raise ValueError
    except Exception:
        return None, "sanitize_failed", None
    return out, mode, beta


# ───────────────────────── applicability domain ─────────────────────────
def _fps(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(str(s)) if isinstance(s, str) else None
        out.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None)
    return out


def max_sim(query, reference):
    ref = [f for f in _fps(reference) if f is not None]
    res = []
    for f in _fps(query):
        res.append(np.nan if f is None else max(DataStructs.BulkTanimotoSimilarity(f, ref)))
    return np.round(res, 4)


def oof_mae(run: str):
    ev = json.loads((ROOT / "runs" / run / "evaluation.json").read_text(encoding="utf-8"))
    oof = ev["summary"][ev.get("primary_candidate", "nested_best")]["overall_oof"]
    return round(oof["mae"], 2), round(oof["r2"], 4)


def main():
    lib = pd.read_csv(LIB).assign(source="virtual_library_focused")
    lib = pd.concat([lib, extra_rows()], ignore_index=True)
    print("candidates:", len(lib), flush=True)

    # 1) heuristic post-binding SMILES
    adducts = [sulfite_adduct(s, int(a), int(b)) for s, a, b in
               zip(lib.smiles, lib.bridge_atom_a, lib.bridge_atom_b)]
    lib["post_smiles"] = [x[0] for x in adducts]
    lib["post_rule"] = [x[1] for x in adducts]
    lib["sulfite_site_atom"] = [x[2] for x in adducts]
    print(lib.post_rule.value_counts().to_dict(), flush=True)

    work = OUT / "_inputs.csv"
    lib[["candidate_id", "smiles", "post_smiles"]].to_csv(work, index=False)

    res = lib[["candidate_id", "source", "smiles", "post_smiles", "post_rule", "sulfite_site_atom",
               "mol_wt", "formal_charge", "sa_score", "max_parent_tanimoto"]].copy()
    model_info = {}

    # 2) optical regressions
    for name, (run, side) in RUNS.items():
        col = "smiles" if side == "pre" else "post_smiles"
        df, _ = predict_from_run(ROOT / "runs" / run, input_path=work, smiles_col=col, device="cpu")
        pred = df.set_index("candidate_id")["predicted"]
        res[f"{name}_pred_nm"] = res.candidate_id.map(pred).round(1)
        mae, r2 = oof_mae(run)
        model_info[name] = dict(run=run, input=col, n_predicted=int(pred.notna().sum()),
                                oof_mae_nm=mae, oof_r2=r2)
        print(name, "done", int(pred.notna().sum()), flush=True)

    # 3) applicability domain vs. each training set
    pre_train = pd.read_csv(PRE_DATA, usecols=["Pre-binding SMILES"])["Pre-binding SMILES"].dropna()
    post_train = pd.read_csv(POST_DATA, usecols=["post_can_smiles"])["post_can_smiles"].dropna()
    res["max_tanimoto_pre_train"] = max_sim(res.smiles, pre_train)
    res["max_tanimoto_post_train"] = max_sim(res.post_smiles, post_train)

    # 4) fast-response ranking (Pre-binding SMILES only)
    rin = OUT / "_resp_inputs.csv"
    pd.DataFrame({"graph_id": lib.candidate_id, "Pre-binding SMILES": lib.smiles}).to_csv(rin, index=False)
    for case in ("original", "shorter"):
        r = response_predict(rin, method="intercept_fp", case=case)
        r = r.assign(graph_id=r.graph_id.str.split("|")).explode("graph_id")
        res[f"resp_{case}_score"] = res.candidate_id.map(r.set_index("graph_id")["score"]).round(4)
        res[f"resp_{case}_rank"] = res[f"resp_{case}_score"].rank(ascending=False, method="min").astype(int)
        res[f"resp_{case}_in_training"] = res.candidate_id.map(r.set_index("graph_id")["in_training"])
        model_info[f"resp_{case}"] = dict(model=f"analysis/response_hybrid/models/{case}_intercept_fp.npz",
                                          higher_score="predicted faster (<=60 s)")
        print("response", case, "done", flush=True)

    # 5) derived columns
    res["abs_shift_pred_nm"] = (res.post_abs_pred_nm - res.pre_abs_pred_nm).round(1)
    res["em_shift_pred_nm"] = (res.post_em_pred_nm - res.pre_em_pred_nm).round(1)
    res = res.sort_values("resp_original_rank").reset_index(drop=True)
    res.to_csv(OUT / "predictions_all.csv", index=False, encoding="utf-8-sig")
    res[res.source == "user"].to_csv(OUT / "predictions_user.csv", index=False, encoding="utf-8-sig")

    summary = dict(
        library=str(LIB.relative_to(ROOT)), n_candidates=len(res),
        post_rule_counts=lib.post_rule.value_counts().to_dict(), models=model_info,
        prediction_stats={c: res[c].describe().round(2).to_dict() for c in res.columns
                          if c.endswith("_pred_nm") or c.endswith("shift_pred_nm")},
        not_applied="sTD-DFT delta/direct FP runs, D-MPNN runs, emission_dual (needs QC descriptors + "
                    "Multiwfn graphs), response nested_mix/fixed_mix/gated (need ORCA QC10)",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    work.unlink(missing_ok=True)
    rin.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
