"""Batch ORCA 6.1.1 sTD-DFT + rule-based pH 7.4 microspecies pipeline for Post-binding adducts.

Integrity & reproducibility guarantees (mirrors run_orca_stddft_all.py & run_orca_stddft_microspecies.py):
1. Physiological sulfonic-acid ionization (-SO3H -> -SO3-, pKa ~ -1) applied deterministically
   to Post-binding SMILES prior to 3D conformer generation so every sulfite adduct represents
   its true aqueous pH 7.4 sulfonate state.
2. Deduplicates by canonical deprotonated Post-binding SMILES (128 unique parents -> 134 rows).
3. Multi-conformer RDKit ETKDGv3 + MMFF94/UFF + GFN2-xTB ALPB(water) optimization with BOTH
   exact heavy-atom bond-pair set verification AND exact per-heavy-atom hydrogen-count
   verification (blocks cyclization, bond cleavage, or spurious proton transfer; records truthful
   xtb_ok / xtb_status).
4. Identical ORCA 6.1.1 sTD-DFT level (CAM-B3LYP/def2-SVP RIJCOSX DEFGRID1 NormalSCF CPCM(Water),
   mode sTDDFT, ethresh 7.0, pthresh 1e-4) with cryptographic SHA-256 cache_manifest.json.
5. Rule-based pH 7.4 microspecies for all unique Post-binding Ar-OH (17), -COOH (8), and dual
   Ar-OH+COOH (2) adducts (27 microspecies jobs), reusing the verified PhOH/PhO- isodesmic
   reference from molecular_data/orca_stddft_microspecies/.
6. Exports non-destructively to molecular_data/dataset_multiwfn_E_curated_stddft_post_v2.csv
   (leaving Pre-binding v2 files & directories 100% untouched).

Run from repo root:
    python -m analysis.dmpnn_E_review.run_orca_stddft_post [--smoke 2] [--workers 10]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from analysis.dmpnn_E_review.run_orca_stddft_all import (
    HC_EV_NM,
    MAXCORE_MB,
    MAX_WORKERS,
    ORCA_EXE,
    ORCA_METHOD_LINE,
    ORCA_TDDFT_BLOCK,
    ROOT,
    TIMEOUT_SEC,
    XTB_EXE,
    _clean_env,
    _cleanup_orca_scratch,
    _coords_close,
    _format_xyz_block,
    _publish_verified_xtb_output,
    _read_xyz_file,
    _run_xtb_in_tempdir,
    _xtb_cache_is_valid,
    build_input_manifest,
    canonicalize_orca_coords,
    check_explicit_ez_stereo,
    parse_echoed_orca_input,
    parse_orca_output,
    save_cache_manifest,
    verify_and_load_cache,
)
from analysis.dmpnn_E_review.run_orca_stddft_microspecies import (
    AROH_RULE_THRESHOLD_EV,
    AROH_SMARTS,
    COOH_SMARTS,
    HARTREE_TO_EV,
    WORK_V2 as PRE_WORK_MICRO,
    check_heavy_topology_detail,
    deprotonate_coords,
)
from lumisul_training.splits import build_nested_cv_plan

MOL_DIR = ROOT / "molecular_data"
IN_DATASET = MOL_DIR / "dataset_multiwfn_E_curated_stddft_v2.csv"
POST_WORK = MOL_DIR / "orca_stddft_post_work"
POST_MICRO = MOL_DIR / "orca_stddft_post_microspecies"
OUT_DATASET = MOL_DIR / "dataset_multiwfn_E_curated_stddft_post_v2.csv"
OUT_PARENT_SUMMARY = POST_WORK / "post_orca_stddft_summary.csv"
OUT_MICRO_SUMMARY = POST_MICRO / "post_microspecies_summary.csv"

SO3H_SMARTS = Chem.MolFromSmarts("[S;X4](=O)(=O)[OX2H1]")


def deprotonate_sulfonic_acids(smi: str) -> tuple[str, int]:
    """Convert all -SO3H groups (pKa ~ -1) to -SO3- for physiological pH 7.4 adducts."""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        raise ValueError(f"Invalid Post-binding SMILES: {smi}")
    rw = Chem.RWMol(mol)
    for match in mol.GetSubstructMatches(SO3H_SMARTS):
        o_idx = match[3]
        atom = rw.GetAtomWithIdx(o_idx)
        atom.SetFormalCharge(-1)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out, canonical=True), int(Chem.GetFormalCharge(out))


def check_full_topology_with_h(
    coords: list[tuple[str, float, float, float]],
    smi: str,
    *,
    remove_aroh: bool = False,
    remove_cooh: bool = False,
    check_ez: bool = True,
) -> tuple[bool, str]:
    """Verify exact heavy-atom bond pairs, per-heavy-atom H counts, and explicit E/Z stereochemistry."""
    ok_heavy, added, missing, n3d, nrd = check_heavy_topology_detail(coords, smi)
    if not ok_heavy:
        return False, f"heavy_mismatch(hb3d={n3d},hbrd={nrd},added={added},missing={missing})"
    mol = Chem.MolFromSmiles(smi)
    heavy_xyz = np.array([[x, y, z] for e, x, y, z in coords if e != "H"], dtype=float)
    h_xyz = np.array([[x, y, z] for e, x, y, z in coords if e == "H"], dtype=float)
    want = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=int)
    if remove_aroh:
        for match in mol.GetSubstructMatches(AROH_SMARTS):
            want[match[0]] -= 1
    if remove_cooh:
        for match in mol.GetSubstructMatches(COOH_SMARTS):
            want[match[2]] -= 1
    if len(h_xyz) != int(want.sum()):
        return False, f"h_count_mismatch(got={len(h_xyz)},want={int(want.sum())})"
    if len(h_xyz) > 0:
        hd = cdist(h_xyz, heavy_xyz)
        max_h_dist = float(hd.min(axis=1).max())
        if max_h_dist > 1.45:
            return False, f"detached_H(max_d={max_h_dist:.3f}A)"
        actual = np.bincount(hd.argmin(axis=1), minlength=len(heavy_xyz))
        diffs = [
            f"{mol.GetAtomWithIdx(int(k)).GetSymbol()}{int(k)+1}({want[k]}->{actual[k]})"
            for k in np.where(actual != want)[0]
        ]
        if diffs:
            return False, "h_transfer(" + ",".join(diffs) + ")"
    if check_ez:
        ok_ez, ez_flags = check_explicit_ez_stereo(coords, smi)
        if not ok_ez:
            return False, "ez_mismatch(" + ",".join(ez_flags) + ")"
    return True, "ok"


def generate_post_conformer_rdkit(smi: str, seed: int = 2026, n_confs: int = 20) -> list[tuple[str, float, float, float]]:
    """Generate lowest-energy topology- and E/Z-verified 3D conformer via ETKDGv3 + MMFF94/UFF."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        params.maxIterations = 1000
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(10, n_confs), params=params))
    if not cids:
        raise RuntimeError(f"RDKit failed to embed 3D conformer for {smi}")

    best_coords: list[tuple[str, float, float, float]] | None = None
    best_rank: tuple[int, float] = (2, float("inf"))
    last_reason = "no_forcefield_converged"
    for cid in cids:
        converged = False
        e = float("inf")
        try:
            props = AllChem.MMFFGetMoleculeProperties(mol)
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid) if props is not None else None
            if ff is not None:
                rc = ff.Minimize(maxIts=500)
                if rc >= 0:
                    e = float(ff.CalcEnergy())
                    converged = (rc == 0)
            else:
                raise ValueError("MMFF unavailable")
        except Exception:
            try:
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
                if ff is not None:
                    rc = ff.Minimize(maxIts=500)
                    if rc >= 0:
                        e = float(ff.CalcEnergy())
                        converged = (rc == 0)
            except Exception:
                continue
        if not np.isfinite(e):
            continue
        conf = mol.GetConformer(cid)
        coords = [
            (
                mol.GetAtomWithIdx(idx).GetSymbol(),
                float(conf.GetAtomPosition(idx).x),
                float(conf.GetAtomPosition(idx).y),
                float(conf.GetAtomPosition(idx).z),
            )
            for idx in range(mol.GetNumAtoms())
        ]
        ok, reason = check_full_topology_with_h(coords, smi)
        if not ok:
            last_reason = reason
            continue
        rank = (0 if converged else 1, e)
        if rank < best_rank:
            best_rank = rank
            best_coords = coords
    if best_coords is None:
        raise RuntimeError(f"No topology/E-Z-valid RDKit conformer for {smi}: {last_reason}")
    return canonicalize_orca_coords(best_coords)


def run_xtb_opt_post(
    tag: str,
    charge: int,
    coords: list[tuple[str, float, float, float]],
    smi: str,
    job_dir: Path,
    *,
    remove_aroh: bool = False,
    remove_cooh: bool = False,
) -> tuple[list[tuple[str, float, float, float]], bool, str]:
    xtb_dir = job_dir / "xtb_opt"
    xtb_dir.mkdir(parents=True, exist_ok=True)

    cached = _xtb_cache_is_valid(xtb_dir, coords, charge, smi)
    if cached is not None:
        ok, _ = check_full_topology_with_h(cached, smi, remove_aroh=remove_aroh, remove_cooh=remove_cooh)
        if len(cached) == len(coords) and ok:
            return cached, True, "xtb_optimized"

    cand, status = _run_xtb_in_tempdir(tag=str(tag), charge=charge, coords=coords, smi=smi, xtb_dir=xtb_dir)
    if cand is None:
        return coords, False, status

    ok, reason = check_full_topology_with_h(cand, smi, remove_aroh=remove_aroh, remove_cooh=remove_cooh)
    if len(cand) == len(coords) and ok:
        _publish_verified_xtb_output(
            xtb_dir=xtb_dir, coords_in=coords, coords_opt=cand, charge=charge, smi=smi, tag=str(tag)
        )
        return canonicalize_orca_coords(cand), True, "xtb_optimized"

    (xtb_dir / "xtbopt_rejected.xyz").write_text(
        f"{len(cand)}\n{tag} q={charge} rejected\n{_format_xyz_block(cand)}\n",
        encoding="utf-8",
    )
    (xtb_dir / "topo_rejected.txt").write_text(f"Rejected xtbopt: {reason}\n", encoding="utf-8")
    return coords, False, "fallback_mmff_topo_rejected"


def run_single_post_orca(job: dict[str, Any]) -> dict[str, Any]:
    tag = job["tag"]
    charge = int(job["charge"])
    smi = str(job["smi"])
    can = str(job["can"])
    kind = str(job["kind"])
    work_root: Path = job["work_root"]
    remove_aroh = bool(job.get("remove_aroh", False))
    remove_cooh = bool(job.get("remove_cooh", False))
    job_dir = work_root / tag
    job_dir.mkdir(parents=True, exist_ok=True)

    coords = job.get("coords")
    if coords is None:
        coords = generate_post_conformer_rdkit(smi, seed=2026 + int(job["rep_row"]))
        job["natoms"] = len(coords)

    manifest = build_input_manifest(
        can_smiles=can,
        species_kind=kind,
        charge=charge,
        multiplicity=1,
        coords=coords,
        xtb_requested=True,
    )

    cached = verify_and_load_cache(job_dir, manifest, coords)
    if cached is not None:
        feats, xtb_ok, xtb_status = cached
        echoed = parse_echoed_orca_input((job_dir / "job.out").read_text(encoding="utf-8", errors="ignore"))
        final_coords = echoed[3] if echoed is not None else coords
        return {
            **job,
            "natoms": len(final_coords),
            "final_coords": final_coords,
            "status": "cached",
            "elapsed_s": 0.0,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": True,
            "feats": feats,
        }

    final_coords, xtb_ok, xtb_status = run_xtb_opt_post(
        tag, charge, coords, smi, job_dir, remove_aroh=remove_aroh, remove_cooh=remove_cooh
    )
    ok_topo, reason = check_full_topology_with_h(
        final_coords, smi, remove_aroh=remove_aroh, remove_cooh=remove_cooh
    )
    if not ok_topo:
        return {
            **job,
            "natoms": len(final_coords),
            "final_coords": final_coords,
            "status": f"blocked_topology:{reason}",
            "elapsed_s": 0.0,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": False,
            "feats": {},
        }

    inp_path = job_dir / "job.inp"
    out_path = job_dir / "job.out"
    inp_path.write_text(
        f"""{ORCA_METHOD_LINE}
%maxcore {MAXCORE_MB}
{ORCA_TDDFT_BLOCK}
* xyz {charge} 1
{_format_xyz_block(final_coords)}
*
""",
        encoding="utf-8",
    )

    t0 = time.time()
    try:
        proc = subprocess.run(
            [ORCA_EXE, str(inp_path)],
            cwd=str(job_dir),
            capture_output=True,
            text=True,
            timeout=max(2400, TIMEOUT_SEC),
            env=_clean_env(),
        )
        dt = time.time() - t0
        full_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        out_path.write_text(full_txt, encoding="utf-8")
        ok = (
            "ORCA TERMINATED NORMALLY" in full_txt
            and "SCF CONVERGED AFTER" in full_txt
            and "ORCA sTD-DFT CALCULATION" in full_txt
        )
        feats = parse_orca_output(full_txt) if ok else {}
        if ok and feats:
            save_cache_manifest(
                job_dir=job_dir,
                manifest=manifest,
                final_coords=final_coords,
                xtb_ok=xtb_ok,
                xtb_status=xtb_status,
                orca_out_text=full_txt,
            )
            _cleanup_orca_scratch(job_dir)
            return {
                **job,
                "natoms": len(final_coords),
                "final_coords": final_coords,
                "status": "ok",
                "elapsed_s": dt,
                "xtb_ok": xtb_ok,
                "xtb_status": xtb_status,
                "topo_ok": True,
                "feats": feats,
            }
        return {
            **job,
            "natoms": len(final_coords),
            "final_coords": final_coords,
            "status": f"failed_rc_{proc.returncode}",
            "elapsed_s": dt,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": True,
            "feats": {},
        }
    except Exception as exc:
        dt = time.time() - t0
        return {
            **job,
            "natoms": len(final_coords),
            "final_coords": final_coords,
            "status": f"error:{exc}",
            "elapsed_s": dt,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": True,
            "feats": {},
        }


def _load_isodesmic_phenol_ref() -> float:
    phoh_txt = (PRE_WORK_MICRO / "ref_phoh" / "job.out").read_text(encoding="utf-8", errors="ignore")
    phom_txt = (PRE_WORK_MICRO / "ref_phom" / "job.out").read_text(encoding="utf-8", errors="ignore")
    e_phoh = parse_orca_output(phoh_txt)["orca_qc_scf_energy_hartree"]
    e_phom = parse_orca_output(phom_txt)["orca_qc_scf_energy_hartree"]
    dE = (e_phom - e_phoh) * HARTREE_TO_EV
    print(f"Reused verified PhOH/PhO- reference: E(PhOH)={e_phoh:.6f} Ha, E(PhO-)={e_phom:.6f} Ha, dE={dE:.4f} eV", flush=True)
    return dE


def compute_joint_mol_groups(
    df: pd.DataFrame,
    pre_col: str = "Pre-binding SMILES",
    post_col: str = "post_can_smiles",
) -> list[int]:
    """Compute connected-component molecule group IDs isolating BOTH Pre- and Post-binding identities.

    Every component is labeled by its smallest 1-based data row number (matching review proposed_folds.csv).
    """
    pre_keys = pd.Series(
        [Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), canonical=True) for s in df[pre_col]],
        index=range(1, len(df) + 1),
    )
    post_keys = pd.Series(
        [Chem.MolToSmiles(Chem.MolFromSmiles(str(s)), canonical=True) for s in df[post_col]],
        index=range(1, len(df) + 1),
    )
    labels = pd.Series(range(1, len(df) + 1), index=range(1, len(df) + 1), dtype=int)
    while True:
        prev = labels.copy()
        labels = labels.groupby(pre_keys).transform("min")
        labels = labels.groupby(post_keys).transform("min")
        if prev.equals(labels):
            break
    return [int(v) for v in labels.tolist()]


def _run_1d_oof_diagnostic(df_sub: pd.DataFrame, target_col: str, feature_cols: list[str]) -> None:
    sub = df_sub.dropna(subset=[target_col]).reset_index(drop=True)
    y_nm = pd.to_numeric(sub[target_col]).to_numpy(float)
    y_ev = HC_EV_NM / y_nm
    group_col = "joint_mol_group" if "joint_mol_group" in sub.columns else "post_can_smiles"
    groups = sub[group_col].astype(str).to_numpy()
    plan = build_nested_cv_plan(
        y_nm,
        groups=groups,
        task="regression",
        outer_folds=10,
        inner_folds=5,
        seed=42,
        grouped=True,
        stratify_regression=True,
    )
    print(f"\n=== 1D OOF PHYSICS CALIBRATION ({target_col}, n={len(sub)}, {group_col} unique={sub[group_col].nunique()}) ===", flush=True)
    for col in feature_cols:
        x_nm = pd.to_numeric(sub[col]).to_numpy(float)
        x_ev = HC_EV_NM / x_nm
        oof_nm = np.zeros_like(y_nm)
        for fold in plan:
            tr, te = fold.outer_train_idx, fold.outer_test_idx
            a, b = np.polyfit(x_ev[tr], y_ev[tr], 1)
            pred_ev = np.clip(a * x_ev[te] + b, 0.5, 10.0)
            oof_nm[te] = HC_EV_NM / pred_ev
        r2 = r2_score(y_nm, oof_nm)
        mae = mean_absolute_error(y_nm, oof_nm)
        rmse = root_mean_squared_error(y_nm, oof_nm)
        r = float(np.corrcoef(y_nm, oof_nm)[0, 1])
        print(f"  {col:34s} | R²={r2:+.4f} | MAE={mae:5.2f} nm | RMSE={rmse:5.2f} nm | r={r:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="Run only first N unique molecules as a smoke test (skip CSV export).")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Concurrent ORCA workers.")
    args = parser.parse_args()

    POST_WORK.mkdir(parents=True, exist_ok=True)
    POST_MICRO.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_DATASET)
    assert len(df) == 134

    # Step 1: Canonicalize Post-binding SMILES with physiological -SO3H -> -SO3- deprotonation
    row_cans: list[str] = []
    row_qs: list[int] = []
    unique_map: dict[str, dict[str, Any]] = {}
    for idx in range(len(df)):
        row_1b = idx + 1
        can, q = deprotonate_sulfonic_acids(df.at[idx, "Post-binding SMILES"])
        row_cans.append(can)
        row_qs.append(q)
        if can not in unique_map:
            mol = Chem.MolFromSmiles(can)
            unique_map[can] = {
                "rep_row": row_1b,
                "all_rows": [row_1b],
                "can": can,
                "smi": can,
                "charge": q,
                "natoms_heavy": mol.GetNumHeavyAtoms(),
                "has_aroh": bool(mol.HasSubstructMatch(AROH_SMARTS)),
                "has_cooh": bool(mol.HasSubstructMatch(COOH_SMARTS)),
            }
        else:
            unique_map[can]["all_rows"].append(row_1b)

    parent_jobs: list[dict[str, Any]] = []
    for can, info in unique_map.items():
        parent_jobs.append({
            "tag": f"post_mol_{info['rep_row']:03d}",
            "kind": "post_parent",
            "rep_row": info["rep_row"],
            "all_rows": ",".join(map(str, info["all_rows"])),
            "can": can,
            "smi": can,
            "charge": info["charge"],
            "natoms": info["natoms_heavy"],
            "work_root": POST_WORK,
            "remove_aroh": False,
            "remove_cooh": False,
            "has_aroh": info["has_aroh"],
            "has_cooh": info["has_cooh"],
        })

    if args.smoke > 0:
        parent_jobs = parent_jobs[: args.smoke]
    else:
        parent_jobs.sort(key=lambda j: j["natoms"], reverse=True)

    print(
        f"=== POST-BINDING ORCA 6.1.1 sTD-DFT PARENTS | {len(parent_jobs)} unique molecules | workers={args.workers} ===",
        flush=True,
    )
    t0 = time.time()
    parent_results: dict[str, dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_single_post_orca, j): j for j in parent_jobs}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            parent_results[res["can"]] = res
            feats = res["feats"]
            s1 = feats.get("stddft_s1_nm", float("nan"))
            f1 = feats.get("stddft_s1_f", float("nan"))
            wall_m = (time.time() - t0) / 60.0
            print(
                f"[Parent {done:3d}/{len(parent_jobs)}] {res['tag']} (nat={res['natoms']:2d}, q={res['charge']:+d}, "
                f"xtb={int(res.get('xtb_ok', False))}:{res.get('xtb_status', '')}) "
                f"{res['status']:7s} {res['elapsed_s']:5.1f}s (wall={wall_m:4.1f}m) | S1={s1:5.1f} nm (f={f1:.3f})",
                flush=True,
            )

    n_ok = sum(1 for r in parent_results.values() if r["status"] in ("ok", "cached") and r["feats"])
    print(f"=== PARENTS DONE in {(time.time()-t0)/60:.2f} min | succeeded={n_ok}/{len(parent_jobs)} ===", flush=True)
    assert n_ok == len(parent_jobs), f"Parent failures: {[(r['tag'], r['status']) for r in parent_results.values() if not r['feats']]}"

    if args.smoke > 0:
        print("Smoke test passed cleanly! Exiting without full CSV export.", flush=True)
        return

    # Save parent summary
    p_rows = []
    for res in sorted(parent_results.values(), key=lambda x: x["rep_row"]):
        rec = {
            "rep_row": res["rep_row"],
            "all_rows": res["all_rows"],
            "can_post_so3_deprot": res["can"],
            "charge": res["charge"],
            "natoms": res["natoms"],
            "status": res["status"],
            "xtb_ok": res["xtb_ok"],
            "xtb_status": res["xtb_status"],
            "elapsed_s": round(res["elapsed_s"], 2),
        }
        rec.update(res["feats"])
        p_rows.append(rec)
    pd.DataFrame(p_rows).to_csv(OUT_PARENT_SUMMARY, index=False, encoding="utf-8-sig")

    # Step 2: Build and run pH 7.4 Ar-OH / -COOH microspecies jobs (27 jobs)
    micro_jobs: list[dict[str, Any]] = []
    for can, pres in parent_results.items():
        rep = pres["rep_row"]
        q0 = int(pres["charge"])
        p_coords = pres["final_coords"]
        if pres["has_aroh"]:
            c_aro, n_rem = deprotonate_coords(p_coords, can, remove_aroh=True, remove_cooh=False)
            micro_jobs.append({
                "tag": f"post_aroh_{rep:03d}",
                "kind": "aroh_deprot",
                "rep_row": rep,
                "can": can,
                "smi": can,
                "charge": q0 - n_rem,
                "natoms": len(c_aro),
                "coords": c_aro,
                "work_root": POST_MICRO,
                "remove_aroh": True,
                "remove_cooh": False,
            })
        if pres["has_cooh"]:
            c_coo, n_rem = deprotonate_coords(p_coords, can, remove_aroh=False, remove_cooh=True)
            micro_jobs.append({
                "tag": f"post_cooh_{rep:03d}",
                "kind": "cooh_deprot",
                "rep_row": rep,
                "can": can,
                "smi": can,
                "charge": q0 - n_rem,
                "natoms": len(c_coo),
                "coords": c_coo,
                "work_root": POST_MICRO,
                "remove_aroh": False,
                "remove_cooh": True,
            })
        if pres["has_aroh"] and pres["has_cooh"]:
            c_both, n_rem = deprotonate_coords(p_coords, can, remove_aroh=True, remove_cooh=True)
            micro_jobs.append({
                "tag": f"post_both_{rep:03d}",
                "kind": "both_deprot",
                "rep_row": rep,
                "can": can,
                "smi": can,
                "charge": q0 - n_rem,
                "natoms": len(c_both),
                "coords": c_both,
                "work_root": POST_MICRO,
                "remove_aroh": True,
                "remove_cooh": True,
            })

    micro_jobs.sort(key=lambda j: j["natoms"], reverse=True)
    print(f"\n=== POST-BINDING MICROSPECIES | {len(micro_jobs)} jobs | workers={args.workers} ===", flush=True)
    t1 = time.time()
    micro_results: dict[tuple[str, str], dict[str, Any]] = {}
    done_m = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_single_post_orca, j): j for j in micro_jobs}
        for fut in as_completed(futs):
            res = fut.result()
            done_m += 1
            micro_results[(res["kind"], res["can"])] = res
            feats = res["feats"]
            s1 = feats.get("stddft_s1_nm", float("nan"))
            wall_m = (time.time() - t1) / 60.0
            print(
                f"[Micro {done_m:2d}/{len(micro_jobs)}] {res['tag']:18s} (nat={res['natoms']:2d}, q={res['charge']:+d}, "
                f"xtb={int(res.get('xtb_ok', False))}:{res.get('xtb_status', '')}) "
                f"{res['status']:7s} {res['elapsed_s']:5.1f}s (wall={wall_m:4.1f}m) | S1={s1:5.1f} nm",
                flush=True,
            )

    n_ok_m = sum(1 for r in micro_results.values() if r["status"] in ("ok", "cached") and r["feats"])
    print(f"=== MICROSPECIES DONE in {(time.time()-t1)/60:.2f} min | succeeded={n_ok_m}/{len(micro_jobs)} ===", flush=True)
    assert n_ok_m == len(micro_jobs), f"Microspecies failures: {[(r['tag'], r['status']) for r in micro_results.values() if not r['feats']]}"

    m_rows = []
    for res in sorted(micro_results.values(), key=lambda x: (x["kind"], x["rep_row"])):
        rec = {
            "tag": res["tag"],
            "kind": res["kind"],
            "rep_row": res["rep_row"],
            "can_post_so3_deprot": res["can"],
            "charge": res["charge"],
            "natoms": res["natoms"],
            "status": res["status"],
            "xtb_ok": res["xtb_ok"],
            "xtb_status": res["xtb_status"],
            "elapsed_s": round(res["elapsed_s"], 2),
        }
        rec.update(res["feats"])
        m_rows.append(rec)
    pd.DataFrame(m_rows).to_csv(OUT_MICRO_SUMMARY, index=False, encoding="utf-8-sig")

    # Step 3: Merge all Post-binding parent + pH 7.4 microspecies columns into new CSV
    dE_phenol_ev = _load_isodesmic_phenol_ref()
    out = df.copy()
    out["post_can_smiles"] = row_cans
    out["joint_mol_group"] = compute_joint_mol_groups(out, "Pre-binding SMILES", "post_can_smiles")

    sample_feats = next(iter(parent_results.values()))["feats"]
    feat_keys = sorted(sample_feats.keys())
    for k in feat_keys:
        out[f"post_{k}"] = np.nan

    extra_micro_cols = [
        "post_mol_has_aroh",
        "post_mol_has_cooh",
        "post_mol_formal_charge",
        "post_stddft_deprot_s1_nm",
        "post_stddft_deprot_s1_ev",
        "post_stddft_deprot_s1_f",
        "post_stddft_deprot_first_bright_nm",
        "post_stddft_deprot_first_bright_ev",
        "post_stddft_deprot_spec_peak_nm",
        "post_stddft_deprot_spec_peak_ev",
        "post_stddft_deprot_shift_ev",
        "post_stddft_deprot_shift_nm",
        "post_orca_deprot_homo_ev",
        "post_orca_deprot_lumo_ev",
        "post_orca_deprot_gap_ev",
        "post_orca_aroh_isodesmic_ddE_ev",
        "post_stddft_ph74_s1_nm",
        "post_stddft_ph74_s1_ev",
        "post_stddft_ph74_spec_peak_nm",
        "post_stddft_ph74_spec_peak_ev",
    ]
    for col in extra_micro_cols:
        out[col] = np.nan

    for idx in range(len(out)):
        can = row_cans[idx]
        pres = parent_results[can]
        pfeats = pres["feats"]
        for k in feat_keys:
            out.at[idx, f"post_{k}"] = float(pfeats[k])

        has_aroh = bool(pres["has_aroh"])
        has_cooh = bool(pres["has_cooh"])
        out.at[idx, "post_mol_has_aroh"] = float(int(has_aroh))
        out.at[idx, "post_mol_has_cooh"] = float(int(has_cooh))
        out.at[idx, "post_mol_formal_charge"] = float(pres["charge"])

        if has_aroh and has_cooh:
            d_feats = micro_results[("both_deprot", can)]["feats"]
        elif has_aroh:
            d_feats = micro_results[("aroh_deprot", can)]["feats"]
        elif has_cooh:
            d_feats = micro_results[("cooh_deprot", can)]["feats"]
        else:
            d_feats = pfeats

        out.at[idx, "post_stddft_deprot_s1_nm"] = d_feats["stddft_s1_nm"]
        out.at[idx, "post_stddft_deprot_s1_ev"] = d_feats["stddft_s1_ev"]
        out.at[idx, "post_stddft_deprot_s1_f"] = d_feats["stddft_s1_f"]
        out.at[idx, "post_stddft_deprot_first_bright_nm"] = d_feats["stddft_first_bright_nm"]
        out.at[idx, "post_stddft_deprot_first_bright_ev"] = d_feats["stddft_first_bright_ev"]
        out.at[idx, "post_stddft_deprot_spec_peak_nm"] = d_feats["stddft_spec_peak_nm"]
        out.at[idx, "post_stddft_deprot_spec_peak_ev"] = d_feats["stddft_spec_peak_ev"]
        out.at[idx, "post_stddft_deprot_shift_ev"] = float(pfeats["stddft_s1_ev"] - d_feats["stddft_s1_ev"])
        out.at[idx, "post_stddft_deprot_shift_nm"] = float(d_feats["stddft_s1_nm"] - pfeats["stddft_s1_nm"])
        out.at[idx, "post_orca_deprot_homo_ev"] = d_feats["orca_qc_homo_ev"]
        out.at[idx, "post_orca_deprot_lumo_ev"] = d_feats["orca_qc_lumo_ev"]
        out.at[idx, "post_orca_deprot_gap_ev"] = d_feats["orca_qc_gap_ev"]

        if has_aroh:
            e_p = float(pfeats["orca_qc_scf_energy_hartree"])
            e_aro = float(micro_results[("aroh_deprot", can)]["feats"]["orca_qc_scf_energy_hartree"])
            ddE_iso = (e_aro - e_p) * HARTREE_TO_EV - dE_phenol_ev
            out.at[idx, "post_orca_aroh_isodesmic_ddE_ev"] = ddE_iso
            aroh_ion = ddE_iso < AROH_RULE_THRESHOLD_EV
        else:
            out.at[idx, "post_orca_aroh_isodesmic_ddE_ev"] = 0.0
            aroh_ion = False

        if aroh_ion and has_cooh:
            chosen = micro_results[("both_deprot", can)]["feats"]
        elif aroh_ion:
            chosen = micro_results[("aroh_deprot", can)]["feats"]
        elif has_cooh:
            chosen = micro_results[("cooh_deprot", can)]["feats"]
        else:
            chosen = pfeats

        out.at[idx, "post_stddft_ph74_s1_nm"] = chosen["stddft_s1_nm"]
        out.at[idx, "post_stddft_ph74_s1_ev"] = chosen["stddft_s1_ev"]
        out.at[idx, "post_stddft_ph74_spec_peak_nm"] = chosen["stddft_spec_peak_nm"]
        out.at[idx, "post_stddft_ph74_spec_peak_ev"] = chosen["stddft_spec_peak_ev"]

    new_post_cols = [f"post_{k}" for k in feat_keys] + extra_micro_cols
    n_nan = int(out[new_post_cols].isna().sum().sum())
    assert n_nan == 0, f"Unexpected NaNs in new Post-binding columns: {n_nan}"
    out.to_csv(OUT_DATASET, index=False, encoding="utf-8-sig")
    print(f"\nSaved {OUT_DATASET} shape={out.shape} (new Post-binding cols={len(new_post_cols)}, NaN={n_nan})", flush=True)

    diag_cols = [
        "post_stddft_s1_nm",
        "post_stddft_spec_peak_nm",
        "post_stddft_deprot_spec_peak_nm",
        "post_stddft_ph74_s1_nm",
        "post_stddft_ph74_spec_peak_nm",
    ]
    _run_1d_oof_diagnostic(out, "Post-binding Absorption Peak", diag_cols)
    _run_1d_oof_diagnostic(out, "Post-binding Emission Peak", diag_cols)


if __name__ == "__main__":
    main()
