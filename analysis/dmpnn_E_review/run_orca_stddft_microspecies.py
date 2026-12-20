"""Deterministic, label-free 3D topology/strain audit & rule-based pH 7.4 microspecies ORCA 6.1.1 sTD-DFT.

Integrity & reproducibility guarantees (100% deterministic from SMILES & 3D invariants; ZERO label usage):
1. Automated live 3D bond-pair topology + GFN2-xTB ALPB(water) gradient-norm audit
   across all 125 unique parent molecules (saved to parent_geometry_audit.csv):
   - Exact heavy-atom element order + bond-pair set check (not count-only); blocks
     rewired or cyclized structures BEFORE invoking ORCA.
   - Live GFN2-xTB gradient norm scan (threshold 0.15 Eh/a0, no hardcoded row list).
2. Isodesmic reference: phenol (PhOH) and phenolate (PhO-) at the identical
   CAM-B3LYP/def2-SVP RIJCOSX DEFGRID1 NormalSCF CPCM(Water) level:
       ddE_iso(ArOH) = [E(ArO-) - E(ArOH)] - [E(PhO-) - E(PhOH)]  (eV)
3. Rule-based physiological pH 7.4 microspecies proxy sTD-DFT (fixed chemical rules,
   not per-sample experimental pH):
   - Single-deprotonated phenolate ArO- (Delta q = -1) for all unique [OX2H]c molecules.
   - Single-deprotonated carboxylate COO- (Delta q = -1) for ALL unique C(=O)[OX2H]
     molecules (including dual ArOH+COOH molecules so COOH always deprotonates even if
     ArOH remains above the -0.25 eV isodesmic rule threshold).
   - Double-deprotonated ArO- + COO- (Delta q = -2) for dual ArOH+COOH molecules.
4. Cryptographic SHA-256 cache_manifest.json verification on every cache hit,
   preserving exact xtb_ok and xtb_status (including explicit fallback tags when
   unconstrained xTB optimization is rejected for forming a spirolactone contact).
5. Exports enriched dataset to:
   molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv
   and uses the official curated 10x5 molecule-grouped CV plan for 1D diagnostics.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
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
    COV_RAD,
    HC_EV_NM,
    MAXCORE_MB,
    MAX_WORKERS,
    ORCA_EXE,
    ORCA_METHOD_LINE,
    ORCA_TDDFT_BLOCK,
    PT,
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
from lumisul_training.splits import build_nested_cv_plan

MOL_DIR = ROOT / "molecular_data"
WORK_V1 = MOL_DIR / "orca_stddft_work"
WORK_V2 = MOL_DIR / "orca_stddft_microspecies"
IN_DATASET = MOL_DIR / "dataset_multiwfn_E_curated_stddft.csv"
OUT_DATASET = MOL_DIR / "dataset_multiwfn_E_curated_stddft_v2.csv"
OUT_SUMMARY = WORK_V2 / "microspecies_summary.csv"
OUT_PARENT_AUDIT = WORK_V2 / "parent_geometry_audit.csv"

HARTREE_TO_EV = 27.211386245988
STRAIN_GNORM_THRESHOLD = 0.15
AROH_RULE_THRESHOLD_EV = -0.25  # Rule-based pH 7.4 microspecies proxy (not per-sample experimental pH)

AROH_SMARTS = Chem.MolFromSmarts("[OX2H]c")
COOH_SMARTS = Chem.MolFromSmarts("C(=O)[OX2H]")


def read_xyz_from_v1(rep_row: int) -> list[tuple[str, float, float, float]]:
    mol_dir = WORK_V1 / f"mol_{rep_row:03d}"
    out = mol_dir / "job.out"
    if out.is_file():
        echoed = parse_echoed_orca_input(out.read_text(encoding="utf-8", errors="ignore"))
        if echoed is not None and echoed[3]:
            return echoed[3]
    inp = mol_dir / "job.inp"
    if inp.is_file():
        coords = []
        in_xyz = False
        for line in inp.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.lower().startswith("* xyz "):
                in_xyz = True
                continue
            if in_xyz:
                if s == "*":
                    break
                p = s.split()
                if len(p) >= 4:
                    coords.append((p[0], float(p[1]), float(p[2]), float(p[3])))
        if coords:
            return coords
    raise FileNotFoundError(f"Could not read coordinates from {mol_dir}")


def check_heavy_topology_detail(
    coords: list[tuple[str, float, float, float]],
    smi: str,
) -> tuple[bool, list[str], list[str], int, int]:
    """Exact heavy-atom element order + bond-pair set verification (blocks rewired graphs)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False, ["invalid_smiles"], [], 0, 0
    expected_syms = [a.GetSymbol() for a in mol.GetAtoms()]
    heavy = [c for c in coords if c[0] != "H"]
    rd_bonds = mol.GetNumBonds()
    if [c[0] for c in heavy] != expected_syms:
        return False, ["element_order_mismatch"], [], len(heavy), rd_bonds

    pos = np.array([[x, y, z] for _, x, y, z in heavy], dtype=float)
    radii = np.array([COV_RAD.get(a.GetAtomicNum(), 0.77) for a in mol.GetAtoms()], dtype=float)
    dmat = cdist(pos, pos)
    valid = dmat < (radii[:, None] + radii[None, :] + 0.35)
    contacts = {tuple(p) for p in np.argwhere(np.triu(valid, 1))}
    bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}

    added = [
        f"{expected_syms[i]}{i+1}-{expected_syms[j]}{j+1}({dmat[i, j]:.4f}A)"
        for i, j in sorted(contacts - bonds)
    ]
    missing = [
        f"{expected_syms[i]}{i+1}-{expected_syms[j]}{j+1}({dmat[i, j]:.4f}A)"
        for i, j in sorted(bonds - contacts)
    ]
    ok = (len(added) == 0) and (len(missing) == 0)
    return ok, added, missing, len(contacts), rd_bonds


def check_heavy_topology(coords: list[tuple[str, float, float, float]], smi: str) -> tuple[bool, int, int]:
    """Exact heavy-atom bond-pair set check returning (ok, n_contacts, n_rdkit_bonds)."""
    ok, _, _, n_contacts, rd_bonds = check_heavy_topology_detail(coords, smi)
    return ok, n_contacts, rd_bonds


def _compute_xtb_gnorm(coords: list[tuple[str, float, float, float]], charge: int) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        xyz_p = Path(tmp) / "in.xyz"
        xyz_p.write_text(f"{len(coords)}\nq={charge}\n{_format_xyz_block(coords)}\n", encoding="utf-8")
        proc = subprocess.run(
            [XTB_EXE, str(xyz_p), "--grad", "--chrg", str(charge), "--alpb", "water"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            env=_clean_env(),
        )
        for line in (proc.stdout or "").splitlines():
            if "GRADIENT NORM" in line:
                try:
                    return float(line.split()[3])
                except (IndexError, ValueError):
                    pass
    return float("nan")


def generate_open_conformer_rdkit(smi: str, seed: int = 2026) -> list[tuple[str, float, float, float]]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=30, params=params))
    best_cid = None
    best_rank: tuple[int, float] = (2, float("inf"))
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
            (mol.GetAtomWithIdx(idx).GetSymbol(), float(conf.GetAtomPosition(idx).x),
             float(conf.GetAtomPosition(idx).y), float(conf.GetAtomPosition(idx).z))
            for idx in range(mol.GetNumAtoms())
        ]
        ok, _, _ = check_heavy_topology(coords, smi)
        ok_ez, _ = check_explicit_ez_stereo(coords, smi)
        rank = (0 if converged else 1, e)
        if ok and ok_ez and rank < best_rank:
            best_rank = rank
            best_cid = cid
    if best_cid is None:
        raise RuntimeError(f"No topology/E-Z-valid RDKit conformer for {smi}")
    conf = mol.GetConformer(best_cid)
    return [
        (mol.GetAtomWithIdx(idx).GetSymbol(), float(conf.GetAtomPosition(idx).x),
         float(conf.GetAtomPosition(idx).y), float(conf.GetAtomPosition(idx).z))
        for idx in range(mol.GetNumAtoms())
    ]


def deprotonate_coords(
    coords: list[tuple[str, float, float, float]],
    smi: str,
    remove_aroh: bool,
    remove_cooh: bool,
) -> tuple[list[tuple[str, float, float, float]], int]:
    """Remove acidic proton(s) by matching RDKit heavy-atom order against coords heavy atoms."""
    mol = Chem.MolFromSmiles(smi)
    heavy_coord_indices = [i for i, (e, _, _, _) in enumerate(coords) if e != "H"]
    assert len(heavy_coord_indices) == mol.GetNumHeavyAtoms(), (
        f"Heavy atom count mismatch: {len(heavy_coord_indices)} vs {mol.GetNumHeavyAtoms()}"
    )
    for rd_idx, c_idx in enumerate(heavy_coord_indices):
        assert coords[c_idx][0] == mol.GetAtomWithIdx(rd_idx).GetSymbol(), (
            f"Atom order mismatch at {rd_idx}: {coords[c_idx][0]} vs {mol.GetAtomWithIdx(rd_idx).GetSymbol()}"
        )

    target_o_rd_indices: set[int] = set()
    if remove_aroh:
        for match in mol.GetSubstructMatches(AROH_SMARTS):
            target_o_rd_indices.add(match[0])
    if remove_cooh:
        for match in mol.GetSubstructMatches(COOH_SMARTS):
            target_o_rd_indices.add(match[2])

    xyz = np.array([[x, y, z] for _, x, y, z in coords], dtype=float)
    h_indices = [i for i, (e, _, _, _) in enumerate(coords) if e == "H"]
    h_to_remove: set[int] = set()
    for rd_o in sorted(target_o_rd_indices):
        o_cidx = heavy_coord_indices[rd_o]
        dists = [(float(np.linalg.norm(xyz[o_cidx] - xyz[hi])), hi) for hi in h_indices if hi not in h_to_remove]
        dists.sort()
        assert dists and dists[0][0] < 1.35, f"No H bonded to O idx {rd_o} (min_d={dists[0][0] if dists else None})"
        h_to_remove.add(dists[0][1])

    new_coords = [c for i, c in enumerate(coords) if i not in h_to_remove]
    return new_coords, len(h_to_remove)


def run_xtb_opt_safe(
    tag: str,
    charge: int,
    coords: list[tuple[str, float, float, float]],
    smi: str,
    job_dir: Path,
) -> tuple[list[tuple[str, float, float, float]], bool, str]:
    xtb_dir = job_dir / "xtb_opt"
    xtb_dir.mkdir(parents=True, exist_ok=True)

    cached = _xtb_cache_is_valid(xtb_dir, coords, charge, smi)
    if cached is not None:
        ok, _, _ = check_heavy_topology(cached, smi)
        ok_ez, _ = check_explicit_ez_stereo(cached, smi)
        if len(cached) == len(coords) and ok and ok_ez:
            return cached, True, "xtb_optimized"

    cand, status = _run_xtb_in_tempdir(tag=str(tag), charge=charge, coords=coords, smi=smi, xtb_dir=xtb_dir)
    if cand is None:
        return coords, False, status

    ok, added, missing, n3d, nrd = check_heavy_topology_detail(cand, smi)
    ok_ez, ez_flags = check_explicit_ez_stereo(cand, smi)
    if len(cand) == len(coords) and ok and ok_ez:
        _publish_verified_xtb_output(
            xtb_dir=xtb_dir, coords_in=coords, coords_opt=cand, charge=charge, smi=smi, tag=str(tag)
        )
        return canonicalize_orca_coords(cand), True, "xtb_optimized"

    (xtb_dir / "xtbopt_rejected.xyz").write_text(
        f"{len(cand)}\n{tag} q={charge} rejected\n{_format_xyz_block(cand)}\n",
        encoding="utf-8",
    )
    (xtb_dir / "topo_rejected.txt").write_text(
        f"Rejected xtbopt: hb_3d={n3d} vs hb_rd={nrd}, added={added}, missing={missing}, ez={ez_flags}\n",
        encoding="utf-8",
    )
    return coords, False, "fallback_open_input_topo_rejected"


def run_orca_job(job: dict[str, Any]) -> dict[str, Any]:
    tag = job["tag"]
    charge = int(job["charge"])
    smi = str(job["smi"])
    can = str(job["can"])
    kind = str(job["kind"])
    do_xtb = bool(job.get("do_xtb", True))
    coords = job["coords"]
    job_dir = WORK_V2 / tag
    job_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_input_manifest(
        can_smiles=can,
        species_kind=kind,
        charge=charge,
        multiplicity=1,
        coords=coords,
        xtb_requested=do_xtb,
    )

    cached = verify_and_load_cache(job_dir, manifest, coords)
    if cached is not None:
        feats, xtb_ok, xtb_status = cached
        return {
            **job,
            "status": "cached",
            "elapsed_s": 0.0,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": True,
            "feats": feats,
        }

    xtb_ok = False
    xtb_status = "not_requested"
    final_coords = coords
    if do_xtb:
        final_coords, xtb_ok, xtb_status = run_xtb_opt_safe(tag, charge, coords, smi, job_dir)

    ok_topo, added, missing, _, _ = check_heavy_topology_detail(final_coords, smi)
    ok_ez, ez_flags = check_explicit_ez_stereo(final_coords, smi)
    if not ok_topo or not ok_ez:
        return {
            **job,
            "status": f"blocked_topology:added={added},missing={missing},ez={ez_flags}",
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
            timeout=TIMEOUT_SEC,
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
                "status": "ok",
                "elapsed_s": dt,
                "xtb_ok": xtb_ok,
                "xtb_status": xtb_status,
                "topo_ok": True,
                "feats": feats,
            }
        return {
            **job,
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
            "status": f"error:{exc}",
            "elapsed_s": dt,
            "xtb_ok": xtb_ok,
            "xtb_status": xtb_status,
            "topo_ok": True,
            "feats": {},
        }


def main() -> None:
    WORK_V2.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_DATASET)
    sdf = pd.read_csv(WORK_V1 / "orca_stddft_summary.csv")
    assert len(df) == 134 and len(sdf) == 125

    jobs: list[dict[str, Any]] = []

    # 1. Isodesmic reference: Phenol (PhOH) & Phenolate (PhO-)
    phoh_smi = "Oc1ccccc1"
    phoh_coords = generate_open_conformer_rdkit(phoh_smi, seed=101)
    pho_coords, n_rem = deprotonate_coords(phoh_coords, phoh_smi, remove_aroh=True, remove_cooh=False)
    assert n_rem == 1
    jobs.append({"tag": "ref_phoh", "kind": "ref_phoh", "rep_row": 0, "can": phoh_smi, "smi": phoh_smi, "charge": 0, "natoms": len(phoh_coords), "coords": phoh_coords, "do_xtb": True})
    jobs.append({"tag": "ref_phom", "kind": "ref_phom", "rep_row": 0, "can": phoh_smi, "smi": phoh_smi, "charge": -1, "natoms": len(pho_coords), "coords": pho_coords, "do_xtb": True})

    # 2. Live 3D bond-pair topology + GFN2-xTB ALPB(water) gradient-norm scan across all 125 parents
    parent_items: list[tuple[int, str, str, int, list[tuple[str, float, float, float]]]] = []
    for _, srow in sdf.iterrows():
        rep = int(srow["rep_row"])
        smi = df.at[rep - 1, "Pre-binding SMILES"]
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol)
        q0 = Chem.GetFormalCharge(mol)
        coords = read_xyz_from_v1(rep)
        parent_items.append((rep, smi, can, q0, coords))

    def _audit_parent(item):
        rep, smi, can, q0, coords = item
        ok_topo, added, missing, n3d, nrd = check_heavy_topology_detail(coords, smi)
        gnorm = _compute_xtb_gnorm(coords, q0)
        return {
            "rep_row": rep, "smi": smi, "can": can, "charge": q0, "coords": coords,
            "topo_ok": ok_topo, "added": ";".join(added), "missing": ";".join(missing),
            "hb_3d": n3d, "hb_rd": nrd, "xtb_gnorm_eh_a0": gnorm,
        }

    with ThreadPoolExecutor(max_workers=12) as ex:
        audited_parents = list(ex.map(_audit_parent, parent_items))

    parent_audit_records: list[dict[str, Any]] = []
    for ap in sorted(audited_parents, key=lambda x: x["rep_row"]):
        rep = ap["rep_row"]
        smi = ap["smi"]
        can = ap["can"]
        q0 = ap["charge"]
        coords = ap["coords"]
        ok_topo = ap["topo_ok"]
        gnorm = ap["xtb_gnorm_eh_a0"]
        action = "ok"

        if not ok_topo:
            action = "topo_fix"
            print(f"[TOPOLOGY AUDIT] Row {rep} mismatch (added={ap['added']}, missing={ap['missing']}) -> scheduling open ETKDG+xTB(water) repair!", flush=True)
            open_coords = generate_open_conformer_rdkit(smi, seed=2026 + rep)
            ok2, _, _ = check_heavy_topology(open_coords, smi)
            assert ok2, f"RDKit open conformer failed topology for row {rep}"
            jobs.append({
                "tag": f"topo_fix_row_{rep:03d}", "kind": "topo_fix", "rep_row": rep,
                "can": can, "smi": smi, "charge": q0, "natoms": len(open_coords),
                "coords": open_coords, "do_xtb": True,
            })
            coords = open_coords
        elif np.isfinite(gnorm) and gnorm > STRAIN_GNORM_THRESHOLD:
            action = "strain_fix"
            print(f"[STRAIN AUDIT] Row {rep} live GFN2-xTB gnorm={gnorm:.4f} > {STRAIN_GNORM_THRESHOLD} -> scheduling xTB(water) relaxation + ORCA!", flush=True)
            jobs.append({
                "tag": f"strain_fix_row_{rep:03d}", "kind": "topo_fix", "rep_row": rep,
                "can": can, "smi": smi, "charge": q0, "natoms": len(coords),
                "coords": coords, "do_xtb": True,
            })

        parent_audit_records.append({
            "rep_row": rep, "charge": q0, "topo_ok": ok_topo,
            "added": ap["added"], "missing": ap["missing"],
            "xtb_gnorm_eh_a0": round(float(gnorm), 6) if np.isfinite(gnorm) else np.nan,
            "repair_action": action,
        })

        mol = Chem.MolFromSmiles(smi)
        has_aroh = mol.HasSubstructMatch(AROH_SMARTS)
        has_cooh = mol.HasSubstructMatch(COOH_SMARTS)
        if has_aroh:
            c_ar, n_rem = deprotonate_coords(coords, smi, remove_aroh=True, remove_cooh=False)
            assert n_rem == 1, f"Expected 1 ArOH on row {rep}, got {n_rem}"
            jobs.append({
                "tag": f"aroh_deprot_row_{rep:03d}", "kind": "aroh_deprot", "rep_row": rep,
                "can": can, "smi": smi, "charge": q0 - 1, "natoms": len(c_ar),
                "coords": c_ar, "do_xtb": True,
            })
        if has_cooh:
            # Always compute COOH-only deprotonation (including dual ArOH+COOH rows 14 & 105)
            c_co, n_rem = deprotonate_coords(coords, smi, remove_aroh=False, remove_cooh=True)
            assert n_rem == 1, f"Expected 1 COOH on row {rep}, got {n_rem}"
            jobs.append({
                "tag": f"cooh_deprot_row_{rep:03d}", "kind": "cooh_deprot", "rep_row": rep,
                "can": can, "smi": smi, "charge": q0 - 1, "natoms": len(c_co),
                "coords": c_co, "do_xtb": True,
            })
        if has_aroh and has_cooh:
            c_both, n_rem = deprotonate_coords(coords, smi, remove_aroh=True, remove_cooh=True)
            assert n_rem == 2
            jobs.append({
                "tag": f"both_deprot_row_{rep:03d}", "kind": "both_deprot", "rep_row": rep,
                "can": can, "smi": smi, "charge": q0 - 2, "natoms": len(c_both),
                "coords": c_both, "do_xtb": True,
            })

    pd.DataFrame(parent_audit_records).to_csv(OUT_PARENT_AUDIT, index=False, encoding="utf-8-sig")
    print(f"Live parent geometry audit saved to {OUT_PARENT_AUDIT} (repairs triggered: {sum(r['repair_action'] != 'ok' for r in parent_audit_records)}/125)", flush=True)

    jobs.sort(key=lambda j: j["natoms"], reverse=True)
    print(
        f"=== ORCA 6.1.1 MICROSPECIES BATCH | {len(jobs)} jobs | workers={MAX_WORKERS} ===",
        flush=True,
    )

    t0 = time.time()
    results: dict[str, dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_orca_job, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            results[res["tag"]] = res
            feats = res["feats"]
            s1 = feats.get("stddft_s1_nm", float("nan"))
            f1 = feats.get("stddft_s1_f", float("nan"))
            wall_m = (time.time() - t0) / 60.0
            print(
                f"[{done:2d}/{len(jobs)}] {res['tag']:22s} (nat={res['natoms']:2d}, q={res['charge']:+d}, "
                f"xtb={int(res.get('xtb_ok', False))}:{res.get('xtb_status', '')}) "
                f"{res['status']:7s} {res['elapsed_s']:5.1f}s (wall={wall_m:4.1f}m) | S1={s1:5.1f} nm (f={f1:.3f})",
                flush=True,
            )

    n_ok = sum(1 for r in results.values() if r["status"] in ("ok", "cached") and r["feats"])
    print(f"\n=== MICROSPECIES BATCH DONE in {(time.time()-t0)/60:.2f} min | succeeded={n_ok}/{len(jobs)} ===", flush=True)
    assert n_ok == len(jobs), f"Some jobs failed: {[(k, v['status']) for k, v in results.items() if not v['feats']]}"

    e_phoh = results["ref_phoh"]["feats"]["orca_qc_scf_energy_hartree"]
    e_phom = results["ref_phom"]["feats"]["orca_qc_scf_energy_hartree"]
    dE_phenol_ev = (e_phom - e_phoh) * HARTREE_TO_EV
    print(f"\nIsodesmic Reference: E(PhOH)={e_phoh:.6f} Ha, E(PhO-)={e_phom:.6f} Ha, dE_phenol={dE_phenol_ev:.4f} eV", flush=True)

    by_kind_can: dict[tuple[str, str], dict[str, Any]] = {}
    for res in results.values():
        by_kind_can[(res["kind"], res["can"])] = res

    out = df.copy()

    # Step A: Apply any live topology/strain repairs onto neutral columns
    for (kind, can), res in by_kind_can.items():
        if kind != "topo_fix":
            continue
        feats = res["feats"]
        for idx in range(len(out)):
            c = Chem.MolToSmiles(Chem.MolFromSmiles(out.at[idx, "Pre-binding SMILES"]))
            if c == can:
                old_s1 = out.at[idx, "stddft_s1_nm"]
                for k, v in feats.items():
                    if k in out.columns:
                        out.at[idx, k] = v
                print(
                    f"[REPAIR APPLIED] Row {idx+1}: old S1={old_s1:.1f} nm -> repaired S1={feats['stddft_s1_nm']:.1f} nm",
                    flush=True,
                )

    # Step B: Add deterministic microspecies & rule-based pH 7.4 proxy columns
    new_cols = [
        "mol_has_aroh",
        "mol_has_cooh",
        "mol_formal_charge",
        "stddft_deprot_s1_nm",
        "stddft_deprot_s1_ev",
        "stddft_deprot_s1_f",
        "stddft_deprot_first_bright_nm",
        "stddft_deprot_first_bright_ev",
        "stddft_deprot_spec_peak_nm",
        "stddft_deprot_spec_peak_ev",
        "stddft_deprot_shift_ev",
        "stddft_deprot_shift_nm",
        "orca_deprot_homo_ev",
        "orca_deprot_lumo_ev",
        "orca_deprot_gap_ev",
        "orca_aroh_isodesmic_ddE_ev",
        "stddft_ph74_s1_nm",
        "stddft_ph74_s1_ev",
        "stddft_ph74_spec_peak_nm",
        "stddft_ph74_spec_peak_ev",
    ]
    for col in new_cols:
        out[col] = np.nan

    print("\n=== AR-OH ISODESMIC ACIDITY & PHENOLATE SHIFT TABLE (17 UNIQUE MOLECULES) ===")
    printed_aroh = set()
    for idx in range(len(out)):
        smi = out.at[idx, "Pre-binding SMILES"]
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol)
        has_aroh = int(mol.HasSubstructMatch(AROH_SMARTS))
        has_cooh = int(mol.HasSubstructMatch(COOH_SMARTS))
        q0 = int(Chem.GetFormalCharge(mol))

        out.at[idx, "mol_has_aroh"] = float(has_aroh)
        out.at[idx, "mol_has_cooh"] = float(has_cooh)
        out.at[idx, "mol_formal_charge"] = float(q0)

        # Fully deprotonated conjugate base for stddft_deprot_* descriptors
        if has_aroh and has_cooh:
            d_feats = by_kind_can[("both_deprot", can)]["feats"]
        elif has_aroh:
            d_feats = by_kind_can[("aroh_deprot", can)]["feats"]
        elif has_cooh:
            d_feats = by_kind_can[("cooh_deprot", can)]["feats"]
        else:
            d_feats = None

        if d_feats is not None:
            ds1_nm = d_feats["stddft_s1_nm"]
            ds1_ev = d_feats["stddft_s1_ev"]
            ds1_f = d_feats["stddft_s1_f"]
            dfb_nm = d_feats["stddft_first_bright_nm"]
            dfb_ev = d_feats["stddft_first_bright_ev"]
            dsp_nm = d_feats["stddft_spec_peak_nm"]
            dsp_ev = d_feats["stddft_spec_peak_ev"]
            dhomo = d_feats["orca_qc_homo_ev"]
            dlumo = d_feats["orca_qc_lumo_ev"]
            dgap = d_feats["orca_qc_gap_ev"]
        else:
            ds1_nm = out.at[idx, "stddft_s1_nm"]
            ds1_ev = out.at[idx, "stddft_s1_ev"]
            ds1_f = out.at[idx, "stddft_s1_f"]
            dfb_nm = out.at[idx, "stddft_first_bright_nm"]
            dfb_ev = out.at[idx, "stddft_first_bright_ev"]
            dsp_nm = out.at[idx, "stddft_spec_peak_nm"]
            dsp_ev = out.at[idx, "stddft_spec_peak_ev"]
            dhomo = out.at[idx, "orca_qc_homo_ev"]
            dlumo = out.at[idx, "orca_qc_lumo_ev"]
            dgap = out.at[idx, "orca_qc_gap_ev"]

        out.at[idx, "stddft_deprot_s1_nm"] = ds1_nm
        out.at[idx, "stddft_deprot_s1_ev"] = ds1_ev
        out.at[idx, "stddft_deprot_s1_f"] = ds1_f
        out.at[idx, "stddft_deprot_first_bright_nm"] = dfb_nm
        out.at[idx, "stddft_deprot_first_bright_ev"] = dfb_ev
        out.at[idx, "stddft_deprot_spec_peak_nm"] = dsp_nm
        out.at[idx, "stddft_deprot_spec_peak_ev"] = dsp_ev
        out.at[idx, "stddft_deprot_shift_ev"] = float(out.at[idx, "stddft_s1_ev"] - ds1_ev)
        out.at[idx, "stddft_deprot_shift_nm"] = float(ds1_nm - out.at[idx, "stddft_s1_nm"])
        out.at[idx, "orca_deprot_homo_ev"] = dhomo
        out.at[idx, "orca_deprot_lumo_ev"] = dlumo
        out.at[idx, "orca_deprot_gap_ev"] = dgap

        if has_aroh:
            e_neut = float(out.at[idx, "orca_qc_scf_energy_hartree"])
            e_aro = float(by_kind_can[("aroh_deprot", can)]["feats"]["orca_qc_scf_energy_hartree"])
            dE_mol = (e_aro - e_neut) * HARTREE_TO_EV
            ddE_iso = dE_mol - dE_phenol_ev
            out.at[idx, "orca_aroh_isodesmic_ddE_ev"] = ddE_iso
            if can not in printed_aroh:
                printed_aroh.add(can)
                obs = out.at[idx, "Pre-binding Absorption Peak"]
                ns1 = out.at[idx, "stddft_s1_nm"]
                print(
                    f"  Row {idx+1:3d} (q={q0:+d}, cooh={has_cooh}): obs={obs:5.1f} | neut_S1={ns1:5.1f} -> "
                    f"deprot_S1={ds1_nm:5.1f} (f={ds1_f:.2f}, shift={ds1_nm-ns1:+6.1f} nm) | ddE_iso={ddE_iso:+6.3f} eV",
                    flush=True,
                )
        else:
            out.at[idx, "orca_aroh_isodesmic_ddE_ev"] = 0.0

        # Rule-based pH 7.4 microspecies proxy (not per-sample experimental pH):
        #   - COOH (pKa ~ 4) is always deprotonated to COO-.
        #   - ArOH is deprotonated to ArO- when ddE_iso < AROH_RULE_THRESHOLD_EV (-0.25 eV).
        #   - Dual ArOH+COOH selects both_deprot if ddE_iso < -0.25 eV, else cooh_deprot.
        ddE_val = float(out.at[idx, "orca_aroh_isodesmic_ddE_ev"])
        if has_aroh and has_cooh:
            ph74_feats = (
                by_kind_can[("both_deprot", can)]["feats"]
                if ddE_val < AROH_RULE_THRESHOLD_EV
                else by_kind_can[("cooh_deprot", can)]["feats"]
            )
            out.at[idx, "stddft_ph74_s1_nm"] = ph74_feats["stddft_s1_nm"]
            out.at[idx, "stddft_ph74_s1_ev"] = ph74_feats["stddft_s1_ev"]
            out.at[idx, "stddft_ph74_spec_peak_nm"] = ph74_feats["stddft_spec_peak_nm"]
            out.at[idx, "stddft_ph74_spec_peak_ev"] = ph74_feats["stddft_spec_peak_ev"]
        elif has_aroh and ddE_val < AROH_RULE_THRESHOLD_EV:
            out.at[idx, "stddft_ph74_s1_nm"] = ds1_nm
            out.at[idx, "stddft_ph74_s1_ev"] = ds1_ev
            out.at[idx, "stddft_ph74_spec_peak_nm"] = dsp_nm
            out.at[idx, "stddft_ph74_spec_peak_ev"] = dsp_ev
        elif has_cooh and not has_aroh:
            out.at[idx, "stddft_ph74_s1_nm"] = ds1_nm
            out.at[idx, "stddft_ph74_s1_ev"] = ds1_ev
            out.at[idx, "stddft_ph74_spec_peak_nm"] = dsp_nm
            out.at[idx, "stddft_ph74_spec_peak_ev"] = dsp_ev
        else:
            out.at[idx, "stddft_ph74_s1_nm"] = out.at[idx, "stddft_s1_nm"]
            out.at[idx, "stddft_ph74_s1_ev"] = out.at[idx, "stddft_s1_ev"]
            out.at[idx, "stddft_ph74_spec_peak_nm"] = out.at[idx, "stddft_spec_peak_nm"]
            out.at[idx, "stddft_ph74_spec_peak_ev"] = out.at[idx, "stddft_spec_peak_ev"]

    out.to_csv(OUT_DATASET, index=False, encoding="utf-8-sig")
    sum_rows = [
        {
            "tag": r["tag"],
            "kind": r["kind"],
            "rep_row": r["rep_row"],
            "charge": r["charge"],
            "natoms": r["natoms"],
            "status": r["status"],
            "xtb_ok": bool(r.get("xtb_ok", False)),
            "xtb_status": r.get("xtb_status", ""),
            "elapsed_s": round(r["elapsed_s"], 2),
            "s1_nm": r["feats"].get("stddft_s1_nm", np.nan),
            "s1_f": r["feats"].get("stddft_s1_f", np.nan),
            "spec_peak_nm": r["feats"].get("stddft_spec_peak_nm", np.nan),
            "scf_ha": r["feats"].get("orca_qc_scf_energy_hartree", np.nan),
        }
        for r in results.values()
    ]
    pd.DataFrame(sum_rows).sort_values("tag").to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"\nWrote {OUT_DATASET} (shape={out.shape}, NaN in new cols={int(out[new_cols].isna().sum().sum())})", flush=True)

    # Official curated 10-fold molecule-grouped CV plan (aligned with formal nested CV)
    y_nm = out["Pre-binding Absorption Peak"].to_numpy(dtype=float)
    y_ev = HC_EV_NM / y_nm
    groups = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in out["Pre-binding SMILES"]])
    plan = build_nested_cv_plan(
        y=y_nm, groups=groups, outer_folds=10, inner_folds=5,
        task="regression", grouped=True, stratify_regression=True, seed=42,
    )
    folds = np.zeros(len(out), dtype=int)
    for f in plan:
        folds[f.outer_test_idx] = f.outer_fold

    print("\n=== FULL-134 V2 PHYSICS DIAGNOSTIC (OFFICIAL CURATED 10-FOLD MOLECULE CV) ===")
    for col in [
        "stddft_s1_nm",
        "stddft_spec_peak_nm",
        "stddft_deprot_s1_nm",
        "stddft_deprot_spec_peak_nm",
        "stddft_ph74_s1_nm",
        "stddft_ph74_spec_peak_nm",
    ]:
        x_nm = out[col].to_numpy(dtype=float)
        x_ev = HC_EV_NM / x_nm
        r_ev = float(np.corrcoef(x_ev, y_ev)[0, 1])
        r_nm = float(np.corrcoef(x_nm, y_nm)[0, 1])
        pred_nm = np.full_like(y_nm, np.nan)
        for k in range(1, 11):
            tr = folds != k
            te = folds == k
            coef = np.polyfit(x_ev[tr], y_ev[tr], 1)
            pe = np.polyval(coef, x_ev[te])
            pred_nm[te] = HC_EV_NM / np.clip(pe, 0.5, 10.0)
        mae = mean_absolute_error(y_nm, pred_nm)
        rmse = root_mean_squared_error(y_nm, pred_nm)
        r2 = r2_score(y_nm, pred_nm)
        raw_mae = mean_absolute_error(y_nm, x_nm)
        print(f"  {col:28s} | r_ev={r_ev:.4f} r_nm={r_nm:.4f} | raw_MAE={raw_mae:5.1f} | 1D-OOF: MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f}")


if __name__ == "__main__":
    main()
