"""Batch ORCA 6.1.1 sTD-DFT (CAM-B3LYP/def2-SVP RIJCOSX DEFGRID1 CPCM(Water))
excited-state & unified electronic feature extraction for LumiSul curated dataset.

Integrity & reproducibility guarantees:
  - Deduplicates by canonical Pre-binding SMILES (125 unique molecules -> 134 rows).
  - Exact heavy-atom element-order + bond-pair set topology verification before
    invoking ORCA (blocks invalid/cyclized geometries).
  - Cryptographic SHA-256 input manifest (cache_manifest.json) verifying canonical
    SMILES, atom symbol order, coordinates, charge, multiplicity, species kind,
    ORCA method/sTD-DFT keywords, and xTB optimization provenance on every cache hit.
  - Never imports unverified external cache directories.
  - 1D OOF physics diagnostic uses the official curated 10x5 molecule-grouped CV plan.

Run from repo root:
    python -m analysis.dmpnn_E_review.run_orca_stddft_all
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from lumisul_training.splits import build_nested_cv_plan

ROOT = Path(__file__).resolve().parents[2]
MOL_DIR = ROOT / "molecular_data"
WORK_DIR = MOL_DIR / "orca_stddft_work"
ORCA_EXE = os.environ.get("ORCA_EXE", "orca")
XTB_EXE = os.environ.get("XTB_EXE", "xtb")
# Retained as an empty internal sentinel for test compatibility; never reads outside repo.
BENCH_CACHE = WORK_DIR / "_disabled_legacy_bench_cache"

CURATED_CSV = MOL_DIR / "dataset_multiwfn_E_curated.csv"
CURATED_GDIR = MOL_DIR / "new_multiwfn_E_curated"
OUT_DATASET = MOL_DIR / "dataset_multiwfn_E_curated_stddft.csv"
OUT_SUMMARY = WORK_DIR / "orca_stddft_summary.csv"

CHARGE_GEOM_ROWS = {16, 38, 39, 45}
HC_EV_NM = 1239.841984
MAX_WORKERS = 10
MAXCORE_MB = 1500
TIMEOUT_SEC = 1200

ORCA_METHOD_LINE = "! CAM-B3LYP def2-SVP RIJCOSX def2/J DEFGRID1 NormalSCF CPCM(Water)"
ORCA_TDDFT_BLOCK = "%tddft\n  mode sTDDFT\n  ethresh 7.0\n  pthresh 1e-4\nend"
ORCA_METHOD_SIGNATURE = f"{ORCA_METHOD_LINE}\n{ORCA_TDDFT_BLOCK}"

COV_RAD = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 34: 1.20, 35: 1.20, 53: 1.39,
}
PT = Chem.GetPeriodicTable()


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _read_xyz_from_nodes(row_1based: int) -> list[tuple[str, float, float, float]]:
    nd = pd.read_csv(CURATED_GDIR / f"{row_1based}_nodes.csv")
    return [
        (PT.GetElementSymbol(int(r.atomic_num)), float(r.x), float(r.y), float(r.z))
        for r in nd.itertuples(index=False)
    ]


def _format_xyz_block(coords: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{sym:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for sym, x, y, z in coords)


def _read_xyz_file(path: Path) -> list[tuple[str, float, float, float]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    n = int(lines[0].strip())
    coords = []
    for line in lines[2 : 2 + n]:
        toks = line.split()
        coords.append((toks[0], float(toks[1]), float(toks[2]), float(toks[3])))
    return coords


def canonicalize_orca_coords(
    coords: list[tuple[str, float, float, float]],
) -> list[tuple[str, float, float, float]]:
    """Round coordinates to the exact 8-decimal precision serialized to ORCA job.inp / input.xyz."""
    return [
        (sym, float(f"{float(x):14.8f}"), float(f"{float(y):14.8f}"), float(f"{float(z):14.8f}"))
        for sym, x, y, z in coords
    ]


def coords_sha256(coords: list[tuple[str, float, float, float]]) -> str:
    canon = canonicalize_orca_coords(coords)
    payload = "\n".join(f"{sym}:{x:.5f},{y:.5f},{z:.5f}" for sym, x, y, z in canon)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_explicit_ez_stereo(
    coords: list[tuple[str, float, float, float]],
    smi: str,
    *,
    min_abs_cos: float = 0.25,
) -> tuple[bool, list[str]]:
    """Verify every explicit E/Z double bond in SMILES matches the 3D heavy-atom geometry."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False, ["invalid_smiles"]
    heavy = [c for c in coords if c[0] != "H"]
    if len(heavy) != mol.GetNumHeavyAtoms():
        return False, ["heavy_atom_count_mismatch"]
    xyz = np.array([[x, y, z] for _, x, y, z in heavy], dtype=float)
    flags: list[str] = []
    explicit_bonds: list[tuple[int, int, str]] = []
    for b in mol.GetBonds():
        st = str(b.GetStereo())
        if st not in ("STEREOE", "STEREOZ"):
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        stereo_atoms = list(b.GetStereoAtoms())
        if len(stereo_atoms) != 2:
            continue
        u, v = stereo_atoms[0], stereo_atoms[1]
        explicit_bonds.append((i, j, st))
        axis = xyz[j] - xyz[i]
        a = np.cross(axis, xyz[u] - xyz[i])
        c = np.cross(axis, xyz[v] - xyz[j])
        na = float(np.linalg.norm(a))
        nc = float(np.linalg.norm(c))
        if na < 1e-8 or nc < 1e-8:
            flags.append(f"{i+1}-{j+1} {st} degenerate")
            continue
        cos = float(np.dot(a, c) / (na * nc))
        if (cos < 0.0) != (st == "STEREOE"):
            flags.append(f"{i+1}-{j+1} {st} flipped(cos={cos:.3f})")
        elif abs(cos) < min_abs_cos:
            flags.append(f"{i+1}-{j+1} {st} twisted(cos={cos:.3f})")

    if explicit_bonds and not flags:
        mol3d = Chem.Mol(mol)
        conf = Chem.Conformer(mol3d.GetNumAtoms())
        for idx, (_, x, y, z) in enumerate(heavy):
            conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
        mol3d.AddConformer(conf, assignId=True)
        Chem.RemoveStereochemistry(mol3d)
        Chem.AssignStereochemistryFrom3D(mol3d)
        for i, j, want_st in explicit_bonds:
            got_st = str(mol3d.GetBondBetweenAtoms(i, j).GetStereo())
            if got_st != want_st:
                flags.append(f"{i+1}-{j+1} rdkit3d({got_st}!={want_st})")

    return (len(flags) == 0), flags


def _xtb_log_verified(log_path: Path, charge: int) -> bool:
    if not log_path.is_file():
        return False
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    return (
        "normal termination of xtb" in txt
        and "GEOMETRY OPTIMIZATION CONVERGED" in txt
        and f"--chrg {charge} --alpb water" in txt
    )


def _clear_stale_xtb_outputs(xtb_dir: Path) -> None:
    for fname in ("xtbopt.xyz", ".xtboptok", "xtb_meta.json", "topo_rejected.txt", "xtb_error.txt"):
        p = xtb_dir / fname
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass


def _xtb_cache_is_valid(
    xtb_dir: Path,
    coords: list[tuple[str, float, float, float]],
    charge: int,
    smi: str,
) -> list[tuple[str, float, float, float]] | None:
    """Return verified cached xtbopt coords only when provenance and input coordinates strictly match."""
    opt_xyz = xtb_dir / "xtbopt.xyz"
    in_xyz = xtb_dir / "input.xyz"
    if not (opt_xyz.is_file() and in_xyz.is_file() and opt_xyz.stat().st_size > 0):
        return None
    if not _coords_close(_read_xyz_file(in_xyz), coords, atol=1e-4):
        return None
    meta_path = xtb_dir / "xtb_meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        cand = _read_xyz_file(opt_xyz)
        if (
            meta.get("xtb_ok") is True
            and int(meta.get("returncode", -1)) == 0
            and int(meta.get("charge", 999)) == int(charge)
            and str(meta.get("smi", "")) == str(smi)
            and meta.get("input_coords_sha256") == coords_sha256(coords)
            and meta.get("opt_coords_sha256") == coords_sha256(cand)
        ):
            return cand
        return None
    # Legacy cache compatibility: require verified normal-termination xtb.log and no rejection sentinel
    if (xtb_dir / "topo_rejected.txt").is_file():
        return None
    if not _xtb_log_verified(xtb_dir / "xtb.log", charge):
        return None
    return _read_xyz_file(opt_xyz)


def _run_xtb_in_tempdir(
    *,
    tag: str,
    charge: int,
    coords: list[tuple[str, float, float, float]],
    smi: str,
    xtb_dir: Path,
) -> tuple[list[tuple[str, float, float, float]] | None, str]:
    """Run GFN2-xTB in an isolated TemporaryDirectory so failed runs can never reuse stale xtbopt.xyz."""
    xtb_dir.mkdir(parents=True, exist_ok=True)
    _clear_stale_xtb_outputs(xtb_dir)
    canon_in = canonicalize_orca_coords(coords)
    in_xyz = xtb_dir / "input.xyz"
    in_xyz.write_text(f"{len(canon_in)}\n{tag} q={charge}\n{_format_xyz_block(canon_in)}\n", encoding="utf-8")

    env = _clean_env()
    env["OMP_NUM_THREADS"] = "2"
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        tmp_in = tmp_dir / "input.xyz"
        shutil.copyfile(in_xyz, tmp_in)
        cmd = [XTB_EXE, str(tmp_in), "--opt", "--chrg", str(charge), "--alpb", "water"]
        try:
            proc = subprocess.run(cmd, cwd=tmp_str, capture_output=True, text=True, timeout=300, env=env)
        except Exception as exc:
            (xtb_dir / "xtb_error.txt").write_text(str(exc), encoding="utf-8")
            return None, f"fallback_xtb_exception:{exc}"

        log_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        (xtb_dir / "xtb.log").write_text(log_text, encoding="utf-8")

        tmp_opt = tmp_dir / "xtbopt.xyz"
        tmp_ok = tmp_dir / ".xtboptok"
        if proc.returncode != 0:
            return None, f"fallback_xtb_failed_rc_{proc.returncode}"
        if not tmp_ok.is_file() or not tmp_opt.is_file() or tmp_opt.stat().st_size == 0:
            return None, "fallback_xtb_missing_xtboptok"
        if "normal termination of xtb" not in log_text:
            return None, "fallback_xtb_abnormal_log"

        cand = _read_xyz_file(tmp_opt)
        if len(cand) != len(coords):
            return None, f"fallback_xtb_natoms_mismatch({len(cand)}!={len(coords)})"

        # Temporarily hold candidate coordinates in memory; caller validates topology/H/EZ before publishing.
        return cand, "ok"


def _publish_verified_xtb_output(
    *,
    xtb_dir: Path,
    coords_in: list[tuple[str, float, float, float]],
    coords_opt: list[tuple[str, float, float, float]],
    charge: int,
    smi: str,
    tag: str,
) -> None:
    canon_opt = canonicalize_orca_coords(coords_opt)
    (xtb_dir / "xtbopt.xyz").write_text(
        f"{len(canon_opt)}\n{tag} q={charge} xtb_opt\n{_format_xyz_block(canon_opt)}\n",
        encoding="utf-8",
    )
    (xtb_dir / ".xtboptok").write_text("ok\n", encoding="utf-8")
    meta = {
        "schema_version": 1,
        "tag": str(tag),
        "charge": int(charge),
        "smi": str(smi),
        "returncode": 0,
        "xtb_ok": True,
        "input_coords_sha256": coords_sha256(coords_in),
        "opt_coords_sha256": coords_sha256(canon_opt),
    }
    (xtb_dir / "xtb_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def build_input_manifest(
    *,
    can_smiles: str,
    species_kind: str,
    charge: int,
    multiplicity: int,
    coords: list[tuple[str, float, float, float]],
    xtb_requested: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "can_smiles": str(can_smiles),
        "species_kind": str(species_kind),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "natoms": int(len(coords)),
        "atom_symbols": [c[0] for c in coords],
        "input_coords_sha256": coords_sha256(coords),
        "method_signature": ORCA_METHOD_SIGNATURE,
        "xtb_requested": bool(xtb_requested),
    }


def input_manifest_digest(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_echoed_orca_input(text: str) -> tuple[str, int, int, list[tuple[str, float, float, float]]] | None:
    """Parse echoed method lines, (charge, multiplicity), and coordinates from job.out."""
    lines = [t.strip() for t in re.findall(r"^\|\s*\d+>(.*)$", text, re.M)]
    if not lines:
        return None
    begin = next((i for i, t in enumerate(lines) if t.lower().startswith("* xyz ")), None)
    if begin is None:
        return None
    try:
        end = lines.index("*", begin + 1)
    except ValueError:
        return None
    hdr = lines[begin].split()
    if len(hdr) < 4:
        return None
    q, mult = int(hdr[2]), int(hdr[3])
    coords: list[tuple[str, float, float, float]] = []
    for raw in lines[begin + 1 : end]:
        p = raw.split()
        if len(p) >= 4:
            coords.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    method_norm = " ".join(" ".join(lines[:begin]).split())
    method_norm = re.sub(r"%maxcore\s+\d+", "", method_norm).strip()
    method_norm = " ".join(method_norm.split())
    return method_norm, q, mult, coords


def _coords_close(
    a: list[tuple[str, float, float, float]],
    b: list[tuple[str, float, float, float]],
    atol: float = 1e-4,
) -> bool:
    if len(a) != len(b):
        return False
    if [c[0] for c in a] != [c[0] for c in b]:
        return False
    xa = np.array([[x, y, z] for _, x, y, z in a], dtype=float)
    xb = np.array([[x, y, z] for _, x, y, z in b], dtype=float)
    return bool(np.allclose(xa, xb, atol=atol, rtol=0.0))


def _expected_method_norm() -> str:
    return " ".join(ORCA_METHOD_SIGNATURE.split())


def check_heavy_bond_pairs_basic(
    coords: list[tuple[str, float, float, float]],
    smi: str,
) -> tuple[bool, list[str], list[str]]:
    """Exact heavy-atom element order and bond-pair set check (blocks rewired/cyclized graphs)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False, ["invalid_smiles"], []
    expected_syms = [a.GetSymbol() for a in mol.GetAtoms()]
    heavy = [c for c in coords if c[0] != "H"]
    if [c[0] for c in heavy] != expected_syms:
        return False, ["element_order_mismatch"], []
    pos = np.array([[x, y, z] for _, x, y, z in heavy], dtype=float)
    radii = np.array([COV_RAD.get(a.GetAtomicNum(), 0.77) for a in mol.GetAtoms()], dtype=float)
    dmat = cdist(pos, pos)
    valid = dmat < (radii[:, None] + radii[None, :] + 0.35)
    contacts = {tuple(p) for p in np.argwhere(np.triu(valid, 1))}
    bonds = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    added = [f"{expected_syms[i]}{i+1}-{expected_syms[j]}{j+1}({dmat[i, j]:.4f}A)" for i, j in sorted(contacts - bonds)]
    missing = [f"{expected_syms[i]}{i+1}-{expected_syms[j]}{j+1}({dmat[i, j]:.4f}A)" for i, j in sorted(bonds - contacts)]
    return (len(added) == 0 and len(missing) == 0), added, missing


def verify_and_load_cache(
    job_dir: Path,
    manifest: dict[str, Any],
    requested_coords: list[tuple[str, float, float, float]],
) -> tuple[dict[str, Any], bool, str] | None:
    """Strictly verify cached ORCA job.out against input manifest and echoed geometry.

    Returns (feats, xtb_ok, xtb_status) on verified hit, or None on any mismatch.
    """
    out_path = job_dir / "job.out"
    if not out_path.is_file():
        return None
    txt = out_path.read_text(encoding="utf-8", errors="ignore")
    if (
        "ORCA TERMINATED NORMALLY" not in txt
        or "SCF CONVERGED AFTER" not in txt
        or "ORCA sTD-DFT CALCULATION" not in txt
    ):
        return None

    echoed = parse_echoed_orca_input(txt)
    if echoed is None:
        return None
    method_norm, eq_q, eq_mult, eq_coords = echoed
    if method_norm != _expected_method_norm():
        return None
    if eq_q != manifest["charge"] or eq_mult != manifest["multiplicity"]:
        return None
    if [c[0] for c in eq_coords] != manifest["atom_symbols"]:
        return None

    req_digest = input_manifest_digest(manifest)
    manifest_path = job_dir / "cache_manifest.json"
    xtb_dir = job_dir / "xtb_opt"

    if manifest_path.is_file():
        try:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if saved.get("input_digest") != req_digest:
            return None
        if saved.get("final_coords_sha256") != coords_sha256(eq_coords):
            return None
        xtb_ok = bool(saved.get("xtb_ok", False))
        xtb_status = str(saved.get("xtb_status", "not_requested"))
    else:
        # Legacy one-time verification (only accepts if exact coordinates & xTB state match on disk)
        if manifest["xtb_requested"]:
            in_xyz = xtb_dir / "input.xyz"
            opt_xyz = xtb_dir / "xtbopt.xyz"
            if not in_xyz.is_file():
                return None
            in_coords = _read_xyz_file(in_xyz)
            if not _coords_close(in_coords, requested_coords, atol=1e-4):
                return None
            if opt_xyz.is_file() and _coords_close(_read_xyz_file(opt_xyz), eq_coords, atol=1e-4):
                xtb_ok = True
                xtb_status = "xtb_optimized"
            elif _coords_close(in_coords, eq_coords, atol=1e-4):
                xtb_ok = False
                xtb_status = (
                    "fallback_open_input_topo_rejected"
                    if (xtb_dir / "topo_rejected.txt").is_file()
                    else "fallback_input_unoptimized"
                )
            else:
                return None
        else:
            if not _coords_close(eq_coords, requested_coords, atol=1e-4):
                return None
            xtb_ok = False
            xtb_status = "not_requested"

        # Backfill verified manifest atomically
        save_cache_manifest(
            job_dir=job_dir,
            manifest=manifest,
            final_coords=eq_coords,
            xtb_ok=xtb_ok,
            xtb_status=xtb_status,
            orca_out_text=txt,
        )

    if manifest.get("can_smiles"):
        ez_ok, _ = check_explicit_ez_stereo(eq_coords, str(manifest["can_smiles"]))
        if not ez_ok:
            return None

    feats = parse_orca_output(txt)
    if not feats:
        return None
    return feats, xtb_ok, xtb_status


def save_cache_manifest(
    *,
    job_dir: Path,
    manifest: dict[str, Any],
    final_coords: list[tuple[str, float, float, float]],
    xtb_ok: bool,
    xtb_status: str,
    orca_out_text: str,
) -> None:
    m_ver = re.search(r"Program Version\s+([0-9.]+)", orca_out_text)
    payload = {
        **manifest,
        "input_digest": input_manifest_digest(manifest),
        "final_coords_sha256": coords_sha256(canonicalize_orca_coords(final_coords)),
        "xtb_ok": bool(xtb_ok),
        "xtb_status": str(xtb_status),
        "orca_version": m_ver.group(1) if m_ver else "unknown",
    }
    (job_dir / "cache_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _xtb_opt_geometry(
    row_1based: int,
    charge: int,
    coords: list[tuple[str, float, float, float]],
    smi: str,
    mol_dir: Path,
) -> tuple[list[tuple[str, float, float, float]], bool, str]:
    xtb_dir = mol_dir / "xtb_opt"
    xtb_dir.mkdir(parents=True, exist_ok=True)

    cached = _xtb_cache_is_valid(xtb_dir, coords, charge, smi)
    if cached is not None:
        ok_t, _, _ = check_heavy_bond_pairs_basic(cached, smi)
        ok_ez, _ = check_explicit_ez_stereo(cached, smi)
        if len(cached) == len(coords) and ok_t and ok_ez:
            return cached, True, "xtb_optimized"

    tag = f"row {row_1based}"
    cand, status = _run_xtb_in_tempdir(tag=tag, charge=charge, coords=coords, smi=smi, xtb_dir=xtb_dir)
    if cand is None:
        return coords, False, status

    ok_t, added, missing = check_heavy_bond_pairs_basic(cand, smi)
    ok_ez, ez_flags = check_explicit_ez_stereo(cand, smi)
    if ok_t and ok_ez:
        _publish_verified_xtb_output(
            xtb_dir=xtb_dir, coords_in=coords, coords_opt=cand, charge=charge, smi=smi, tag=tag
        )
        return canonicalize_orca_coords(cand), True, "xtb_optimized"

    (xtb_dir / "xtbopt_rejected.xyz").write_text(
        f"{len(cand)}\n{tag} q={charge} rejected\n{_format_xyz_block(cand)}\n",
        encoding="utf-8",
    )
    (xtb_dir / "topo_rejected.txt").write_text(
        f"Rejected xtbopt: added={added}, missing={missing}, ez={ez_flags}\n",
        encoding="utf-8",
    )
    return coords, False, "fallback_open_input_topo_rejected"


def parse_orca_output(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    out: dict[str, Any] = {}

    # 1. Electric dipole absorption spectrum
    elec_states: list[tuple[int, float, float, float]] = []
    vel_fosc: dict[int, float] = {}
    mode = None
    for line in lines:
        if "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS" in line:
            mode = "elec"
            continue
        if "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS" in line:
            mode = "vel"
            continue
        if mode == "elec":
            m = re.match(r"^\s*\d+-\S+\s*->\s*(\d+)-\S+\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", line)
            if m:
                elec_states.append((int(m.group(1)), float(m.group(2)), float(m.group(4)), float(m.group(5))))
            elif elec_states and line.strip() == "":
                mode = None
        elif mode == "vel":
            m = re.match(r"^\s*\d+-\S+\s*->\s*(\d+)-\S+\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", line)
            if m:
                vel_fosc[int(m.group(1))] = float(m.group(5))
            elif vel_fosc and line.strip() == "":
                mode = None

    if not elec_states:
        return {}

    elec_states.sort(key=lambda s: s[1])
    s1 = elec_states[0]
    vis = [s for s in elec_states if 240.0 <= s[2] <= 1200.0] or elec_states
    bright_05 = [s for s in vis if s[3] >= 0.05]
    bright_15 = [s for s in vis if s[3] >= 0.15]
    brightest = max(vis, key=lambda s: s[3])
    first_bright = bright_05[0] if bright_05 else brightest
    first_strong = bright_15[0] if bright_15 else brightest

    e_lo = HC_EV_NM / 1200.0
    e_hi = HC_EV_NM / 240.0
    grid = np.linspace(e_lo, e_hi, 1200, dtype=np.float64)
    energies = np.asarray([s[1] for s in elec_states], dtype=np.float64)
    osc = np.asarray([max(0.0, s[3]) for s in elec_states], dtype=np.float64)
    if float(osc.sum()) > 1e-12:
        diff = grid[:, None] - energies[None, :]
        spec = np.sum(osc[None, :] * np.exp(-0.5 * (diff / 0.30) ** 2), axis=1)
        max_spec = float(spec.max())
        prominent = [
            k for k in range(1, len(spec) - 1)
            if spec[k] >= spec[k - 1] and spec[k] > spec[k + 1] and spec[k] >= 0.25 * max_spec
        ]
        best_idx = prominent[0] if prominent else int(np.argmax(spec))
        spec_ev = float(grid[best_idx])
        spec_nm = float(HC_EV_NM / spec_ev)
        spec_max_idx = int(np.argmax(spec))
        spec_max_ev = float(grid[spec_max_idx])
        spec_max_nm = float(HC_EV_NM / spec_max_ev)
    else:
        spec_ev, spec_nm = float(s1[1]), float(s1[2])
        spec_max_ev, spec_max_nm = spec_ev, spec_nm

    w_osc = np.asarray([max(0.0, s[3]) for s in vis], dtype=np.float64)
    e_vis = np.asarray([s[1] for s in vis], dtype=np.float64)
    sum_f = float(w_osc.sum())
    fw_ev = float(np.sum(w_osc * e_vis) / sum_f) if sum_f > 1e-8 else float(first_bright[1])

    out.update(
        {
            "stddft_s1_ev": float(s1[1]),
            "stddft_s1_nm": float(s1[2]),
            "stddft_s1_f": float(s1[3]),
            "stddft_first_bright_ev": float(first_bright[1]),
            "stddft_first_bright_nm": float(first_bright[2]),
            "stddft_first_bright_f": float(first_bright[3]),
            "stddft_first_strong_ev": float(first_strong[1]),
            "stddft_first_strong_nm": float(first_strong[2]),
            "stddft_first_strong_f": float(first_strong[3]),
            "stddft_bright_ev": float(brightest[1]),
            "stddft_bright_nm": float(brightest[2]),
            "stddft_bright_f": float(brightest[3]),
            "stddft_spec_peak_ev": float(spec_ev),
            "stddft_spec_peak_nm": float(spec_nm),
            "stddft_spec_max_ev": float(spec_max_ev),
            "stddft_spec_max_nm": float(spec_max_nm),
            "stddft_f_weighted_ev": float(fw_ev),
            "stddft_f_weighted_nm": float(HC_EV_NM / max(fw_ev, 1e-3)),
            "stddft_sum_f_vis": float(sum_f),
            "stddft_n_states_vis": float(len(vis)),
        }
    )

    if len(elec_states) >= 2:
        s2 = elec_states[1]
        out["stddft_s2_ev"] = float(s2[1])
        out["stddft_s2_f"] = float(s2[3])
        out["stddft_s2_s1_gap_ev"] = float(max(0.0, s2[1] - s1[1]))
    else:
        out["stddft_s2_ev"] = float(s1[1])
        out["stddft_s2_f"] = float(s1[3])
        out["stddft_s2_s1_gap_ev"] = 0.0

    fv = vel_fosc.get(first_bright[0])
    out["stddft_fL_fV_ratio"] = float(np.clip(first_bright[3] / fv, 0.0, 10.0)) if (fv and fv > 1e-4) else 1.0

    # 2. Ground-state ORBITAL ENERGIES
    occ_ev: list[float] = []
    vir_ev: list[float] = []
    in_orb = False
    for line in lines:
        if "ORBITAL ENERGIES" in line:
            in_orb = True
            occ_ev.clear()
            vir_ev.clear()
            continue
        if in_orb:
            if line.strip().startswith("NO ") or line.strip().startswith("---"):
                continue
            m = re.match(r"^\s*\d+\s+([0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", line)
            if m:
                occ = float(m.group(1))
                ev = float(m.group(3))
                if occ > 0.5:
                    occ_ev.append(ev)
                else:
                    vir_ev.append(ev)
            elif occ_ev and vir_ev and (line.strip() == "" or line.startswith("*")):
                in_orb = False

    if occ_ev and vir_ev:
        homo = occ_ev[-1]
        lumo = vir_ev[0]
        gap = max(1e-4, lumo - homo)
        mu = 0.5 * (homo + lumo)
        out["orca_qc_homo_ev"] = float(homo)
        out["orca_qc_lumo_ev"] = float(lumo)
        out["orca_qc_gap_ev"] = float(gap)
        out["orca_qc_gap_nm"] = float(HC_EV_NM / gap)
        out["orca_qc_cdft_mu_ev"] = float(mu)
        out["orca_qc_cdft_eta_ev"] = float(gap)
        out["orca_qc_cdft_omega_ev"] = float((mu * mu) / (2.0 * gap))
        if len(occ_ev) >= 2:
            out["orca_qc_homo1_ev"] = float(occ_ev[-2])
            out["orca_qc_homo_homo1_gap_ev"] = float(homo - occ_ev[-2])
        if len(vir_ev) >= 2:
            out["orca_qc_lumo1_ev"] = float(vir_ev[1])
            out["orca_qc_lumo1_lumo_gap_ev"] = float(vir_ev[1] - lumo)

    # 3. Dipole moment & SCF energy
    for line in lines:
        if "Magnitude (Debye)" in line:
            m = re.search(r"([-0-9.]+)\s*$", line.strip())
            if m:
                out["orca_qc_dipole_debye"] = float(m.group(1))
        elif line.startswith("FINAL SINGLE POINT ENERGY"):
            toks = line.split()
            try:
                out["orca_qc_scf_energy_hartree"] = float(toks[-1])
            except ValueError:
                pass

    return out


def _cleanup_orca_scratch(mol_dir: Path) -> None:
    """Keep job.inp, job.out, job.property.txt, cache_manifest.json; remove large scratch."""
    keep = {"job.inp", "job.out", "job.property.txt", "cache_manifest.json"}
    for p in mol_dir.iterdir():
        if p.is_file() and p.name not in keep:
            try:
                p.unlink()
            except OSError:
                pass


def run_molecule(job: dict[str, Any]) -> dict[str, Any]:
    rep_row = int(job["rep_row"])
    charge = int(job["charge"])
    can_smiles = str(job["can_smiles"])
    raw_smi = str(job.get("raw_smiles", can_smiles))
    coords = job["coords"]
    mol_dir = WORK_DIR / f"mol_{rep_row:03d}"
    mol_dir.mkdir(parents=True, exist_ok=True)

    # Determine whether xTB reoptimization is needed (only if legacy cross-charge row not yet synced)
    xtb_requested = False
    if rep_row in CHARGE_GEOM_ROWS:
        # If curate_dataset already synced true-charge xtbopt.xyz into curated nodes, verify directly
        xtb_opt_file = mol_dir / "xtb_opt" / "xtbopt.xyz"
        if not (xtb_opt_file.is_file() and _coords_close(_read_xyz_file(xtb_opt_file), coords, atol=1e-4)):
            xtb_requested = True

    manifest = build_input_manifest(
        can_smiles=can_smiles,
        species_kind="parent",
        charge=charge,
        multiplicity=1,
        coords=coords,
        xtb_requested=xtb_requested,
    )

    cached = verify_and_load_cache(mol_dir, manifest, coords)
    if cached is not None:
        feats, xtb_ok, xtb_status = cached
        return {
            **job,
            "status": "cached",
            "elapsed_s": 0.0,
            "xtb_reopt": xtb_ok,
            "xtb_status": xtb_status,
            "feats": feats,
        }

    xtb_ok = False
    xtb_status = "not_requested"
    final_coords = coords
    if xtb_requested:
        final_coords, xtb_ok, xtb_status = _xtb_opt_geometry(rep_row, charge, coords, raw_smi, mol_dir)

    # Block broken/rewired topologies or flipped E/Z stereo BEFORE invoking ORCA
    ok_topo, added, missing = check_heavy_bond_pairs_basic(final_coords, raw_smi)
    ok_ez, ez_flags = check_explicit_ez_stereo(final_coords, raw_smi)
    if not ok_topo or not ok_ez:
        return {
            **job,
            "status": f"blocked_topology:added={added},missing={missing},ez={ez_flags}",
            "elapsed_s": 0.0,
            "xtb_reopt": xtb_ok,
            "xtb_status": xtb_status,
            "feats": {},
        }

    inp_path = mol_dir / "job.inp"
    out_path = mol_dir / "job.out"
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
            cwd=str(mol_dir),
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
                job_dir=mol_dir,
                manifest=manifest,
                final_coords=final_coords,
                xtb_ok=xtb_ok,
                xtb_status=xtb_status,
                orca_out_text=full_txt,
            )
            _cleanup_orca_scratch(mol_dir)
            return {
                **job,
                "status": "ok",
                "elapsed_s": dt,
                "xtb_reopt": xtb_ok,
                "xtb_status": xtb_status,
                "feats": feats,
            }
        return {
            **job,
            "status": f"failed_rc_{proc.returncode}",
            "elapsed_s": dt,
            "xtb_reopt": xtb_ok,
            "xtb_status": xtb_status,
            "feats": {},
        }
    except subprocess.TimeoutExpired:
        dt = time.time() - t0
        return {**job, "status": "timeout", "elapsed_s": dt, "xtb_reopt": xtb_ok, "xtb_status": xtb_status, "feats": {}}
    except Exception as exc:
        dt = time.time() - t0
        return {**job, "status": f"error:{exc}", "elapsed_s": dt, "xtb_reopt": xtb_ok, "xtb_status": xtb_status, "feats": {}}


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CURATED_CSV)
    assert len(df) == 134

    can_to_rows: dict[str, list[int]] = {}
    can_to_charge: dict[str, int] = {}
    for idx in range(len(df)):
        dr = idx + 1
        smi = df.at[idx, "Pre-binding SMILES"]
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol)
        can_to_rows.setdefault(can, []).append(dr)
        can_to_charge[can] = Chem.GetFormalCharge(mol)

    jobs: list[dict[str, Any]] = []
    for can, rows in can_to_rows.items():
        rep = rows[0]
        # Prefer existing mol_XXX directory if one of the duplicate rows already owns it
        for r in rows:
            if (WORK_DIR / f"mol_{r:03d}" / "job.out").is_file():
                rep = r
                break
        coords = _read_xyz_from_nodes(rep)
        jobs.append(
            {
                "can_smiles": can,
                "raw_smiles": df.at[rep - 1, "Pre-binding SMILES"],
                "rep_row": rep,
                "all_rows": rows,
                "charge": can_to_charge[can],
                "natoms": len(coords),
                "coords": coords,
            }
        )

    jobs.sort(key=lambda j: j["natoms"], reverse=True)
    print(f"=== ORCA 6.1.1 sTD-DFT BATCH | {len(jobs)} unique molecules -> {len(df)} rows | workers={MAX_WORKERS} ===", flush=True)

    t_start = time.time()
    completed = 0
    results_by_can: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_molecule, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            completed += 1
            can = res["can_smiles"]
            results_by_can[can] = res
            feats = res["feats"]
            rep = res["rep_row"]
            obs = float(df.at[rep - 1, "Pre-binding Absorption Peak"])
            elapsed_wall = time.time() - t_start
            s1 = feats.get("stddft_s1_nm", float("nan"))
            fb = feats.get("stddft_first_bright_nm", float("nan"))
            bf = feats.get("stddft_bright_nm", float("nan"))
            print(
                f"[{completed:3d}/{len(jobs)}] Row {rep:3d} (rows={res['all_rows']}, nat={res['natoms']:2d}, q={res['charge']:+d}) "
                f"{res['status']:7s} {res['elapsed_s']:5.1f}s (wall={elapsed_wall/60:4.1f}m) | "
                f"obs={obs:5.0f} | S1={s1:5.1f} | FB={fb:5.1f} | MAXF={bf:5.1f}",
                flush=True,
            )
            summary_rows.append(
                {
                    "rep_row": rep,
                    "all_rows": ",".join(map(str, res["all_rows"])),
                    "charge": res["charge"],
                    "natoms": res["natoms"],
                    "status": res["status"],
                    "xtb_reopt": res["xtb_reopt"],
                    "xtb_status": res.get("xtb_status", "not_requested"),
                    "elapsed_s": round(res["elapsed_s"], 2),
                    "obs_nm": obs,
                    "stddft_s1_nm": s1,
                    "stddft_first_bright_nm": fb,
                    "stddft_bright_nm": bf,
                    "stddft_spec_peak_nm": feats.get("stddft_spec_peak_nm", float("nan")),
                    "orca_qc_gap_ev": feats.get("orca_qc_gap_ev", float("nan")),
                }
            )
            if completed % 10 == 0 or completed == len(jobs):
                pd.DataFrame(summary_rows).sort_values("rep_row").to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    total_wall = time.time() - t_start
    n_ok = sum(1 for r in results_by_can.values() if r["status"] in ("ok", "cached") and r["feats"])
    print(f"\n=== BATCH DONE in {total_wall/60:.2f} min | succeeded={n_ok}/{len(jobs)} ===", flush=True)
    assert n_ok == len(jobs), f"Parent ORCA failures: {[r['rep_row'] for r in results_by_can.values() if not r['feats']]}"

    all_feat_keys = sorted({k for r in results_by_can.values() for k in r["feats"].keys()})
    merged = df.copy()
    for k in all_feat_keys:
        merged[k] = np.nan

    for idx in range(len(merged)):
        can = Chem.MolToSmiles(Chem.MolFromSmiles(merged.at[idx, "Pre-binding SMILES"]))
        feats = results_by_can[can]["feats"]
        for k, v in feats.items():
            merged.at[idx, k] = v

    merged.to_csv(OUT_DATASET, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT_DATASET} (shape={merged.shape}, added {len(all_feat_keys)} excited-state/ORCA columns)", flush=True)

    # Official curated 10-fold molecule-grouped CV plan (aligned with formal nested CV)
    y_nm = merged["Pre-binding Absorption Peak"].to_numpy(dtype=float)
    y_ev = HC_EV_NM / y_nm
    groups = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in merged["Pre-binding SMILES"]])
    plan = build_nested_cv_plan(
        y=y_nm, groups=groups, outer_folds=10, inner_folds=5,
        task="regression", grouped=True, stratify_regression=True, seed=42,
    )
    folds = np.zeros(len(merged), dtype=int)
    for f in plan:
        folds[f.outer_test_idx] = f.outer_fold

    print("\n=== FULL-134 EXCITED-STATE PHYSICS DIAGNOSTIC (OFFICIAL CURATED 10-FOLD MOLECULE CV) ===")
    for col in ["stddft_s1_nm", "stddft_first_bright_nm", "stddft_first_strong_nm", "stddft_bright_nm", "stddft_spec_peak_nm", "stddft_spec_max_nm", "stddft_f_weighted_nm"]:
        x_nm = merged[col].to_numpy(dtype=float)
        mask = np.isfinite(x_nm)
        if mask.sum() < 10:
            continue
        x_ev = HC_EV_NM / x_nm
        r_ev = float(np.corrcoef(x_ev[mask], y_ev[mask])[0, 1])
        r_nm = float(np.corrcoef(x_nm[mask], y_nm[mask])[0, 1])
        pred_nm = np.full_like(y_nm, np.nan)
        for k in range(1, 11):
            tr = (folds != k) & mask
            te = (folds == k) & mask
            coef = np.polyfit(x_ev[tr], y_ev[tr], 1)
            pe = np.polyval(coef, x_ev[te])
            pred_nm[te] = HC_EV_NM / np.clip(pe, 0.5, 10.0)
        mae = mean_absolute_error(y_nm[mask], pred_nm[mask])
        rmse = root_mean_squared_error(y_nm[mask], pred_nm[mask])
        r2 = r2_score(y_nm[mask], pred_nm[mask])
        raw_mae = mean_absolute_error(y_nm[mask], x_nm[mask])
        print(f"  {col:24s} (n={int(mask.sum()):3d}) | r_ev={r_ev:.4f} r_nm={r_nm:.4f} | raw_MAE={raw_mae:5.1f} | 1D-OOF: MAE={mae:5.2f} RMSE={rmse:5.2f} R2={r2:.4f}")


if __name__ == "__main__":
    main()
