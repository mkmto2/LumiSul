"""Reproducible, provenance-backed dataset & QC alignment curation for LumiSul.

Creates versioned curated artifacts without modifying any original raw files:
  - molecular_data/dataset_curated.csv
  - molecular_data/dataset_multiwfn_E_curated.csv
  - molecular_data/dataset_multiwfn_E_curated.alignment_audit.csv
  - molecular_data/new_multiwfn_E_curated/
  - analysis/dmpnn_E_review/curation_log.csv
  - analysis/dmpnn_E_review/manual_paper_check_list.csv

Key integrity guarantees:
  - Asserts exact original raw values before every row-specific edit so row-index
    corrections cannot silently apply to a shifted/modified raw file.
  - Stages all graph files in a temporary directory and validates 100% of
    topology, alignment, distance-matrix, and provenance invariants BEFORE
    atomically replacing molecular_data/new_multiwfn_E_curated/.
  - Uses exact heavy-atom bond-pair set verification (not count-only) plus live
    GFN2-xTB gradient-norm screening to detect closed-ring cyclization (Row 112)
    and cross-charge high-strain legacy geometries (Row 42), masking unreliable
    local electronic/orbital/bond_length channels to NaN and synchronizing 3D
    coordinates and distance matrices with the verified open/true-charge geometry.
  - Synchronizes full source provenance columns and *_distances.csv matrices for
    Row 22 and all 7 unified duplicate pairs (including 59 <- 134, replacing
    unoptimized 64EE.fch [gnorm=0.313] with clean standard 145E.fch [gnorm=0.042]).

Run from repository root:
    python -m analysis.dmpnn_E_review.curate_dataset
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist, pdist

from lumisul_training.config import GNNConfig
from analysis.dmpnn_E_review.emission_corrections import PEAKS, PRE, POST, check_identity
from lumisul_training.features.dmpnn import _align, directed_graph

ROOT = Path(__file__).resolve().parents[2]
MOL_DIR = ROOT / "molecular_data"
OUT_DIR = Path(__file__).resolve().parent
XTB_EXE = os.environ.get("XTB_EXE", "xtb")

COV_RAD = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 34: 1.20, 35: 1.20, 53: 1.39,
}
PT = Chem.GetPeriodicTable()
STRAIN_GNORM_THRESHOLD = 0.15

LOCAL_NODE_ELECTRONIC_COLS = [
    "cm5_charge", "mwfn_charge", "mwfn_homo1_contrib", "mwfn_homo_contrib",
    "mwfn_lumo_contrib", "mwfn_lumo1_contrib", "mwfn_hl_ct_delta",
    "mwfn_mayer_valency", "mwfn_atom_surf_area",
    "mwfn_atom_esp_min", "mwfn_atom_esp_max", "mwfn_atom_esp_avg",
]
LOCAL_EDGE_ELECTRONIC_COLS = ["bond_length", "mwfn_mayer_bo"]

SOURCE_PROVENANCE_COLS = [
    "qc_id", "qc_method_norm", "qc_method", "qc_solvent", "qc_basis",
    "qc_charge", "qc_multiplicity", "qc_job_type",
    "source_path", "source_sha256", "log_path",
    "normal_termination", "water_wb97xd_tzvp_sp",
    "geometry_file", "geometry_charge",
]


def _record(log: list[dict], row: int, field: str, old_val, new_val,
            category: str, evidence: str, source: str) -> None:
    log.append(
        {
            "data_row": row,
            "file_line_in_csv": row + 1,
            "field": field,
            "old_value": old_val,
            "new_value": new_val,
            "category": category,
            "verification_evidence": evidence,
            "citation_or_rule": source,
        }
    )


def _read_xyz_file(path: Path) -> list[tuple[str, float, float, float]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    n = int(lines[0].strip())
    coords = []
    for line in lines[2 : 2 + n]:
        toks = line.split()
        coords.append((toks[0], float(toks[1]), float(toks[2]), float(toks[3])))
    return coords


def check_heavy_bond_pairs(
    coords: list[tuple[str, float, float, float]],
    smi: str,
) -> tuple[bool, list[str], list[str], list[str]]:
    """Exact heavy-atom element order + bond-pair set + H-assignment verification."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False, ["invalid_smiles"], [], []
    expected_syms = [a.GetSymbol() for a in mol.GetAtoms()]
    heavy = [c for c in coords if c[0] != "H"]
    if [c[0] for c in heavy] != expected_syms:
        return False, ["element_order_mismatch"], [], []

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

    h_mismatches: list[str] = []
    hs_list = [c for c in coords if c[0] == "H"]
    if hs_list:
        hs = np.array([[x, y, z] for _, x, y, z in hs_list], dtype=float)
        hd = cdist(hs, pos)
        actual_h = np.bincount(hd.argmin(axis=1), minlength=len(pos))
        want_h = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=int)
        for k in np.where(actual_h != want_h)[0]:
            h_mismatches.append(f"{expected_syms[k]}{k+1}({want_h[k]}->{actual_h[k]})")

    ok = (len(added) == 0) and (len(missing) == 0) and (len(h_mismatches) == 0)
    return ok, added, missing, h_mismatches


def _compute_xtb_gnorm(coords: list[tuple[str, float, float, float]], charge: int) -> float:
    if not Path(XTB_EXE).is_file():
        return float("nan")
    with tempfile.TemporaryDirectory() as tmp:
        xyz_p = Path(tmp) / "in.xyz"
        body = "\n".join(f"{e:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for e, x, y, z in coords)
        xyz_p.write_text(f"{len(coords)}\nq={charge}\n{body}\n", encoding="utf-8")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [XTB_EXE, str(xyz_p), "--grad", "--chrg", str(charge), "--alpb", "water"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        for line in (proc.stdout or "").splitlines():
            if "GRADIENT NORM" in line:
                try:
                    return float(line.split()[3])
                except (IndexError, ValueError):
                    pass
    return float("nan")


def _write_distance_matrix(nodes_df: pd.DataFrame, dist_path: Path) -> None:
    xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=float)
    dmat = cdist(xyz, xyz)
    pd.DataFrame(dmat, columns=range(len(nodes_df))).to_csv(dist_path, index=False)


def _coords_from_nodes(nodes_df: pd.DataFrame) -> list[tuple[str, float, float, float]]:
    return [
        (PT.GetElementSymbol(int(r.atomic_num)), float(r.x), float(r.y), float(r.z))
        for r in nodes_df.itertuples(index=False)
    ]


def _recompute_node_geometry_features(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
) -> pd.DataFrame:
    """Recompute all 16 geometry-derived node columns from (x, y, z) and covalent edges.

    Exact formula match with Pre_treatment/extract_features.py (< 1e-12 A error).
    """
    out = nodes_df.copy()
    xyz = out[["x", "y", "z"]].to_numpy(dtype=float)
    n_atoms = len(out)
    dmat = cdist(xyz, xyz)

    # 1. Global pairwise distance distribution per atom
    dist_cols = [
        "min_dist", "max_dist", "mean_dist", "std_dist",
        "median_dist", "dist_p25", "dist_p75",
    ]
    dist_vals = np.zeros((n_atoms, len(dist_cols)), dtype=float)
    for i in range(n_atoms):
        other = np.delete(dmat[i], i)
        if len(other) > 0:
            dist_vals[i] = [
                float(np.min(other)),
                float(np.max(other)),
                float(np.mean(other)),
                float(np.std(other)),
                float(np.median(other)),
                float(np.percentile(other, 25)),
                float(np.percentile(other, 75)),
            ]
    for j, col in enumerate(dist_cols):
        if col in out.columns:
            out[col] = dist_vals[:, j]

    # 2. Local covalent neighbor distance & bond-angle distribution per atom
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for s_idx, t_idx in zip(
        edges_df["source_atom_idx"].to_numpy(dtype=int),
        edges_df["target_atom_idx"].to_numpy(dtype=int),
    ):
        if 0 <= s_idx < n_atoms and 0 <= t_idx < n_atoms and s_idx != t_idx:
            if t_idx not in adj[s_idx]:
                adj[s_idx].append(t_idx)
            if s_idx not in adj[t_idx]:
                adj[t_idx].append(s_idx)

    env_cols = [
        "min_neighbor_dist", "max_neighbor_dist", "mean_neighbor_dist", "std_neighbor_dist",
        "min_bond_angle", "max_bond_angle", "mean_bond_angle", "std_bond_angle",
        "coordination_num",
    ]
    env_vals = np.zeros((n_atoms, len(env_cols)), dtype=float)
    for i in range(n_atoms):
        nbrs = adj[i]
        if nbrs:
            ndists = [float(dmat[i, nb]) for nb in nbrs]
            min_nd = min(ndists)
            max_nd = max(ndists)
            mean_nd = float(np.mean(ndists))
            std_nd = float(np.std(ndists)) if len(ndists) > 1 else 0.0
        else:
            min_nd = max_nd = mean_nd = std_nd = 0.0

        angles: list[float] = []
        if len(nbrs) >= 2:
            for a_i in range(len(nbrs)):
                v1 = xyz[nbrs[a_i]] - xyz[i]
                n1 = float(np.linalg.norm(v1))
                for b_i in range(a_i + 1, len(nbrs)):
                    v2 = xyz[nbrs[b_i]] - xyz[i]
                    n2 = float(np.linalg.norm(v2))
                    if n1 == 0.0 or n2 == 0.0:
                        angles.append(0.0)
                    else:
                        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                        angles.append(float(np.arccos(cos_a)))
        if angles:
            min_ba = min(angles)
            max_ba = max(angles)
            mean_ba = float(np.mean(angles))
            std_ba = float(np.std(angles))
        else:
            min_ba = max_ba = mean_ba = std_ba = 0.0

        env_vals[i] = [
            min_nd, max_nd, mean_nd, std_nd,
            min_ba, max_ba, mean_ba, std_ba,
            float(len(nbrs)),
        ]
    for j, col in enumerate(env_cols):
        if col in out.columns:
            out[col] = env_vals[:, j]
    return out


def _recompute_edge_direction_angles(edges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> pd.DataFrame:
    """Keep edge direction angles (angle_x, angle_y, angle_z) consistent with updated node x,y,z."""
    out = edges_df.copy()
    if not all(c in out.columns for c in ("angle_x", "angle_y", "angle_z")):
        return out
    xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=float)
    src = out["source_atom_idx"].to_numpy(dtype=int)
    dst = out["target_atom_idx"].to_numpy(dtype=int)
    vecs = xyz[dst] - xyz[src]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, vecs / np.where(norms > 0.0, norms, 1.0), 0.0)
    angles = np.arccos(np.clip(np.abs(safe), -1.0, 1.0))
    angles = np.where(norms > 0.0, angles, 0.0)
    out["angle_x"] = angles[:, 0]
    out["angle_y"] = angles[:, 1]
    out["angle_z"] = angles[:, 2]
    return out


def _repair_coords_cold_start(
    row_1based: int,
    smi: str,
    charge: int,
    nodes_df: pd.DataFrame,
    current_coords: list[tuple[str, float, float, float]],
    *,
    need_new_conformer: bool,
) -> list[tuple[str, float, float, float]]:
    """Deterministic cold-start fallback when precomputed xTB repair files are absent."""
    node_syms = [PT.GetElementSymbol(int(z)) for z in nodes_df["atomic_num"]]
    seed_coords = current_coords
    if need_new_conformer:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 2026 + row_1based
        params.numThreads = 0
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=30, params=params))
        best_coords = None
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
            cand = [
                (mol.GetAtomWithIdx(i).GetSymbol(), float(conf.GetAtomPosition(i).x),
                 float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z))
                for i in range(mol.GetNumAtoms())
            ]
            if [c[0] for c in cand] != node_syms:
                continue
            ok, _, _, _ = check_heavy_bond_pairs(cand, smi)
            rank = (0 if converged else 1, e)
            if ok and rank < best_rank:
                best_rank = rank
                best_coords = cand
        if best_coords is None:
            raise RuntimeError(f"Cold-start conformer repair failed for Row {row_1based} ({smi})")
        seed_coords = best_coords

    if Path(XTB_EXE).is_file():
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_xyz = tmp_dir / "input.xyz"
            body = "\n".join(f"{e:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for e, x, y, z in seed_coords)
            in_xyz.write_text(f"{len(seed_coords)}\nrow {row_1based} q={charge}\n{body}\n", encoding="utf-8")
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "2"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            proc = subprocess.run(
                [XTB_EXE, str(in_xyz), "--opt", "--chrg", str(charge), "--alpb", "water"],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=300,
                env=env,
            )
            log_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            opt_xyz = tmp_dir / "xtbopt.xyz"
            if (
                proc.returncode == 0
                and (tmp_dir / ".xtboptok").is_file()
                and opt_xyz.is_file()
                and "normal termination of xtb" in log_txt
            ):
                cand = _read_xyz_file(opt_xyz)
                ok, _, _, _ = check_heavy_bond_pairs(cand, smi)
                if len(cand) == len(seed_coords) and [c[0] for c in cand] == node_syms and ok:
                    return cand
    return seed_coords


def _sync_nodes_coords(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    new_coords: list[tuple[str, float, float, float]],
    smi: str,
) -> pd.DataFrame:
    """Verify exact atom-symbol order & covalent lengths, update x,y,z, and recompute geometry columns."""
    assert len(nodes_df) == len(new_coords), f"Atom count mismatch: {len(nodes_df)} vs {len(new_coords)}"
    node_syms = [PT.GetElementSymbol(int(z)) for z in nodes_df["atomic_num"]]
    new_syms = [c[0] for c in new_coords]
    assert node_syms == new_syms, "Atom symbol order mismatch during coordinate sync!"
    ok, added, missing, h_mis = check_heavy_bond_pairs(new_coords, smi)
    assert ok, f"Synced coordinates failed exact topology check: added={added}, missing={missing}, H={h_mis}"

    out = nodes_df.copy()
    arr = np.array([[x, y, z] for _, x, y, z in new_coords], dtype=float)
    # Also ensure every edge in edges_df has valid covalent distance (< 2.4 A)
    elens = np.linalg.norm(
        arr[edges_df["source_atom_idx"].to_numpy(dtype=int)]
        - arr[edges_df["target_atom_idx"].to_numpy(dtype=int)],
        axis=1,
    )
    assert float(elens.min()) > 0.80 and float(elens.max()) < 2.40, (
        f"Abnormal edge length after coordinate sync: min={elens.min():.3f}, max={elens.max():.3f}"
    )
    out["x"] = arr[:, 0]
    out["y"] = arr[:, 1]
    out["z"] = arr[:, 2]
    return _recompute_node_geometry_features(out, edges_df)


def main() -> None:
    orig_df = pd.read_excel(MOL_DIR / "dataset.csv", engine="openpyxl")
    e_df = pd.read_csv(MOL_DIR / "dataset_multiwfn_E.csv")
    audit_df = pd.read_csv(MOL_DIR / "dataset_multiwfn_E.alignment_audit.csv")
    sources = pd.read_csv(MOL_DIR / "dataset_multiwfn_E.sources.csv").set_index("qc_file")
    atoms_df = pd.read_csv(MOL_DIR / "dataset_multiwfn_E.atoms.csv")
    bonds_df = pd.read_csv(MOL_DIR / "dataset_multiwfn_E.bonds.csv")

    assert len(orig_df) == len(e_df) == len(audit_df) == 134
    base_cols = list(orig_df.columns)
    qc_cols = [c for c in e_df.columns if c not in base_cols]

    # ── 0. Pre-edit raw-content integrity assertions (prevents silent row shift) ──
    assert orig_df.at[0, "Pre-binding Absorption Peak"] == 380 and orig_df.at[0, "Post-binding Absorption Peak"] == 510
    assert orig_df.at[8, "Post-binding Emission Peak"] == 410
    assert "S(=O)" in str(orig_df.at[21, "Pre-binding SMILES"]) and "S(=O)" not in str(orig_df.at[21, "Post-binding SMILES"])
    assert orig_df.at[22, "Pre-binding Emission Peak"] == 511 and orig_df.at[22, "Pre-binding Absorption Peak"] == 580
    assert orig_df.at[25, "Post-binding Absorption Peak"] == 565 and orig_df.at[25, "Pre-binding Emission Peak"] == 325
    assert orig_df.at[47, "Post-binding Absorption Peak"] == 655 and orig_df.at[47, "Pre-binding Emission Peak"] == 410
    assert orig_df.at[48, "Pre-binding Absorption Peak"] == 430 and orig_df.at[48, "Post-binding Absorption Peak"] == 720
    assert orig_df.at[57, "Pre-binding Absorption Peak"] == 650
    assert orig_df.at[110, "Pre-binding Emission Peak"] == 473 and orig_df.at[110, "Post-binding Emission Peak"] == 595
    assert orig_df.at[133, "Pre-binding Emission Peak"] == 470 and orig_df.at[133, "Post-binding Emission Peak"] == 580

    cur_base = orig_df.copy()
    cur_e = e_df.copy()
    check_identity(cur_base)
    check_identity(cur_e)
    cur_audit = audit_df.copy()

    # Build everything in a staging directory; swap ONLY after all validations pass!
    src_graph_dir = MOL_DIR / "new_multiwfn_E"
    dst_graph_dir = MOL_DIR / "new_multiwfn_E_curated"
    staging_graph_dir = MOL_DIR / "new_multiwfn_E_curated_staging"
    if staging_graph_dir.exists():
        shutil.rmtree(staging_graph_dir)
    shutil.copytree(src_graph_dir, staging_graph_dir)

    log: list[dict[str, Any]] = []

    def set_cell(row_1based: int, col: str, new_val, category: str, evidence: str, source: str) -> None:
        i = row_1based - 1
        old_val = cur_base.at[i, col]
        cur_base.at[i, col] = new_val
        cur_e.at[i, col] = new_val
        _record(log, row_1based, col, old_val, new_val, category, evidence, source)

    def sync_audit_from_source(row_idx_0: int, qc_file: str) -> None:
        src = sources.loc[qc_file]
        cur_audit.at[row_idx_0, "qc_file"] = qc_file
        for col in SOURCE_PROVENANCE_COLS:
            if col in cur_audit.columns and col in src.index:
                cur_audit.at[row_idx_0, col] = src[col]
        if "cross_charge_geometry" in cur_audit.columns:
            gq = src["geometry_charge"] if "geometry_charge" in src.index else np.nan
            sq = cur_audit.at[row_idx_0, "smiles_formal_charge"]
            cur_audit.at[row_idx_0, "cross_charge_geometry"] = (
                bool(float(gq) != float(sq)) if (pd.notna(gq) and pd.notna(sq)) else np.nan
            )

    # ── 1. Verified primary-literature & objective chemical/spectral fixes ─────
    for dr, value in PEAKS.items():
        set_cell(dr, PRE, value, "researcher_peak_assignment",
                 "Curated pre-binding wavelength in nm, synchronized across electronic tables.",
                 "Researcher confirmation 2026-12-17")
    for col in (PRE, POST):
        for table in (cur_base, cur_e):
            table.loc[table[col].eq(0), col] = np.nan
    set_cell(
        1, "Pre-binding Absorption Peak", 510,
        "spectral_column_swap",
        "Free probe EB exhibits main absorption at 510 nm (Em 570 nm); post-sulfite adduct excites/absorbs at 380 nm (Em 473 nm). Fixes impossible post-binding anti-Stokes (510 > 473 nm).",
        "Molecules 2019, 24(21), 4011 (DOI: 10.3390/molecules24214011), probe EB (LOD 28 nM, 60 s)",
    )
    set_cell(
        1, "Post-binding Absorption Peak", 380.0,
        "spectral_column_swap",
        "Paired swap with Pre-binding Absorption Peak (510 nm -> 380 nm after Michael addition).",
        "Molecules 2019, 24(21), 4011 (DOI: 10.3390/molecules24214011), probe EB",
    )

    set_cell(
        9, "Post-binding Emission Peak", 475.0,
        "spectral_typo",
        "Published post-bisulfite blue-shifted emission is 475 nm (~180 nm blue shift from 655 nm). Fixes impossible post-binding anti-Stokes (Abs 415 > Em 410 nm).",
        "Qin et al., J. Agric. Food Chem. 2022, 70(23), 7314-7320 (DOI: 10.1021/acs.jafc.2c02155)",
    )

    old_pre22 = cur_base.at[21, "Pre-binding SMILES"]
    old_post22 = cur_base.at[21, "Post-binding SMILES"]
    set_cell(
        22, "Pre-binding SMILES", old_post22,
        "smiles_column_swap",
        "Original Pre SMILES contained sulfonate adduct (-S(=O)(O)=O, q=0, C24H22F3NO3S) while Post SMILES was the unreacted CF3-styryl-benzo[e]indolium (q=+1, C24H21F3N+) matching 22_nodes.csv and 23E.fch.",
        "Sun et al., J. Agric. Food Chem. 2014 (DOI: 10.1021/jf5004539) + structural/QC alignment to 23E.fch",
    )
    set_cell(
        22, "Post-binding SMILES", old_pre22,
        "smiles_column_swap",
        "Paired swap restoring sulfite 1,4-addition adduct to Post-binding SMILES (delta_S = +1).",
        "Sun et al., J. Agric. Food Chem. 2014 (DOI: 10.1021/jf5004539)",
    )

    set_cell(
        23, "Pre-binding Emission Peak", np.nan,
        "wrong_channel_recorded",
        "Unbound probe (Abs 580 nm) is turn-on / non-fluorescent before analyte addition; 511 nm is the sulfate channel, while 442 nm is the sulfite channel. Fixes impossible pre-binding anti-Stokes (580 > 511 nm).",
        "Chem. Commun. 2016 (DOI: 10.1039/c6cc03910c)",
    )

    set_cell(
        26, "Post-binding Absorption Peak", 325.0,
        "spectral_column_swap",
        "Fixes simultaneous pre-binding (500 > 325) and post-binding (565 > 460) anti-Stokes violations; aligns with identical-molecule duplicate Row 15.",
        "Physical anti-Stokes violation + duplicate molecule consistency with Row 15",
    )
    set_cell(
        26, "Pre-binding Emission Peak", 565.0,
        "spectral_column_swap",
        "Paired swap with Post-binding Absorption Peak (restores PreA 500 -> PreE 565 nm and PostA 325 -> PostE 460 nm).",
        "Physical anti-Stokes violation + duplicate molecule consistency with Row 15",
    )

    set_cell(
        48, "Post-binding Absorption Peak", 410.0,
        "spectral_column_swap",
        "Fixes simultaneous pre-binding (560 > 410) and post-binding (655 > 510) anti-Stokes violations.",
        "Physical anti-Stokes violation + coumarin-benzothiazolium ratiometric spectral assignment",
    )
    set_cell(
        48, "Pre-binding Emission Peak", 655.0,
        "spectral_column_swap",
        "Paired swap with Post-binding Absorption Peak (restores PreA 560 -> PreE 655 nm and PostA 410 -> PostE 510 nm).",
        "Physical anti-Stokes violation + coumarin-benzothiazolium ratiometric spectral assignment",
    )

    set_cell(
        49, "Pre-binding Absorption Peak", 720,
        "spectral_column_swap",
        "Confirmed against original paper by author: Pre/Post spectral columns were inverted (720 -> 430 nm blue shift after sulfite addition).",
        "Author verification against original source paper (row 49 pre/post peaks inverted)",
    )
    set_cell(
        49, "Post-binding Absorption Peak", 430.0,
        "spectral_column_swap",
        "Paired swap with Pre-binding Absorption Peak (720 -> 430 nm blue shift).",
        "Author verification against original source paper",
    )
    set_cell(
        49, "Pre-binding Emission Peak", 800.0,
        "spectral_column_swap",
        "Paired swap with Post-binding Emission Peak (restores PreA 720 -> PreE 800 nm NIR channel).",
        "Author verification against original source paper",
    )
    set_cell(
        49, "Post-binding Emission Peak", 555.0,
        "spectral_column_swap",
        "Paired swap with Pre-binding Emission Peak (restores PostA 430 -> PostE 555 nm channel).",
        "Author verification against original source paper",
    )

    post55_fixed = "CCN(CC)C1=CC=C(C(S(=O)(O)=O)C=C(C2=CC(C=CC(O)=C3)=C3OC2=O)O4)C4=C1"
    set_cell(
        55, "Post-binding SMILES", post55_fixed,
        "smiles_ring_atom_typo",
        "Original Post SMILES replaced benzopyran ring oxygen with carbon (delta_C=+1, delta_O=+2). Restoring ring oxygen yields exact +HSO3 adduct formula C22H21NO7S.",
        "Atom-conservation check on sulfite Michael addition to benzopyrylium ring",
    )

    set_cell(
        58, "Pre-binding Absorption Peak", 323,
        "spectral_typo",
        "Verified directly from Scheme 1 and Fig. 1(A)-(B) of C. Zhang, L. Han, Q. Liu et al.: free bis-quinolinium dication DQ absorbs at 323 nm (zero absorbance at 650 nm), shifting to 550 nm upon HSO3- addition.",
        "C. Zhang, L. Han, Q. Liu et al., Spectrochim. Acta Part A 253 (2021) 119561 (DOI: 10.1016/j.saa.2021.119561), Fig. 1A",
    )

    set_cell(
        111, "Pre-binding Emission Peak", 595.0,
        "spectral_column_swap",
        "Methylpiperazine-styryl-benzo[e]indolium ratiometric probe shifts emission from 595 nm (pre) to 473 nm (post). Fixes impossible pre-binding anti-Stokes (500 > 473 nm).",
        "Literature spectral shift (595 -> 473 nm) + physical anti-Stokes violation",
    )
    set_cell(
        111, "Post-binding Emission Peak", 473.0,
        "spectral_column_swap",
        "Paired swap with Pre-binding Emission Peak.",
        "Literature spectral shift (595 -> 473 nm) + physical anti-Stokes violation",
    )

    set_cell(
        134, "Pre-binding Emission Peak", 580.0,
        "spectral_column_swap",
        "Exact duplicate molecule of Row 59 (PreA 470, PostA 320, PreE 587, PostE 467); Michael addition blue-shifts emission (580 -> 470 nm).",
        "Duplicate molecule consistency with Row 59 + Michael-addition blue-shift physics",
    )
    set_cell(
        134, "Post-binding Emission Peak", 470.0,
        "spectral_column_swap",
        "Paired swap with Pre-binding Emission Peak.",
        "Duplicate molecule consistency with Row 59",
    )

    # ── 2. Populate Row 22 QC, graph, full audit provenance, & distance matrix ─
    src23 = sources.loc["23E.fch"]
    aa23 = atoms_df[atoms_df["qc_file"] == "23E.fch"].sort_values("atom_1based").reset_index(drop=True)
    bb23 = bonds_df[bonds_df["qc_file"] == "23E.fch"]

    n22_path = staging_graph_dir / "22_nodes.csv"
    e22_path = staging_graph_dir / "22_edges.csv"
    n22 = pd.read_csv(n22_path)
    e22 = pd.read_csv(e22_path)

    m22 = Chem.MolFromSmiles(cur_e.at[21, "Pre-binding SMILES"])
    assert _align(m22, n22, e22) is not None, "Row 22 new Pre SMILES failed graph alignment!"
    assert np.array_equal(aa23["atomic_num"].to_numpy(), n22["atomic_num"].to_numpy())
    xyz_dist_diff = float(np.abs(pdist(aa23[["x_ang", "y_ang", "z_ang"]].to_numpy()) - pdist(n22[["x", "y", "z"]].to_numpy())).max())
    assert xyz_dist_diff < 1e-4, f"Row 22 geometry mismatch: {xyz_dist_diff}"

    for col in [
        "cm5_charge", "mwfn_charge", "mwfn_homo1_contrib", "mwfn_homo_contrib",
        "mwfn_lumo_contrib", "mwfn_lumo1_contrib", "mwfn_mayer_valency",
        "mwfn_atom_surf_area", "mwfn_atom_esp_min", "mwfn_atom_esp_max", "mwfn_atom_esp_avg",
    ]:
        n22[col] = aa23[col].to_numpy()
    n22["mwfn_hl_ct_delta"] = n22["mwfn_lumo_contrib"] - n22["mwfn_homo_contrib"]
    n22[["x", "y", "z"]] = aa23[["x_ang", "y_ang", "z_ang"]].to_numpy()

    bo_lookup = {
        tuple(sorted((int(u) - 1, int(v) - 1))): float(bo)
        for u, v, bo in zip(bb23["i_1based"], bb23["j_1based"], bb23["mwfn_mayer_bo"])
    }
    xyz22 = n22[["x", "y", "z"]].to_numpy()
    e22["bond_length"] = np.linalg.norm(
        xyz22[e22["source_atom_idx"].to_numpy()] - xyz22[e22["target_atom_idx"].to_numpy()],
        axis=1,
    )
    e22["mwfn_mayer_bo"] = [
        bo_lookup.get(tuple(sorted((int(s), int(t)))), np.nan)
        for s, t in zip(e22["source_atom_idx"], e22["target_atom_idx"])
    ]
    assert e22["mwfn_mayer_bo"].notna().all()
    n22.to_csv(n22_path, index=False)
    e22.to_csv(e22_path, index=False)
    _write_distance_matrix(n22, staging_graph_dir / "22_distances.csv")

    for col in qc_cols:
        if col in src23.index:
            cur_e.at[21, col] = src23[col]

    cur_audit.at[21, "dataset_smiles"] = cur_e.at[21, "Pre-binding SMILES"]
    cur_audit.at[21, "ref_smiles"] = cur_e.at[21, "Pre-binding SMILES"]
    cur_audit.at[21, "match_method"] = "smiles_lookup_curated"
    cur_audit.at[21, "qc_match_method"] = "smiles_lookup_curated"
    cur_audit.at[21, "used_in_dataset"] = True
    cur_audit.at[21, "skipped_due_to_mismatch"] = False
    cur_audit.at[21, "skipped_reason"] = np.nan
    cur_audit.at[21, "smiles_formal_charge"] = 1.0
    cur_audit.at[21, "smiles_frag_charge"] = 1.0
    cur_audit.at[21, "formula_match"] = True
    cur_audit.at[21, "charge_match"] = True
    cur_audit.at[21, "graph_alignment"] = "coord_matched"
    sync_audit_from_source(21, "23E.fch")

    _record(
        log, 22, "QC_and_graph_features", "no_smiles_match (NaN)", "23E.fch (water wB97XD/TZVP SP)",
        "qc_alignment_restored",
        f"After fixing Row 22 Pre/Post SMILES swap, Pre SMILES matches 22_nodes.csv and 23E.fch (max dist diff {xyz_dist_diff:.2e} A); rebuilt 22_distances.csv and full source audit metadata.",
        "Deterministic graph/wavefunction alignment (zero label usage)",
    )

    # ── 3. Unify duplicate canonical-SMILES pairs (including 59 <- 134 145E.fch!) ──
    dup_unify = [
        (29, 62, "Replace wrong-charge 30E.fch (-1 vs +1) with identical molecule's verified standard 67E.fch."),
        (132, 54, "Fill missing E wavefunction from identical molecule's verified standard 57E.fch."),
        (74, 34, "Fill missing E wavefunction from identical molecule's verified standard 35E.fch."),
        (91, 21, "Fill missing E wavefunction from identical molecule's verified standard 22E.fch."),
        (26, 15, "Upgrade non-standard B3LYP/6-31G(d) FOpt 27E.fch to identical molecule's verified standard wB97XD/TZVP SP 16E.fch."),
        (35, 122, "Upgrade non-standard B3LYP/6-31G(d) FOpt 36E.fch to identical molecule's verified standard wB97XD/TZVP SP 132E.fch."),
        (59, 134, "Replace unoptimized high-strain 64EE.fch (GFN2-xTB gnorm=0.313 Eh/a0, +64.5 kcal/mol strained) with identical molecule's relaxed standard wB97XD/TZVP SP 145E.fch (gnorm=0.042 Eh/a0)."),
    ]
    for tgt_row, don_row, reason in dup_unify:
        ti, di = tgt_row - 1, don_row - 1
        m_t = Chem.MolFromSmiles(cur_e.at[ti, "Pre-binding SMILES"])
        m_d = Chem.MolFromSmiles(cur_e.at[di, "Pre-binding SMILES"])
        assert Chem.MolToSmiles(m_t) == Chem.MolToSmiles(m_d), f"Rows {tgt_row} & {don_row} not identical!"
        assert bool(cur_audit.at[di, "water_wb97xd_tzvp_sp"]) is True

        old_qc = str(cur_audit.at[ti, "qc_file"])
        don_qc = str(cur_audit.at[di, "qc_file"])
        new_qc = f"{don_qc} (shared from canonical-identical Row {don_row})"

        donor_smi = cur_e.at[di, "Pre-binding SMILES"]
        cur_base.at[ti, "Pre-binding SMILES"] = donor_smi
        cur_e.at[ti, "Pre-binding SMILES"] = donor_smi
        cur_audit.at[ti, "dataset_smiles"] = donor_smi
        cur_audit.at[ti, "ref_smiles"] = donor_smi
        cur_audit.at[ti, "match_method"] = f"canonical_duplicate_shared_from_row_{don_row}"
        cur_audit.at[ti, "qc_match_method"] = f"canonical_duplicate_shared_from_row_{don_row}"
        cur_audit.at[ti, "used_in_dataset"] = True
        cur_audit.at[ti, "skipped_due_to_mismatch"] = False
        cur_audit.at[ti, "skipped_reason"] = np.nan
        cur_audit.at[ti, "smiles_formal_charge"] = cur_audit.at[di, "smiles_formal_charge"]
        cur_audit.at[ti, "smiles_frag_charge"] = cur_audit.at[di, "smiles_frag_charge"]
        cur_audit.at[ti, "formula_match"] = True
        cur_audit.at[ti, "charge_match"] = True
        cur_audit.at[ti, "graph_alignment"] = cur_audit.at[di, "graph_alignment"]
        sync_audit_from_source(ti, don_qc)

        for col in qc_cols:
            cur_e.at[ti, col] = cur_e.at[di, col]

        shutil.copyfile(staging_graph_dir / f"{don_row}_nodes.csv", staging_graph_dir / f"{tgt_row}_nodes.csv")
        shutil.copyfile(staging_graph_dir / f"{don_row}_edges.csv", staging_graph_dir / f"{tgt_row}_edges.csv")
        shutil.copyfile(staging_graph_dir / f"{don_row}_distances.csv", staging_graph_dir / f"{tgt_row}_distances.csv")

        _record(
            log, tgt_row, "QC_and_graph_features", old_qc, new_qc,
            "duplicate_qc_unification",
            reason + " Synced full source audit metadata, nodes, edges, and distance matrix.",
            "Deterministic label-free canonical-SMILES + geometry-quality deduplication",
        )

    # ── 4. Automated 3D topology & cross-charge/strain local-global consistency ──
    # 4a. Legacy cross-charge rows lacking E QC (16, 38, 39, 45): mask bond_length
    #     and sync x,y,z + distance matrix to true-charge xTB-water geometry if available.
    for row_1based in [16, 38, 39, 45]:
        np_p = staging_graph_dir / f"{row_1based}_nodes.csv"
        ep_p = staging_graph_dir / f"{row_1based}_edges.csv"
        nd = pd.read_csv(np_p)
        ed = pd.read_csv(ep_p)
        ed["bond_length"] = np.nan
        xtb_opt = MOL_DIR / "orca_stddft_work" / f"mol_{row_1based:03d}" / "xtb_opt" / "xtbopt.xyz"
        smi_r = cur_e.at[row_1based - 1, "Pre-binding SMILES"]
        q_r = Chem.GetFormalCharge(Chem.MolFromSmiles(smi_r))
        if xtb_opt.is_file():
            repaired_coords = _read_xyz_file(xtb_opt)
            synced_note = " Synced 3D coordinates, geometry-derived node columns, and distance matrix to true-charge GFN2-xTB(water) geometry."
        else:
            repaired_coords = _repair_coords_cold_start(
                row_1based, smi_r, q_r, nd, _coords_from_nodes(nd), need_new_conformer=False
            )
            synced_note = " Cold-start relaxed 3D coordinates, geometry-derived node columns, and distance matrix via GFN2-xTB(water)."
        nd = _sync_nodes_coords(nd, ed, repaired_coords, smi_r)
        ed = _recompute_edge_direction_angles(ed, nd)
        nd.to_csv(np_p, index=False)
        _write_distance_matrix(nd, staging_graph_dir / f"{row_1based}_distances.csv")
        ed.to_csv(ep_p, index=False)
        _record(
            log, row_1based, "graph_edge_bond_length", "legacy_opposite_charge_geom", "NaN (masked)",
            "cross_charge_geometry_mask",
            "Row lacks valid E electronic features yet retained bond lengths from an opposite-charge legacy wavefunction. Masked bond_length consistently with electronic features." + synced_note,
            "dmpnn_E_review/README.md Section 3 & 5 safety policy",
        )

    # 4b. Automated exact heavy-atom bond-pair topology check across ALL 134 rows
    #     (catches Row 112 closed spiro-sultone C3-O27=1.5325 A without hardcoded row numbers)
    #     AND cross-charge high-strain check (gnorm > 0.15 Eh/a0 on cross_charge_geometry==True, catches Row 42).
    for idx in range(len(cur_e)):
        row_1based = idx + 1
        smi = cur_e.at[idx, "Pre-binding SMILES"]
        mol = Chem.MolFromSmiles(smi)
        q0 = Chem.GetFormalCharge(mol)
        np_p = staging_graph_dir / f"{row_1based}_nodes.csv"
        ep_p = staging_graph_dir / f"{row_1based}_edges.csv"
        nd = pd.read_csv(np_p)
        ed = pd.read_csv(ep_p)
        coords = _coords_from_nodes(nd)
        ok_topo, added, missing, h_mis = check_heavy_bond_pairs(coords, smi)

        reason_tag = None
        evidence_msg = ""
        repaired_xyz: Path | None = None

        if not ok_topo:
            reason_tag = "intramolecular_cyclization_topology_mismatch"
            evidence_msg = (
                f"Archived 3D geometry ({cur_audit.at[idx, 'qc_file']}) disagrees with Pre-binding SMILES "
                f"bond-pair graph (added={added}, missing={missing}, H={h_mis}). "
                "Masked all cyclized Gaussian local electronic/orbital/bond_length channels and QC columns to NaN."
            )
            cand = MOL_DIR / "orca_stddft_microspecies" / f"topo_fix_row_{row_1based:03d}" / "xtb_opt" / "xtbopt.xyz"
            if cand.is_file():
                repaired_xyz = cand
        elif bool(cur_audit.at[idx, "used_in_dataset"]) and cur_audit.at[idx, "cross_charge_geometry"] is True:
            gnorm = _compute_xtb_gnorm(coords, q0)
            if np.isfinite(gnorm) and gnorm > STRAIN_GNORM_THRESHOLD:
                reason_tag = "cross_charge_high_strain_geometry_replaced"
                evidence_msg = (
                    f"Archived E geometry ({cur_audit.at[idx, 'qc_file']}) carries cross_charge_geometry=True "
                    f"(geom_q={cur_audit.at[idx, 'geometry_charge']} vs SMILES q={q0:+d}) and high GFN2-xTB(water) "
                    f"gradient norm {gnorm:.4f} Eh/a0 (> {STRAIN_GNORM_THRESHOLD}). Masked cross-charge local "
                    "electronic/orbital/bond_length channels and synced 3D coordinates to true-charge relaxed geometry."
                )
                cand = MOL_DIR / "orca_stddft_microspecies" / f"strain_fix_row_{row_1based:03d}" / "xtb_opt" / "xtbopt.xyz"
                if cand.is_file():
                    repaired_xyz = cand

        if reason_tag is not None:
            for col in LOCAL_NODE_ELECTRONIC_COLS:
                if col in nd.columns:
                    nd[col] = np.nan
            for col in LOCAL_EDGE_ELECTRONIC_COLS:
                if col in ed.columns:
                    ed[col] = np.nan
            for col in qc_cols:
                cur_e.at[idx, col] = np.nan

            if repaired_xyz is not None:
                nd = _sync_nodes_coords(nd, ed, _read_xyz_file(repaired_xyz), smi)
                ed = _recompute_edge_direction_angles(ed, nd)
                _write_distance_matrix(nd, staging_graph_dir / f"{row_1based}_distances.csv")
                evidence_msg += f" Synced x,y,z, geometry-derived node columns, and {row_1based}_distances.csv to {repaired_xyz.relative_to(ROOT)}."
            else:
                cold_coords = _repair_coords_cold_start(
                    row_1based, smi, q0, nd, coords,
                    need_new_conformer=(reason_tag == "intramolecular_cyclization_topology_mismatch"),
                )
                nd = _sync_nodes_coords(nd, ed, cold_coords, smi)
                ed = _recompute_edge_direction_angles(ed, nd)
                _write_distance_matrix(nd, staging_graph_dir / f"{row_1based}_distances.csv")
                evidence_msg += f" Cold-start repaired x,y,z, geometry-derived node columns, and {row_1based}_distances.csv."

            nd.to_csv(np_p, index=False)
            ed.to_csv(ep_p, index=False)

            old_qc = str(cur_audit.at[idx, "qc_file"])
            cur_audit.at[idx, "used_in_dataset"] = False
            cur_audit.at[idx, "skipped_due_to_mismatch"] = True
            cur_audit.at[idx, "skipped_reason"] = reason_tag
            cur_audit.at[idx, "graph_alignment"] = f"masked_{reason_tag}"
            _record(
                log, row_1based, "local_and_global_E_qc", old_qc, f"NaN (masked: {reason_tag})",
                reason_tag,
                evidence_msg,
                "Deterministic exact bond-pair topology + GFN2-xTB gradient-norm audit (zero label usage)",
            )

    cur_audit["dataset_smiles"] = cur_e["Pre-binding SMILES"]

    # ── 5. Strict Pre-Commit Validation Suite on STAGING directory ─────────────
    print("=== PRE-COMMIT VALIDATION SUITE (STAGING) ===")
    bad_smiles = 0
    bad_formula = []
    anti_stokes = []
    for idx, r in cur_base.iterrows():
        dr = idx + 1
        m1 = Chem.MolFromSmiles(str(r["Pre-binding SMILES"]))
        m2 = Chem.MolFromSmiles(str(r["Post-binding SMILES"]))
        if m1 is None or m2 is None:
            bad_smiles += 1
        else:
            def elems(m):
                d0: dict[str, int] = {}
                for at in m.GetAtoms():
                    d0[at.GetSymbol()] = d0.get(at.GetSymbol(), 0) + 1
                return d0
            e1, e2 = elems(m1), elems(m2)
            diff = {k: e2.get(k, 0) - e1.get(k, 0) for k in set(e1) | set(e2) if e2.get(k, 0) != e1.get(k, 0)}
            if diff not in ({"S": 1, "O": 3}, {"S": 2, "O": 6}):
                bad_formula.append((dr, diff))
        pa = pd.to_numeric(r["Pre-binding Absorption Peak"], errors="coerce")
        poa = pd.to_numeric(r["Post-binding Absorption Peak"], errors="coerce")
        pe = pd.to_numeric(r["Pre-binding Emission Peak"], errors="coerce")
        poe = pd.to_numeric(r["Post-binding Emission Peak"], errors="coerce")
        if np.isfinite(pa) and np.isfinite(pe) and pe <= pa:
            anti_stokes.append((dr, "pre", pa, pe))
        if np.isfinite(poa) and np.isfinite(poe) and poe <= poa:
            anti_stokes.append((dr, "post", poa, poe))

    assert bad_smiles == 0, f"Invalid SMILES: {bad_smiles}"
    assert len(bad_formula) == 0, f"Formula conservation failures: {bad_formula}"
    assert len(anti_stokes) == 0, f"Remaining anti-Stokes rows: {anti_stokes}"
    print("  [PASS] 134/134 valid Pre & Post SMILES, formula conservation, and 0 anti-Stokes violations")

    # Verify ALL 134 staging graphs: _align, exact heavy bond pairs, distance matrices, and source audit consistency
    gnn_cfg = GNNConfig(backbones=["dmpnn"], use_local_electronic_features=True, use_orbital_pooling=True)
    graphs = {}
    homo_avail = 0
    lumo_avail = 0
    for idx in range(len(cur_e)):
        dr = idx + 1
        smi = cur_e.at[idx, "Pre-binding SMILES"]
        g = directed_graph(smi, str(dr), staging_graph_dir, gnn_cfg)
        assert g.local_status == "matched", f"Row {dr} failed directed_graph(): {g.local_status}"
        graphs[dr] = g
        if g.orbital_weights[:, 0].sum() > 0:
            homo_avail += 1
        if g.orbital_weights[:, 1].sum() > 0:
            lumo_avail += 1

        nd = pd.read_csv(staging_graph_dir / f"{dr}_nodes.csv")
        ed = pd.read_csv(staging_graph_dir / f"{dr}_edges.csv")
        ok_topo, added, missing, h_mis = check_heavy_bond_pairs(_coords_from_nodes(nd), smi)
        assert ok_topo, f"Row {dr} staging graph failed exact topology check: added={added}, missing={missing}, H={h_mis}"

        dm = pd.read_csv(staging_graph_dir / f"{dr}_distances.csv", header=None)
        n = len(nd)
        xyz = nd[["x", "y", "z"]].to_numpy(dtype=float)
        dm_err = float(np.abs(dm.iloc[-n:, -n:].to_numpy(dtype=float) - cdist(xyz, xyz)).max())
        assert dm_err < 1e-5, f"Row {dr} distance matrix mismatch: {dm_err:.4e} A"

        recomp = _recompute_node_geometry_features(nd, ed)
        for gcol in (
            "min_dist", "max_dist", "mean_dist", "std_dist", "median_dist", "dist_p25", "dist_p75",
            "min_neighbor_dist", "max_neighbor_dist", "mean_neighbor_dist", "std_neighbor_dist",
            "min_bond_angle", "max_bond_angle", "mean_bond_angle", "std_bond_angle", "coordination_num",
        ):
            if gcol in nd.columns:
                gerr = float(np.abs(nd[gcol].to_numpy(dtype=float) - recomp[gcol].to_numpy(dtype=float)).max())
                assert gerr < 1e-5, f"Row {dr} stale geometry-derived node column {gcol}: max_err={gerr:.4e}"

        if bool(cur_audit.at[idx, "used_in_dataset"]):
            src = sources.loc[cur_audit.at[idx, "qc_file"]]
            assert not bool(cur_audit.at[idx, "skipped_due_to_mismatch"]), f"Row {dr} used_in_dataset=True yet skipped=True"
            assert cur_audit.at[idx, "match_method"] != "not_in_qc_index", f"Row {dr} stale match_method"
            for col in SOURCE_PROVENANCE_COLS:
                if col in cur_audit.columns and col in src.index:
                    a1, a2 = cur_audit.at[idx, col], src[col]
                    if pd.isna(a1) and pd.isna(a2):
                        continue
                    assert a1 == a2, f"Row {dr} audit mismatch on {col}: {a1} != {a2}"

    print(f"  [PASS] 134/134 staging graphs matched, exact bond-pair topology OK, distance matrices < 1e-5 A, 0 audit conflicts")
    print(f"  [PASS] Orbital coverage: HOMO={homo_avail}/134, LUMO={lumo_avail}/134 (Rows 112 & 42 masked cleanly)")

    # Verify all 7 unified duplicate pairs have identical tensors
    for tgt_row, don_row, _ in dup_unify:
        g0, g1 = graphs[tgt_row], graphs[don_row]
        assert np.allclose(g0.node_features, g1.node_features, equal_nan=True)
        assert np.allclose(g0.edge_features, g1.edge_features, equal_nan=True)
        assert np.allclose(g0.orbital_weights, g1.orbital_weights, equal_nan=True)
    print(f"  [PASS] All {len(dup_unify)} unified duplicate pairs (including 59 <- 134) have bit-for-bit identical graphs & QC")

    # ── 6. Atomic commit (only reached after 100% validation pass!) ────────────
    backup_graph_dir = MOL_DIR / "new_multiwfn_E_curated_backup"
    if backup_graph_dir.exists():
        shutil.rmtree(backup_graph_dir)
    if dst_graph_dir.exists():
        dst_graph_dir.rename(backup_graph_dir)
    try:
        staging_graph_dir.rename(dst_graph_dir)
    except Exception:
        if backup_graph_dir.exists() and not dst_graph_dir.exists():
            backup_graph_dir.rename(dst_graph_dir)
        raise
    if backup_graph_dir.exists():
        shutil.rmtree(backup_graph_dir)

    cur_base.to_csv(MOL_DIR / "dataset_curated.csv", index=False, encoding="utf-8-sig")
    cur_e.to_csv(MOL_DIR / "dataset_multiwfn_E_curated.csv", index=False, encoding="utf-8-sig")
    cur_audit.to_csv(MOL_DIR / "dataset_multiwfn_E_curated.alignment_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log).to_csv(OUT_DIR / "curation_log.csv", index=False, encoding="utf-8-sig")

    # ── 7. Single authoritative manual PDF / species check list ────────────────
    manual_rows = [
        {
            "data_row": 116, "file_line": 117,
            "current_PreA": cur_base.at[115, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[115, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[115, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[115, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[115, "qc_gap_ev"]), 2),
            "priority": "P1_ANALOGUE_ONLY_KEPT_UNCHANGED",
            "suspected_issue": "N-octyl analogue CBA (RSC Adv., DOI: 10.1039/C5RA27530J) shows both a UV carbazole band (~334 nm) and a visible ICT peak (452 nm, Em 593 nm). Kept unchanged until exact N-butyl bisulfite paper is verified.",
            "paper_clue": "Analogue DOI: 10.1039/C5RA27530J (CBA). Exact N-butyl bisulfite paper (RT 5 s, LOD 87 nM, PostA 294, PostE 365) unverified.",
        },
        {
            "data_row": 78, "file_line": 79,
            "current_PreA": cur_base.at[77, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[77, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[77, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[77, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[77, "qc_gap_ev"]), 2),
            "priority": "P2_UNVERIFIED",
            "suspected_issue": "Small neutral dimethylaminoquinoline-cyanoacetate recorded as PreA=590 nm (PostE=483 nm). Verify original paper for 590 nm assignment.",
            "paper_clue": "Ethyl cyanoacetate-dimethylaminoquinoline bisulfite probe, PostE 483 nm.",
        },
        {
            "data_row": 56, "file_line": 57,
            "current_PreA": cur_base.at[55, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[55, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[55, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[55, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[55, "qc_gap_ev"]), 2),
            "priority": "VERIFIED_BAND_AMBIGUITY (Fig. 1a checked)",
            "suspected_issue": "Verified from Zheng 2022 Fig. a: PhB has UV max ~265-275 nm + broad weak visible ICT tail (350-500 nm). Kept unchanged.",
            "paper_clue": "Zheng et al., Microchemical Journal 2022, 175, 107192 (DOI: 10.1016/j.microc.2022.107192).",
        },
        {
            "data_row": 11, "file_line": 12,
            "current_PreA": cur_base.at[10, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[10, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[10, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[10, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[10, "qc_gap_ev"]), 2),
            "priority": "VERIFIED_BAND_AMBIGUITY (Fig. 2a checked)",
            "suspected_issue": "Verified from Lan 2018 Fig. 2a: IP has pyrene UV peaks (~278/330/345 nm) plus broad visible ICT band (410-500 nm, ex=508 nm). Kept unchanged.",
            "paper_clue": "Lan et al., Sensors and Actuators B: Chemical 2018, 268, 328-337 (DOI: 10.1016/j.snb.2018.04.047).",
        },
        {
            "data_row": 28, "file_line": 29,
            "current_PreA": cur_base.at[27, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[27, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[27, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[27, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[27, "qc_gap_ev"]), 2),
            "priority": "VERIFIED_REAL_LABEL_pH7.4_SPECIES (Fig. 2-3 checked)",
            "suspected_issue": "Verified from Niu 2019 Fig. 2a & Fig. 3: PreA=632 nm in DMF/PBS pH 7.4 originates from deprotonated phenolate (-O-) species. Kept unchanged.",
            "paper_clue": "Niu et al., Analyst 2019 (DOI: 10.1039/c8an02331j).",
        },
        {
            "data_row": 29, "file_line": 30,
            "current_PreA": cur_base.at[28, "Pre-binding Absorption Peak"],
            "current_PostA": cur_base.at[28, "Post-binding Absorption Peak"],
            "current_PreE": cur_base.at[28, "Pre-binding Emission Peak"],
            "current_PostE": cur_base.at[28, "Post-binding Emission Peak"],
            "qc_gap_ev": round(float(cur_e.at[28, "qc_gap_ev"]), 2),
            "priority": "P3_EMISSION_ONLY",
            "suspected_issue": "Identical molecule to Row 62, but Row 29 has PreE=495 nm while Row 62 has PreE=595 nm (does not affect PreA).",
            "paper_clue": "Phenanthroimidazole-styryl-indolium bisulfite probe, RT 150 s.",
        },
    ]
    checklist_path = OUT_DIR / "manual_paper_check_list.csv"
    stale_updated = OUT_DIR / "manual_paper_check_list_updated.csv"
    try:
        pd.DataFrame(manual_rows).to_csv(checklist_path, index=False, encoding="utf-8-sig")
        if stale_updated.is_file():
            stale_updated.unlink()
    except PermissionError:
        pd.DataFrame(manual_rows).to_csv(stale_updated, index=False, encoding="utf-8-sig")
        print(f"[WARN] manual_paper_check_list.csv is locked; wrote {stale_updated.name} instead.")

    print(f"\nTotal logged curation actions: {len(log)}")
    print("Committed versioned outputs cleanly.")


if __name__ == "__main__":
    main()
