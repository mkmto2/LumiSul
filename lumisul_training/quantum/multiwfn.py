"""Batch single-point quantum chemistry & Multiwfn electronic feature extractor.

Extracts three physically complementary layers from ground-state single-point
calculations (Gaussian ``.fchk``/``.fch``/``.log``, ORCA/Multiwfn ``.molden``/``.mwfn``/``.wfx``/``.wfn``)
without ever leaking experimental targets:

1. **Molecule-level global descriptors** (merged into ``output_dataset`` CSV and
   automatically discovered by ``--auto-qc-features`` in both Fingerprint/QSAR
   and Hybrid 3D GNN trainers):
   - Pure-Python single-point parsers (zero Multiwfn cost): FMO energies
     (HOMO, LUMO, HOMO-1, LUMO+1, gaps), Koopmans CDFT reactivity indices
     (chemical potential ``mu``, hardness ``eta``, softness, electrophilicity ``omega``),
     dipole magnitude, electronic spatial extent ``<R**2>``, isotropic polarizability,
     and SCF energy (stored for reference, excluded from ``--auto-qc-features``).
   - Multiwfn Function 7 (ADCH / CM5 / Hirshfeld): atomic charge extrema, span,
     mean absolute charge, and charge dispersion.
   - Multiwfn Function 8 (Hirshfeld FMO composition for HOMO-1, HOMO, LUMO, LUMO+1):
     HOMO-LUMO spatial overlap ``S_HL``, charge-transfer index ``CT``, SE(3)-invariant
     HOMO-LUMO centroid distance ``D_HL`` (Angstrom), spatial spreads & ``t``-index
     proxy, delocalization size (IPR), and peak single-atom localization.
   - Multiwfn Function 9 (Mayer bond order & valency): covalent/heavy bond order
     statistics, conjugated bond count/fraction, bond-order alternation (BLA), and
     Mayer valency statistics.
   - Multiwfn Function 12 (Quantitative molecular surface ESP & MPI): vdW volume,
     overall/positive/negative surface areas, ESP min/max/avg/variance, Politzer
     charge balance ``nu`` and internal charge separation ``Pi``, Molecular Polarity
     Index (MPI), and polar/nonpolar surface area fractions.

2. **Atom-level node features** (appended cleanly to ``<output_graph_dir>/*_nodes.csv``
   via 3D coordinate matching with heavy-atom/reordering support):
   - ``mwfn_charge``, ``mwfn_homo1_contrib``, ``mwfn_homo_contrib``, ``mwfn_lumo_contrib``,
     ``mwfn_lumo1_contrib``, ``mwfn_hl_ct_delta``, ``mwfn_mayer_valency``,
     ``mwfn_atom_surf_area``, ``mwfn_atom_esp_min``, ``mwfn_atom_esp_max``,
     ``mwfn_atom_esp_avg``.

3. **Bond-level edge features** (appended cleanly to ``<output_graph_dir>/*_edges.csv``):
   - ``mwfn_mayer_bo`` (Mayer bond order mapped onto each covalent graph edge).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from lumisul_training.data import read_tabular_file
from lumisul_training.quantum.e_inputs import (
    annotate_geometry, discover_e_files, export_sources, refresh_geometry, source_cache, source_info,
)
from lumisul_training.quantum.stddft import (
    HARTREE_TO_EV,
    _compute_fmo_cdft_summary,
    parse_fchk_electronic_features,
    parse_molden_electronic_features,
)
from lumisul_training.runtime import emit_step_result

BOHR_TO_ANGSTROM = 0.529177210903

VALID_MULTIWFN_TASKS = ("charges", "fmo", "bond_order", "surface")
VALID_CHARGE_METHODS = ("adch", "cm5", "hirshfeld")

# Multiwfn 3.8 Function 7 sub-menu codes for atomic charges (with built-in sphericalized densities)
_CHARGE_MENU_CODES: dict[str, str] = {
    "hirshfeld": "1",
    "adch": "11",
    "cm5": "16",
}

ELEMENT_TO_Z: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34,
    "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58,
    "Eu": 63, "Gd": 64, "Tb": 65, "Yb": 70, "Hf": 72, "Ta": 73, "W": 74, "Re": 75,
    "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83,
}
_ELEMENT_LOWER_TO_Z: dict[str, int] = {k.lower(): v for k, v in ELEMENT_TO_Z.items()}
Z_TO_ELEMENT: dict[int, str] = {v: k for k, v in ELEMENT_TO_Z.items()}


def _symbol_to_z(sym: str) -> int:
    return _ELEMENT_LOWER_TO_Z.get(sym.strip().lower(), 0)


def _format_heavy_counts(counts: dict[int, int]) -> str:
    """Format heavy-atom counts (Z > 1) into Hill-like canonical string (C first, then alphabetical)."""
    heavy = {z: int(c) for z, c in counts.items() if z > 1 and int(c) > 0}
    if not heavy:
        return ""
    parts: list[str] = []
    if 6 in heavy:
        parts.append(f"C{heavy[6]}" if heavy[6] > 1 else "C")
    for z in sorted((k for k in heavy if k != 6), key=lambda k: Z_TO_ELEMENT.get(k, f"Z{k}")):
        sym = Z_TO_ELEMENT.get(z, f"Z{z}")
        parts.append(f"{sym}{heavy[z]}" if heavy[z] > 1 else sym)
    return "".join(parts)


def compute_heavy_formula_from_atomic_nums(atomic_nums: list[int] | None) -> tuple[dict[int, int], str]:
    """Return heavy-atom counts (Z > 1) and formatted formula string from QC atomic numbers."""
    if not atomic_nums:
        return {}, ""
    counts: dict[int, int] = {}
    for z in atomic_nums:
        zi = int(z)
        if zi > 1:
            counts[zi] = counts.get(zi, 0) + 1
    return counts, _format_heavy_counts(counts)


def _try_canonicalize_smiles(smiles: str | None) -> str | None:
    if smiles is None:
        return None
    text = str(smiles).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        pass
    return None


def compute_heavy_formulas_from_smiles(smiles: str | None) -> tuple[dict[int, int], dict[int, int], str]:
    """Compute heavy-atom counts for full SMILES and largest organic fragment (handles counterions)."""
    if smiles is None:
        return {}, {}, ""
    text = str(smiles).strip()
    if not text or text.lower() == "nan":
        return {}, {}, ""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return {}, {}, ""
        full_counts: dict[int, int] = {}
        for atom in mol.GetAtoms():
            z = int(atom.GetAtomicNum())
            if z > 1:
                full_counts[z] = full_counts.get(z, 0) + 1

        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) > 1:
            largest = max(frags, key=lambda m: sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1))
            frag_counts: dict[int, int] = {}
            for atom in largest.GetAtoms():
                z = int(atom.GetAtomicNum())
                if z > 1:
                    frag_counts[z] = frag_counts.get(z, 0) + 1
        else:
            frag_counts = dict(full_counts)
        return full_counts, frag_counts, _format_heavy_counts(full_counts)
    except Exception:
        return {}, {}, ""


def check_heavy_formula_match(
    smiles: str | None,
    qc_atomic_nums: list[int] | None,
) -> tuple[bool | None, str, str]:
    """Cross-verify heavy-atom composition between dataset SMILES and QC wavefunction atoms."""
    qc_counts, qc_formula = compute_heavy_formula_from_atomic_nums(qc_atomic_nums)
    full_counts, frag_counts, smi_formula = compute_heavy_formulas_from_smiles(smiles)
    if not qc_counts or not full_counts:
        return None, smi_formula, qc_formula
    matched = (qc_counts == full_counts) or (qc_counts == frag_counts)
    return matched, smi_formula, qc_formula


def _normalize_qc_method(method: str | None) -> str:
    """Normalize Gaussian/ORCA method labels (e.g. ``RB3LYP`` -> ``b3lyp``, ``RwB97XD`` -> ``wb97xd``)."""
    raw = (method or "").strip()
    if not raw:
        return ""
    stripped = re.sub(r"^(?:RO|R|U)(?=[A-Z0-9]|w[bB])", "", raw)
    return re.sub(r"\s+", "", stripped).lower()


def _normalize_qc_basis(basis: str | None) -> str:
    """Normalize basis set label for case- and whitespace-insensitive matching."""
    return re.sub(r"\s+", "", (basis or "").strip()).lower()


def compute_formal_charges_from_smiles(smiles: str | None) -> tuple[int | None, int | None]:
    """Return ``(full_mol_charge, largest_heavy_fragment_charge)`` from SMILES via RDKit."""
    if not smiles:
        return None, None
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None, None
        full_q = int(Chem.GetFormalCharge(mol))
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        largest = max(frags, key=lambda fm: fm.GetNumHeavyAtoms()) if frags else mol
        frag_q = int(Chem.GetFormalCharge(largest))
        return full_q, frag_q
    except Exception:
        return None, None


def check_qc_charge_match(
    smiles: str | None,
    qc_charge: int | None,
) -> tuple[bool | None, int | None, int | None]:
    """Verify whether QC net charge matches SMILES formal charge (full molecule or main organic fragment)."""
    full_q, frag_q = compute_formal_charges_from_smiles(smiles)
    if qc_charge is None or full_q is None:
        return None, full_q, frag_q
    q_int = int(qc_charge)
    matched = (q_int == full_q) or (frag_q is not None and q_int == frag_q)
    return matched, full_q, frag_q


def _auto_detect_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    cols = [str(c) for c in df.columns]
    lower_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in cols:
            return cand
        hit = lower_map.get(cand.strip().lower())
        if hit is not None:
            return hit
    return None


def resolve_qc_id_mapping(
    df: pd.DataFrame,
    id_col: str | None = None,
    smiles_col: str | None = None,
    id_offset: int = 0,
    qc_index_csv: str | Path | None = None,
    qc_index_smiles_col: str | None = None,
    qc_index_start: int = 2,
    sheet_name: int | str = 0,
) -> tuple[list[str], list[str | None], list[str], list[str], list[str]]:
    """Resolve dataset row IDs and link each row to its QC filename ID (supporting external index CSVs like B.csv).

    Returns ``(mol_ids, qc_ids, match_methods, dataset_smiles, ref_smiles)`` aligned with ``df``.
    """
    n_rows = len(df)
    mol_ids: list[str] = []
    for idx in range(n_rows):
        row_num = idx + 1
        if id_col and id_col in df.columns:
            raw_id = df.iloc[idx][id_col]
            if pd.isna(raw_id) or str(raw_id).strip() == "":
                mid = str(row_num)
            elif isinstance(raw_id, (float, np.floating)) and float(raw_id).is_integer():
                mid = str(int(raw_id))
            else:
                mid = str(raw_id).strip()
        else:
            mid = str(row_num)
        mol_ids.append(mid)

    ds_smi_col = smiles_col or _auto_detect_column(
        df, ("Pre-binding SMILES", "SMILES", "smiles", "p", "Post-binding SMILES", "p1")
    )
    dataset_smiles: list[str] = []
    if ds_smi_col and ds_smi_col in df.columns:
        for idx in range(n_rows):
            val = df.iloc[idx][ds_smi_col]
            dataset_smiles.append("" if pd.isna(val) else str(val).strip())
    else:
        dataset_smiles = [""] * n_rows

    if qc_index_csv is None:
        qc_ids: list[str | None] = []
        methods: list[str] = []
        for idx, mid in enumerate(mol_ids):
            if id_offset != 0 and mid.isdigit():
                qc_ids.append(str(int(mid) + int(id_offset)))
                methods.append(f"id_offset_{id_offset:+d}")
            else:
                qc_ids.append(mid)
                methods.append("direct_id")
        return mol_ids, qc_ids, methods, dataset_smiles, [""] * n_rows

    # Read reference index table (e.g., B.csv whose Excel row number 2..N named the QC files)
    ref_df = read_tabular_file(qc_index_csv, sheet_name=sheet_name)
    ref_smi_col = qc_index_smiles_col or _auto_detect_column(
        ref_df, ("p", "Pre-binding SMILES", "SMILES", "smiles", "p1", "Post-binding SMILES")
    )
    if not ref_smi_col or ref_smi_col not in ref_df.columns:
        raise KeyError(
            f"Could not find SMILES column '{qc_index_smiles_col}' in qc_index_csv='{qc_index_csv}'. "
            f"Available columns: {list(ref_df.columns)[:20]}"
        )
    if not ds_smi_col or ds_smi_col not in df.columns:
        raise KeyError(
            f"Using --qc-index-csv requires a SMILES column in --dataset (pass --smiles-col). "
            f"Available columns: {list(df.columns)}"
        )

    # Resolve duplicates by order and structure only, independent of target values.
    ref_records: list[dict[str, Any]] = []
    by_raw: dict[str, list[int]] = {}
    by_canon: dict[str, list[int]] = {}
    for r_idx in range(len(ref_df)):
        raw_val = ref_df.iloc[r_idx][ref_smi_col]
        raw_s = "" if pd.isna(raw_val) else str(raw_val).strip()
        canon_s = _try_canonicalize_smiles(raw_s)
        rec = {
            "ref_pos": r_idx,
            "qc_id": str(int(qc_index_start) + r_idx),
            "raw": raw_s,
            "canon": canon_s,
        }
        ref_records.append(rec)
        if raw_s:
            by_raw.setdefault(raw_s, []).append(r_idx)
        if canon_s:
            by_canon.setdefault(canon_s, []).append(r_idx)

    used_ref_positions: set[int] = set()
    qc_ids = [None] * n_rows
    methods = ["not_in_qc_index"] * n_rows
    ref_smiles_out = [""] * n_rows

    # Pass 1: exact positional SMILES matches (preserves 1-to-1 ordering even with duplicate SMILES)
    ds_canon_list = [_try_canonicalize_smiles(s) for s in dataset_smiles]
    for i in range(min(n_rows, len(ref_records))):
        rec = ref_records[i]
        raw_i = dataset_smiles[i]
        canon_i = ds_canon_list[i]
        if raw_i and (raw_i == rec["raw"] or (canon_i is not None and canon_i == rec["canon"])):
            qc_ids[i] = rec["qc_id"]
            methods[i] = "positional_smiles"
            ref_smiles_out[i] = rec["raw"]
            used_ref_positions.add(i)

    # Pass 2: match reordered/filtered rows in reference order, using unused rows first.
    for i in range(n_rows):
        if qc_ids[i] is not None:
            continue
        raw_i = dataset_smiles[i]
        canon_i = ds_canon_list[i]
        cands = list(by_raw.get(raw_i, [])) if raw_i else []
        method_tag = "smiles_lookup"
        if not cands and canon_i:
            cands = list(by_canon.get(canon_i, []))
            method_tag = "canonical_smiles_lookup"

        if not cands:
            continue

        unused = [c for c in cands if c not in used_ref_positions]
        pool = unused if unused else cands
        chosen = pool[0]

        rec = ref_records[chosen]
        qc_ids[i] = rec["qc_id"]
        methods[i] = method_tag if chosen in unused else f"{method_tag}_shared"
        ref_smiles_out[i] = rec["raw"]
        used_ref_positions.add(chosen)

    return mol_ids, qc_ids, methods, dataset_smiles, ref_smiles_out


# ==============================================================================
# 1. Pure-Python Ground-State Electronic & Coordinate Parsers
# ==============================================================================

def _parse_fchk_array(
    lines: list[str],
    start_idx: int,
    count: int,
    as_int: bool = False,
) -> tuple[list[Any], int]:
    vals: list[Any] = []
    i = start_idx
    n_lines = len(lines)
    cast = int if as_int else float
    while i < n_lines and len(vals) < count:
        for tok in lines[i].split():
            try:
                vals.append(cast(tok))
            except ValueError:
                return vals[:count], i
            if len(vals) >= count:
                break
        i += 1
    return vals[:count], i


def parse_fchk_coordinates(fchk_path: str | Path) -> tuple[list[int], np.ndarray]:
    """Parse atomic numbers and Cartesian coordinates (in Angstroms) from Gaussian ``.fchk``/``.fch``."""
    lines = Path(fchk_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    atomic_nums: list[int] = []
    coords_bohr: list[float] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if line.startswith("Atomic numbers"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                atomic_nums, i = _parse_fchk_array(lines, i + 1, int(m.group(1)), as_int=True)
                continue
        elif line.startswith("Current cartesian coordinates"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                coords_bohr, i = _parse_fchk_array(lines, i + 1, int(m.group(1)), as_int=False)
                continue
        i += 1

    if not coords_bohr or len(coords_bohr) % 3 != 0:
        return atomic_nums, np.zeros((0, 3), dtype=np.float64)
    coords_ang = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3) * BOHR_TO_ANGSTROM
    if len(atomic_nums) != len(coords_ang):
        atomic_nums = [0] * len(coords_ang)
    return atomic_nums, coords_ang


def _parse_fchk_extra_electronic(fchk_path: str | Path) -> dict[str, float]:
    """Parse optional extra ground-state properties (e.g. isotropic polarizability) from ``.fchk``."""
    lines = Path(fchk_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    out: dict[str, float] = {}
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if line.startswith("Polarizability"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                count = int(m.group(1))
                vals, i = _parse_fchk_array(lines, i + 1, count, as_int=False)
                # Gaussian stores lower-triangular 3x3 tensor: xx, xy, yy, xz, yz, zz
                if len(vals) >= 6:
                    xx, yy, zz = float(vals[0]), float(vals[2]), float(vals[5])
                    iso = (xx + yy + zz) / 3.0
                    if math.isfinite(iso) and iso > 0.0:
                        out["qc_polarizability_iso_au"] = float(iso)
                continue
        i += 1
    return out


def _extract_solvent_from_route(route_str: str) -> str:
    """Extract solvent name from a Gaussian route section (returns ``'gas'`` if no SCRF)."""
    text = (route_str or "").strip()
    if not text:
        return ""
    m_solv = re.search(r"solvent\s*=\s*([A-Za-z0-9_.\-]+)", text, re.IGNORECASE)
    if m_solv:
        return m_solv.group(1).strip().lower()
    if re.search(r"\bscrf\b", text, re.IGNORECASE):
        return "water(default)"
    return "gas"


def parse_fchk_metadata(fchk_path: str | Path) -> dict[str, Any]:
    """Parse job type, functional/method, basis set, solvent, charge & multiplicity from ``.fchk``/``.fch``."""
    meta: dict[str, Any] = {
        "qc_job_type": "",
        "qc_method": "",
        "qc_method_norm": "",
        "qc_basis": "",
        "qc_solvent": "",
        "qc_charge": None,
        "qc_multiplicity": None,
    }
    try:
        with Path(fchk_path).open("r", encoding="utf-8", errors="ignore") as fh:
            header_lines: list[str] = []
            for _ in range(250):
                line = fh.readline()
                if not line:
                    break
                header_lines.append(line.rstrip("\r\n"))
                if line.startswith(("Atomic numbers", "Alpha Orbital Energies", "Nuclear charges")):
                    break
    except OSError:
        return meta

    if len(header_lines) >= 2:
        toks = header_lines[1].split()
        if len(toks) >= 1:
            meta["qc_job_type"] = toks[0].strip()
        if len(toks) >= 2:
            meta["qc_method"] = toks[1].strip()
            meta["qc_method_norm"] = _normalize_qc_method(toks[1])
        if len(toks) >= 3:
            meta["qc_basis"] = toks[2].strip()

    route_chunks: list[str] = []
    i = 2
    n_lines = len(header_lines)
    while i < n_lines:
        line = header_lines[i]
        m_q = re.match(r"^Charge\s+I\s+([+-]?\d+)", line)
        if m_q:
            meta["qc_charge"] = int(m_q.group(1))
            i += 1
            continue
        m_m = re.match(r"^Multiplicity\s+I\s+([+-]?\d+)", line)
        if m_m:
            meta["qc_multiplicity"] = int(m_m.group(1))
            i += 1
            continue
        if line.startswith("Route"):
            i += 1
            while i < n_lines:
                nxt = header_lines[i]
                if re.match(r"^[A-Za-z][A-Za-z0-9 /\-()]*\s+[IRC]\s+(?:N=|[+-]?\d)", nxt):
                    break
                route_chunks.append(nxt.strip())
                i += 1
            continue
        i += 1

    if route_chunks:
        route_str = " ".join(c for c in route_chunks if c)
        meta["qc_solvent"] = _extract_solvent_from_route(route_str)
    return meta


def parse_molden_coordinates(molden_path: str | Path) -> tuple[list[int], np.ndarray]:
    """Parse atomic numbers and Cartesian coordinates (in Angstroms) from ``.molden``."""
    lines = Path(molden_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    in_atoms = False
    is_au = False
    atomic_nums: list[int] = []
    coords: list[list[float]] = []

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("["):
            low = s.lower()
            if low.startswith("[atoms]"):
                in_atoms = True
                is_au = ("au" in low or "bohr" in low) and ("angs" not in low)
                continue
            if in_atoms:
                break
            continue
        if not in_atoms:
            continue

        toks = s.split()
        if len(toks) < 6:
            continue
        try:
            z = int(toks[2])
            x = float(toks[3].replace("D", "E").replace("d", "e"))
            y = float(toks[4].replace("D", "E").replace("d", "e"))
            zc = float(toks[5].replace("D", "E").replace("d", "e"))
        except ValueError:
            continue
        atomic_nums.append(z if z > 0 else _symbol_to_z(toks[0]))
        coords.append([x, y, zc])

    if not coords:
        return [], np.zeros((0, 3), dtype=np.float64)
    arr = np.asarray(coords, dtype=np.float64)
    if is_au:
        arr = arr * BOHR_TO_ANGSTROM
    return atomic_nums, arr


def parse_gaussian_log_electronic_features(log_path: str | Path) -> dict[str, float]:
    """Parse final-step FMO, Koopmans CDFT, dipole, ``<R**2>``, polarizability & SCF energy from Gaussian ``.log``."""
    lines = Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()

    scf_energy: float | None = None
    dipole_tot: float | None = None
    spatial_r2: float | None = None
    polar_iso: float | None = None

    alpha_occ: list[float] = []
    alpha_vir: list[float] = []
    beta_occ: list[float] = []
    beta_vir: list[float] = []
    saw_alpha_vir = False
    saw_beta_vir = False

    float_pat = re.compile(r"[+-]?\d+\.\d+")
    scf_pat = re.compile(r"SCF Done:\s*E\([^)]*\)\s*=\s*([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)")
    r2_pat = re.compile(r"<R\*\*2>=\s*([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)")
    dip_tot_pat = re.compile(r"Tot=\s*([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)")
    iso_pol_pat = re.compile(
        r"Isotropic polarizability.*?:\s*([+-]?\d+\.\d+(?:[EeDd][+-]?\d+)?)",
        re.IGNORECASE,
    )

    in_dipole_block = False
    for raw in lines:
        if "Population analysis using the SCF density" in raw:
            alpha_occ, alpha_vir = [], []
            beta_occ, beta_vir = [], []
            saw_alpha_vir = False
            saw_beta_vir = False
            continue

        if "SCF Done:" in raw:
            m = scf_pat.search(raw)
            if m:
                try:
                    scf_energy = float(m.group(1).replace("D", "E").replace("d", "e"))
                except ValueError:
                    pass
            continue

        if "Alpha  occ. eigenvalues --" in raw:
            if saw_alpha_vir:
                alpha_occ, alpha_vir = [], []
                saw_alpha_vir = False
            payload = raw.split("--", 1)[1]
            alpha_occ.extend(float(v) for v in float_pat.findall(payload))
            continue

        if "Alpha virt. eigenvalues --" in raw:
            saw_alpha_vir = True
            payload = raw.split("--", 1)[1]
            alpha_vir.extend(float(v) for v in float_pat.findall(payload))
            continue

        if "Beta  occ. eigenvalues --" in raw:
            if saw_beta_vir:
                beta_occ, beta_vir = [], []
                saw_beta_vir = False
            payload = raw.split("--", 1)[1]
            beta_occ.extend(float(v) for v in float_pat.findall(payload))
            continue

        if "Beta virt. eigenvalues --" in raw:
            saw_beta_vir = True
            payload = raw.split("--", 1)[1]
            beta_vir.extend(float(v) for v in float_pat.findall(payload))
            continue

        if "Electronic spatial extent" in raw and "<R**2>=" in raw:
            m = r2_pat.search(raw)
            if m:
                try:
                    spatial_r2 = float(m.group(1).replace("D", "E").replace("d", "e"))
                except ValueError:
                    pass
            continue

        if "Dipole moment (field-independent basis" in raw:
            in_dipole_block = True
            continue

        if in_dipole_block:
            m = dip_tot_pat.search(raw)
            if m:
                try:
                    dipole_tot = float(m.group(1).replace("D", "E").replace("d", "e"))
                except ValueError:
                    pass
                in_dipole_block = False
            elif raw.strip() and not raw.lstrip().startswith("X="):
                in_dipole_block = False
            continue

        if "Isotropic polarizability" in raw:
            m = iso_pol_pat.search(raw)
            if m:
                try:
                    val = float(m.group(1).replace("D", "E").replace("d", "e"))
                    if math.isfinite(val) and val > 0.0:
                        polar_iso = val
                except ValueError:
                    pass

    occ_ev = [v * HARTREE_TO_EV for v in alpha_occ] + [v * HARTREE_TO_EV for v in beta_occ]
    vir_ev = [v * HARTREE_TO_EV for v in alpha_vir] + [v * HARTREE_TO_EV for v in beta_vir]
    out = _compute_fmo_cdft_summary(occ_ev, vir_ev)
    if dipole_tot is not None and math.isfinite(dipole_tot):
        out["qc_dipole_debye"] = float(dipole_tot)
    if spatial_r2 is not None and math.isfinite(spatial_r2) and spatial_r2 > 0.0:
        out["qc_spatial_extent_r2"] = float(spatial_r2)
    if polar_iso is not None and math.isfinite(polar_iso):
        out["qc_polarizability_iso_au"] = float(polar_iso)
    if scf_energy is not None and math.isfinite(scf_energy):
        out["qc_scf_energy_hartree"] = float(scf_energy)
    return out


def parse_gaussian_log_coordinates(log_path: str | Path) -> tuple[list[int], np.ndarray]:
    """Parse final Standard/Input orientation atomic numbers & Angstrom coordinates from Gaussian ``.log``."""
    lines = Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    last_z: list[int] = []
    last_xyz: list[list[float]] = []

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if "Standard orientation:" in lines[i] or "Input orientation:" in lines[i]:
            sep_count = 0
            i += 1
            while i < n_lines and sep_count < 2:
                if lines[i].strip().startswith("-----"):
                    sep_count += 1
                i += 1
            cur_z: list[int] = []
            cur_xyz: list[list[float]] = []
            while i < n_lines and not lines[i].strip().startswith("-----"):
                toks = lines[i].split()
                if len(toks) >= 6:
                    try:
                        z = int(toks[1])
                        x, y, zc = float(toks[3]), float(toks[4]), float(toks[5])
                        cur_z.append(z)
                        cur_xyz.append([x, y, zc])
                    except ValueError:
                        pass
                i += 1
            if cur_z:
                last_z = cur_z
                last_xyz = cur_xyz
            continue
        i += 1

    if not last_xyz:
        return [], np.zeros((0, 3), dtype=np.float64)
    return last_z, np.asarray(last_xyz, dtype=np.float64)


def parse_gaussian_log_metadata(log_path: str | Path) -> dict[str, Any]:
    """Parse functional/method, basis set, solvent, charge & multiplicity from Gaussian ``.log``."""
    meta: dict[str, Any] = {
        "qc_job_type": "",
        "qc_method": "",
        "qc_method_norm": "",
        "qc_basis": "",
        "qc_solvent": "",
        "qc_charge": None,
        "qc_multiplicity": None,
    }
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return meta

    route_parts: list[str] = []
    in_route = False
    for raw in lines[:600]:
        s = raw.strip()
        if not in_route and s.startswith("#"):
            in_route = True
            route_parts.append(s)
            continue
        if in_route:
            if s.startswith("-----") or not s:
                in_route = False
            else:
                route_parts.append(s)
        if meta["qc_charge"] is None:
            m_cm = re.search(r"Charge\s*=\s*([+-]?\d+)\s+Multiplicity\s*=\s*(\d+)", raw)
            if m_cm:
                meta["qc_charge"] = int(m_cm.group(1))
                meta["qc_multiplicity"] = int(m_cm.group(2))
        if route_parts and not in_route and meta["qc_charge"] is not None:
            break

    if route_parts:
        route_str = " ".join(route_parts)
        meta["qc_solvent"] = _extract_solvent_from_route(route_str)
        m_mb = re.search(
            r"(?:^|\s)([A-Za-z0-9_\-]+)\s*/\s*([A-Za-z0-9_\-+*,()]+)",
            route_str,
        )
        if m_mb:
            meta["qc_method"] = m_mb.group(1).strip()
            meta["qc_method_norm"] = _normalize_qc_method(meta["qc_method"])
            meta["qc_basis"] = m_mb.group(2).strip()
    return meta


# ==============================================================================
# 2. Multiwfn 3.8 Output Parsers (Functions 7, 8, 9, 12)
# ==============================================================================

def parse_chg_file(chg_path: str | Path) -> tuple[list[int], np.ndarray, dict[int, float]]:
    """Parse Multiwfn exported ``.chg`` file (``Elem X Y Z Charge`` in Angstroms)."""
    lines = Path(chg_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    atomic_nums: list[int] = []
    coords: list[list[float]] = []
    charges: dict[int, float] = {}

    atom_idx = 0
    for raw in lines:
        toks = raw.strip().split()
        if len(toks) < 5:
            continue
        try:
            x = float(toks[1])
            y = float(toks[2])
            z = float(toks[3])
            q = float(toks[4])
        except ValueError:
            continue
        atom_idx += 1
        atomic_nums.append(_symbol_to_z(toks[0]))
        coords.append([x, y, z])
        charges[atom_idx] = float(q)

    if not coords:
        return [], np.zeros((0, 3), dtype=np.float64), {}
    return atomic_nums, np.asarray(coords, dtype=np.float64), charges


def parse_multiwfn_charges_stdout(stdout_text: str) -> dict[int, float]:
    """Fallback parser for Multiwfn Function 7 (ADCH / CM5 / Hirshfeld) atomic charges from stdout."""
    charges: dict[int, float] = {}
    patterns = (
        re.compile(
            r"Atom:\s*(\d+)\s*(?:\(?\s*[A-Za-z]{1,2}\s*\)?)\s+Corrected charge:\s*([+-]?\d+\.\d+)"
        ),
        re.compile(
            r"Atom:\s*(\d+)\s*(?:\(?\s*[A-Za-z]{1,2}\s*\)?)\s+(?:ADCH|CM5|Hirshfeld)\s+charge:\s*([+-]?\d+\.\d+)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:ADCH|CM5|Hirshfeld)\s+charge\s+of\s+atom\s+(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s*:\s*([+-]?\d+\.\d+)",
            re.IGNORECASE,
        ),
        re.compile(r"^\s*(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s*:\s*([+-]?\d+\.\d+)\s*$"),
    )

    lines = stdout_text.splitlines()
    for pat in patterns[:3]:
        found: dict[int, float] = {}
        for line in lines:
            m = pat.search(line)
            if m:
                found[int(m.group(1))] = float(m.group(2))
        if found:
            return found

    in_final = False
    for line in lines:
        low = line.lower()
        if "final" in low and "charge" in low:
            in_final = True
            charges.clear()
            continue
        if in_final:
            m = patterns[3].match(line)
            if m:
                charges[int(m.group(1))] = float(m.group(2))
            elif charges and line.strip() and not line.strip().startswith("Total"):
                if "sum of" in low or "dipole" in low:
                    break
    return charges


def parse_multiwfn_fmo_composition(
    stdout_text: str,
    expected_order: tuple[str, ...] = ("homo1", "homo", "lumo", "lumo1"),
) -> dict[str, dict[int, float]]:
    """Parse Multiwfn 3.8 & 2026 Function 8 (Hirshfeld orbital composition) blocks into atom fractions."""
    # Multiwfn 2026.x: " Atom     1(C ) :      0.179 %"
    atom_pat_2026 = re.compile(
        r"^\s*Atom\s+(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    )
    # Classic Multiwfn 3.8: "    1(C ) Contribution:   12.345 %"
    atom_pat_38 = re.compile(
        r"^\s*(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s+Contribution:\s*([+-]?\d+(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    )
    tag_pat = re.compile(r"\(\s*(HOMO-1|HOMO|LUMO\+1|LUMO)\s*\)", re.IGNORECASE)
    tag_map = {
        "homo-1": "homo1",
        "homo": "homo",
        "lumo": "lumo",
        "lumo+1": "lumo1",
    }

    lines = stdout_text.splitlines()
    blocks: list[tuple[str | None, dict[int, float]]] = []
    recent_tag: str | None = None
    in_block = False
    cur_map: dict[int, float] = {}

    for line in lines:
        m_tag = tag_pat.search(line)
        if m_tag and not in_block:
            recent_tag = tag_map.get(m_tag.group(1).lower())

        low_line = line.lower()
        if (
            "contributions after normalization:" in low_line
            or "contributions from atoms:" in low_line
        ):
            if in_block and cur_map:
                blocks.append((recent_tag, cur_map))
            in_block = True
            cur_map = {}
            continue

        if in_block:
            m = atom_pat_2026.match(line) or atom_pat_38.match(line)
            if m:
                idx = int(m.group(1))
                pct = float(m.group(2))
                cur_map[idx] = max(0.0, pct / 100.0)
            else:
                low = line.strip().lower()
                if cur_map and (
                    not low
                    or low.startswith("total")
                    or low.startswith("sum")
                    or low.startswith("orbital delocalization index")
                    or "now input" in low
                    or "input orbital index" in low
                    or "please input" in low
                ):
                    blocks.append((recent_tag, cur_map))
                    in_block = False
                    cur_map = {}
                    recent_tag = None

    if in_block and cur_map:
        blocks.append((recent_tag, cur_map))

    result: dict[str, dict[int, float]] = {}
    used_positional = 0
    for tag, raw_map in blocks:
        total = sum(raw_map.values())
        norm_map = (
            {k: float(v / total) for k, v in raw_map.items()}
            if total > 1e-8
            else dict(raw_map)
        )
        if tag is not None and tag not in result:
            result[tag] = norm_map
        elif used_positional < len(expected_order):
            key = expected_order[used_positional]
            while key in result and used_positional + 1 < len(expected_order):
                used_positional += 1
                key = expected_order[used_positional]
            if key not in result:
                result[key] = norm_map
            used_positional += 1

    return result


def parse_multiwfn_mayer_bond_order(
    stdout_text: str,
) -> tuple[dict[tuple[int, int], float], dict[int, float], dict[int, float]]:
    """Parse Multiwfn Function 9 -> 1 (Mayer bond orders, total valencies, free valencies)."""
    bond_pat = re.compile(
        r"#\s*\d+:\s*(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s+(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s+([+-]?\d+(?:\.\d+)?)"
    )
    val_pat = re.compile(
        r"Atom\s+(\d+)\s*\(\s*[A-Za-z]{1,2}\s*\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)"
    )

    bonds: dict[tuple[int, int], float] = {}
    total_valency: dict[int, float] = {}
    free_valency: dict[int, float] = {}

    for line in stdout_text.splitlines():
        m_b = bond_pat.search(line)
        if m_b:
            a, b = int(m_b.group(1)), int(m_b.group(2))
            bo = float(m_b.group(3))
            if a != b and math.isfinite(bo):
                key = (min(a, b), max(a, b))
                bonds[key] = bo
            continue
        m_v = val_pat.search(line)
        if m_v:
            idx = int(m_v.group(1))
            tv = float(m_v.group(2))
            fv = float(m_v.group(3))
            if math.isfinite(tv):
                total_valency[idx] = tv
            if math.isfinite(fv):
                free_valency[idx] = fv

    return bonds, total_valency, free_valency


def parse_multiwfn_surface_analysis(
    stdout_text: str,
) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Parse Multiwfn Function 12 global ESP/MPI descriptors and optional option-11 per-atom table."""
    globals_out: dict[str, float] = {}
    atom_out: dict[int, dict[str, float]] = {}

    def _extract_after_paren_or_colon(line: str, unit_hint: str | None = None) -> float | None:
        if unit_hint:
            m = re.search(
                rf"([+-]?\d+(?:\.\d+)?)\s*{re.escape(unit_hint)}",
                line,
                re.IGNORECASE,
            )
            if m:
                return float(m.group(1))
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?", line)
        if nums:
            return float(nums[-1])
        return None

    lines = stdout_text.splitlines()
    for line in lines:
        low = line.lower()

        if "volume:" in low and "angstrom^3" in low:
            v = _extract_after_paren_or_colon(line, "Angstrom^3")
            if v is not None:
                globals_out["multiwfn_surf_volume_a3"] = v
        elif "overall surface area:" in low and "angstrom^2" in low:
            v = _extract_after_paren_or_colon(line, "Angstrom^2")
            if v is not None:
                globals_out["multiwfn_surf_area_a2"] = v
        elif "positive surface area:" in low and "angstrom^2" in low:
            v = _extract_after_paren_or_colon(line, "Angstrom^2")
            if v is not None:
                globals_out["multiwfn_surf_pos_area_a2"] = v
        elif "negative surface area:" in low and "angstrom^2" in low:
            v = _extract_after_paren_or_colon(line, "Angstrom^2")
            if v is not None:
                globals_out["multiwfn_surf_neg_area_a2"] = v
        elif "minimal value:" in low and "maximal value:" in low and "kcal/mol" in low:
            m_min = re.search(
                r"Minimal value:\s*([+-]?\d+(?:\.\d+)?)\s*kcal/mol", line, re.IGNORECASE
            )
            m_max = re.search(
                r"Maximal value:\s*([+-]?\d+(?:\.\d+)?)\s*kcal/mol", line, re.IGNORECASE
            )
            if m_min:
                globals_out["multiwfn_esp_min_kcal"] = float(m_min.group(1))
            if m_max:
                globals_out["multiwfn_esp_max_kcal"] = float(m_max.group(1))
        elif "overall average value:" in low and "kcal/mol" in low:
            v = _extract_after_paren_or_colon(line, "kcal/mol")
            if v is not None:
                globals_out["multiwfn_esp_avg_kcal"] = v
        elif "positive average value:" in low and "kcal/mol" in low:
            v = _extract_after_paren_or_colon(line, "kcal/mol")
            if v is not None:
                globals_out["multiwfn_esp_pos_avg_kcal"] = v
        elif "negative average value:" in low and "kcal/mol" in low:
            v = _extract_after_paren_or_colon(line, "kcal/mol")
            if v is not None:
                globals_out["multiwfn_esp_neg_avg_kcal"] = v
        elif "overall variance" in low and "(kcal/mol)^2" in low:
            v = _extract_after_paren_or_colon(line, "(kcal/mol)^2")
            if v is not None:
                globals_out["multiwfn_esp_var_kcal2"] = v
        elif "positive variance" in low and "(kcal/mol)^2" in low:
            v = _extract_after_paren_or_colon(line, "(kcal/mol)^2")
            if v is not None:
                globals_out["multiwfn_esp_pos_var_kcal2"] = v
        elif "negative variance" in low and "(kcal/mol)^2" in low:
            v = _extract_after_paren_or_colon(line, "(kcal/mol)^2")
            if v is not None:
                globals_out["multiwfn_esp_neg_var_kcal2"] = v
        elif "balance of charges" in low:
            m = re.search(r":\s*([+-]?\d+(?:\.\d+)?)", line)
            if m:
                globals_out["multiwfn_esp_balance_nu"] = float(m.group(1))
        elif "internal charge separation" in low and "kcal/mol" in low:
            v = _extract_after_paren_or_colon(line, "kcal/mol")
            if v is not None:
                globals_out["multiwfn_esp_pi_kcal"] = v
        elif "molecular polarity index" in low and "kcal/mol" in low:
            v = _extract_after_paren_or_colon(line, "kcal/mol")
            if v is not None:
                globals_out["multiwfn_mpi_kcal"] = v
        elif "polar surface area" in low and "nonpolar" not in low:
            m_pct = re.search(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*%\s*\)", line)
            if m_pct:
                globals_out["multiwfn_polar_area_frac"] = float(m_pct.group(1)) / 100.0
        elif "nonpolar surface area" in low:
            m_pct = re.search(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*%\s*\)", line)
            if m_pct:
                globals_out["multiwfn_nonpolar_area_frac"] = float(m_pct.group(1)) / 100.0

    if "multiwfn_esp_max_kcal" in globals_out and "multiwfn_esp_min_kcal" in globals_out:
        globals_out["multiwfn_esp_span_kcal"] = float(
            globals_out["multiwfn_esp_max_kcal"] - globals_out["multiwfn_esp_min_kcal"]
        )
    if (
        "multiwfn_surf_area_a2" in globals_out
        and globals_out["multiwfn_surf_area_a2"] > 1e-6
        and "multiwfn_surf_pos_area_a2" in globals_out
    ):
        globals_out["multiwfn_surf_pos_area_frac"] = float(
            globals_out["multiwfn_surf_pos_area_a2"] / globals_out["multiwfn_surf_area_a2"]
        )

    # Parse option-11 per-atom surface tables (both Multiwfn 2026 split tables & classic 3.8 single table)
    table_mode: str | None = None
    col_names: list[str] = []
    saw_rows_in_table = False
    row_pat = re.compile(r"^\s*(\d+)(?:\s*\(\s*[A-Za-z]{1,2}\s*\))?\s+(.+)$")

    for line in lines:
        low = line.lower()
        if "atom#" in low:
            if "all/positive/negative area" in low:
                table_mode = "split_area_minmax"
                col_names = []
                saw_rows_in_table = False
                continue
            if "all/positive/negative average" in low:
                table_mode = "split_avg_var"
                col_names = []
                saw_rows_in_table = False
                continue
            if "area" in low:
                table_mode = "classic"
                header_after = re.split(r"atom#", line, maxsplit=1, flags=re.IGNORECASE)[1].strip()
                col_names = [
                    c.strip().lower() for c in re.split(r"\s{2,}", header_after) if c.strip()
                ]
                saw_rows_in_table = False
                continue
            # Other Atom# tables (e.g. "Atom#  Pi  nu  nu*sigma^2"): stop current table cleanly
            table_mode = None
            saw_rows_in_table = False
            continue

        if table_mode is None:
            continue

        stripped = line.strip()
        if not stripped:
            if saw_rows_in_table:
                table_mode = None
                saw_rows_in_table = False
            continue
        if stripped.startswith(("Note:", "---", "Unit:")):
            continue

        m_row = row_pat.match(line)
        if not m_row:
            if saw_rows_in_table:
                table_mode = None
                saw_rows_in_table = False
            continue

        atom_idx = int(m_row.group(1))
        raw_toks = m_row.group(2).split()
        vals: list[float | None] = []
        valid_row = True
        for tok in raw_toks:
            t = tok.rstrip("%")
            if t.upper() in ("N/A", "NA", "NAN", "***", "****", "INF", "-INF"):
                vals.append(None)
            else:
                try:
                    fv = float(t)
                    vals.append(fv if math.isfinite(fv) else None)
                except ValueError:
                    valid_row = False
                    break
        if not valid_row or not vals:
            if saw_rows_in_table:
                table_mode = None
                saw_rows_in_table = False
            continue

        saw_rows_in_table = True

        if table_mode == "split_area_minmax":
            # Multiwfn 2026 Table 1: all_area, pos_area, neg_area, esp_min, esp_max
            rec = atom_out.setdefault(
                atom_idx,
                {
                    "mwfn_atom_surf_area": 0.0,
                    "mwfn_atom_esp_min": 0.0,
                    "mwfn_atom_esp_max": 0.0,
                    "mwfn_atom_esp_avg": 0.0,
                },
            )
            if len(vals) >= 1 and vals[0] is not None:
                rec["mwfn_atom_surf_area"] = float(vals[0])
            if len(vals) >= 5:
                if vals[3] is not None:
                    rec["mwfn_atom_esp_min"] = float(vals[3])
                if vals[4] is not None:
                    rec["mwfn_atom_esp_max"] = float(vals[4])
                rec["mwfn_atom_esp_avg"] = 0.5 * (
                    rec["mwfn_atom_esp_min"] + rec["mwfn_atom_esp_max"]
                )
            continue

        if table_mode == "split_avg_var":
            # Multiwfn 2026 Table 2: all_avg, pos_avg, neg_avg, all_var, pos_var, neg_var
            if len(vals) >= 1 and vals[0] is not None:
                rec = atom_out.setdefault(
                    atom_idx,
                    {
                        "mwfn_atom_surf_area": 0.0,
                        "mwfn_atom_esp_min": 0.0,
                        "mwfn_atom_esp_max": 0.0,
                        "mwfn_atom_esp_avg": 0.0,
                    },
                )
                rec["mwfn_atom_esp_avg"] = float(vals[0])
            continue

        # Classic Multiwfn 3.8 single-table format
        num_vals = [0.0 if v is None else float(v) for v in vals]
        rec = {
            "mwfn_atom_surf_area": 0.0,
            "mwfn_atom_esp_min": 0.0,
            "mwfn_atom_esp_max": 0.0,
            "mwfn_atom_esp_avg": 0.0,
        }
        if col_names and len(num_vals) >= len(col_names):
            has_avg = False
            for cname, val in zip(col_names, num_vals):
                if ("all area" in cname or cname == "area") and "%" not in cname:
                    rec["mwfn_atom_surf_area"] = float(val)
                elif "min" in cname:
                    rec["mwfn_atom_esp_min"] = float(val)
                elif "max" in cname:
                    rec["mwfn_atom_esp_max"] = float(val)
                elif ("overall" in cname and "avg" in cname) or cname in (
                    "avg",
                    "average",
                    "avg value",
                ):
                    rec["mwfn_atom_esp_avg"] = float(val)
                    has_avg = True
            if not has_avg:
                rec["mwfn_atom_esp_avg"] = 0.5 * (
                    rec["mwfn_atom_esp_min"] + rec["mwfn_atom_esp_max"]
                )
        else:
            if len(num_vals) >= 1:
                rec["mwfn_atom_surf_area"] = float(num_vals[0])
            if len(num_vals) >= 5:
                rec["mwfn_atom_esp_min"] = float(num_vals[3])
                rec["mwfn_atom_esp_max"] = float(num_vals[4])
            if len(num_vals) >= 6:
                rec["mwfn_atom_esp_avg"] = float(num_vals[5])
            elif len(num_vals) >= 5:
                rec["mwfn_atom_esp_avg"] = 0.5 * (
                    rec["mwfn_atom_esp_min"] + rec["mwfn_atom_esp_max"]
                )

        atom_out[atom_idx] = rec

    return globals_out, atom_out


# ==============================================================================
# 3. Physics Global Aggregators (SE(3)-Invariant)
# ==============================================================================

def summarize_fmo_physics(
    fmo_compositions: dict[str, dict[int, float]],
    coords_ang: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute SE(3)-invariant ICT/LE descriptors from Hirshfeld HOMO/LUMO atom compositions."""
    out: dict[str, float] = {}
    homo = fmo_compositions.get("homo")
    lumo = fmo_compositions.get("lumo")
    if not homo or not lumo:
        return out

    all_atoms = sorted(set(homo.keys()) | set(lumo.keys()))
    p_h = np.asarray([max(0.0, float(homo.get(i, 0.0))) for i in all_atoms], dtype=np.float64)
    p_l = np.asarray([max(0.0, float(lumo.get(i, 0.0))) for i in all_atoms], dtype=np.float64)
    if p_h.sum() > 1e-8:
        p_h /= p_h.sum()
    if p_l.sum() > 1e-8:
        p_l /= p_l.sum()

    hl_overlap = float(np.sum(np.sqrt(np.maximum(0.0, p_h * p_l))))
    ct_index = float(0.5 * np.sum(np.abs(p_l - p_h)))
    sum_ph2 = float(np.sum(p_h * p_h))
    sum_pl2 = float(np.sum(p_l * p_l))
    homo_ipr = float(1.0 / max(1e-8, sum_ph2))
    lumo_ipr = float(1.0 / max(1e-8, sum_pl2))

    out["multiwfn_hl_overlap"] = float(np.clip(hl_overlap, 0.0, 1.0))
    out["multiwfn_ct_index"] = float(np.clip(ct_index, 0.0, 1.0))
    out["multiwfn_homo_ipr_atoms"] = homo_ipr
    out["multiwfn_lumo_ipr_atoms"] = lumo_ipr
    out["multiwfn_homo_odi"] = float(100.0 * sum_ph2)
    out["multiwfn_lumo_odi"] = float(100.0 * sum_pl2)
    out["multiwfn_homo_max_contrib"] = float(p_h.max()) if len(p_h) else 0.0
    out["multiwfn_lumo_max_contrib"] = float(p_l.max()) if len(p_l) else 0.0

    homo1 = fmo_compositions.get("homo1")
    if homo1:
        atoms_h1 = sorted(set(homo1.keys()) | set(lumo.keys()))
        v1 = np.asarray([max(0.0, float(homo1.get(i, 0.0))) for i in atoms_h1], dtype=np.float64)
        vl = np.asarray([max(0.0, float(lumo.get(i, 0.0))) for i in atoms_h1], dtype=np.float64)
        if v1.sum() > 1e-8 and vl.sum() > 1e-8:
            v1 /= v1.sum()
            vl /= vl.sum()
            out["multiwfn_hl_overlap_h1_l"] = float(np.clip(np.sum(np.sqrt(v1 * vl)), 0.0, 1.0))
            out["multiwfn_homo1_odi"] = float(100.0 * float(np.sum(v1 * v1)))

    lumo1 = fmo_compositions.get("lumo1")
    if lumo1:
        atoms_l1 = sorted(set(homo.keys()) | set(lumo1.keys()))
        vh = np.asarray([max(0.0, float(homo.get(i, 0.0))) for i in atoms_l1], dtype=np.float64)
        v2 = np.asarray([max(0.0, float(lumo1.get(i, 0.0))) for i in atoms_l1], dtype=np.float64)
        if vh.sum() > 1e-8 and v2.sum() > 1e-8:
            vh /= vh.sum()
            v2 /= v2.sum()
            out["multiwfn_hl_overlap_h_l1"] = float(np.clip(np.sum(np.sqrt(vh * v2)), 0.0, 1.0))
            out["multiwfn_lumo1_odi"] = float(100.0 * float(np.sum(v2 * v2)))

    if coords_ang is not None and len(coords_ang) > 0:
        max_atom = len(coords_ang)
        valid_idx = [i for i in all_atoms if 1 <= i <= max_atom]
        if valid_idx:
            xyz = np.asarray([coords_ang[i - 1] for i in valid_idx], dtype=np.float64)
            wh = np.asarray([max(0.0, float(homo.get(i, 0.0))) for i in valid_idx], dtype=np.float64)
            wl = np.asarray([max(0.0, float(lumo.get(i, 0.0))) for i in valid_idx], dtype=np.float64)
            if wh.sum() > 1e-8 and wl.sum() > 1e-8:
                wh /= wh.sum()
                wl /= wl.sum()
                c_h = np.sum(wh[:, None] * xyz, axis=0)
                c_l = np.sum(wl[:, None] * xyz, axis=0)
                d_hl = float(np.linalg.norm(c_l - c_h))
                spread_h = float(np.sqrt(np.sum(wh * np.sum((xyz - c_h[None, :]) ** 2, axis=1))))
                spread_l = float(np.sqrt(np.sum(wl * np.sum((xyz - c_l[None, :]) ** 2, axis=1))))
                out["multiwfn_hl_centroid_dist_a"] = d_hl
                out["multiwfn_hl_spread_homo_a"] = spread_h
                out["multiwfn_hl_spread_lumo_a"] = spread_l
                out["multiwfn_hl_t_index_a"] = float(d_hl - 0.5 * (spread_h + spread_l))

    return out


def summarize_charge_and_bond_globals(
    charges: dict[int, float] | None = None,
    mayer_bonds: dict[tuple[int, int], float] | None = None,
    total_valency: dict[int, float] | None = None,
    atomic_nums: list[int] | None = None,
) -> dict[str, float]:
    """Summarize atomic charges and Mayer bond orders/valencies into global molecular descriptors."""
    out: dict[str, float] = {}

    if charges:
        q_vals = np.asarray(list(charges.values()), dtype=np.float64)
        q_max = float(q_vals.max())
        q_min = float(q_vals.min())
        out["multiwfn_q_max"] = q_max
        out["multiwfn_q_min"] = q_min
        out["multiwfn_q_span"] = float(q_max - q_min)
        out["multiwfn_q_abs_mean"] = float(np.mean(np.abs(q_vals)))
        out["multiwfn_q_std"] = float(np.std(q_vals))

        if atomic_nums:
            heavy_q = [
                float(q)
                for idx, q in charges.items()
                if 1 <= idx <= len(atomic_nums) and atomic_nums[idx - 1] > 1
            ]
            if heavy_q:
                hq = np.asarray(heavy_q, dtype=np.float64)
                out["multiwfn_q_heavy_max"] = float(hq.max())
                out["multiwfn_q_heavy_min"] = float(hq.min())
                out["multiwfn_q_heavy_span"] = float(hq.max() - hq.min())
                out["multiwfn_q_heavy_std"] = float(np.std(hq))

    if mayer_bonds:
        cov_bos = [float(v) for v in mayer_bonds.values() if v >= 0.50]
        if cov_bos:
            arr = np.asarray(cov_bos, dtype=np.float64)
            conj = [v for v in cov_bos if 1.15 <= v <= 1.85]
            unsat = [v for v in cov_bos if v >= 1.10]
            out["multiwfn_mbo_mean"] = float(np.mean(arr))
            out["multiwfn_mbo_std"] = float(np.std(arr))
            out["multiwfn_mbo_max"] = float(np.max(arr))
            out["multiwfn_mbo_conj_count"] = float(len(conj))
            out["multiwfn_mbo_conj_frac"] = float(len(conj) / len(cov_bos))
            out["multiwfn_mbo_bla"] = float(np.std(unsat)) if len(unsat) >= 2 else 0.0

        if atomic_nums:
            heavy_bos = [
                float(bo)
                for (a, b), bo in mayer_bonds.items()
                if bo >= 0.50
                and 1 <= a <= len(atomic_nums)
                and 1 <= b <= len(atomic_nums)
                and atomic_nums[a - 1] > 1
                and atomic_nums[b - 1] > 1
            ]
            if heavy_bos:
                harr = np.asarray(heavy_bos, dtype=np.float64)
                out["multiwfn_mbo_heavy_mean"] = float(np.mean(harr))
                out["multiwfn_mbo_heavy_std"] = float(np.std(harr))

    if total_valency:
        v_vals = np.asarray(list(total_valency.values()), dtype=np.float64)
        out["multiwfn_valency_mean"] = float(np.mean(v_vals))
        out["multiwfn_valency_max"] = float(np.max(v_vals))

    return out


# ==============================================================================
# 4. Isolated Multiwfn Task Runner & File Discovery
# ==============================================================================

def _find_qc_files_for_id(
    qc_dir: Path,
    mol_id: str,
    filename_pattern: str = "{id}",
) -> dict[str, Path]:
    """Locate wavefunction (``.fchk``/``.fch``/``.mwfn``/``.molden``/``.wfx``/``.wfn``) and ``.log`` files."""
    stem = filename_pattern.format(id=mol_id)
    found: dict[str, Path] = {}
    search_dirs = [qc_dir]
    nested = qc_dir / stem
    if nested.is_dir():
        search_dirs.append(nested)

    candidates = [
        ("fchk", [f"{stem}.fchk", f"{stem}.fch"]),
        ("mwfn", [f"{stem}.mwfn"]),
        ("molden", [f"{stem}.molden", f"{stem}.molden.input", f"{stem}.molden.inp"]),
        ("wfx", [f"{stem}.wfx", f"{stem}.wfn"]),
        ("log", [f"{stem}.log", f"{stem}.out"]),
    ]
    for kind, names in candidates:
        for d in search_dirs:
            for name in names:
                p = d / name
                if p.is_file():
                    found[kind] = p
                    break
            if kind in found:
                break
    return found


def _select_multiwfn_input(found: dict[str, Path]) -> Path | None:
    for key in ("fchk", "mwfn", "molden", "wfx"):
        if key in found:
            return found[key]
    return None


def resolve_multiwfn_executable(multiwfn_exe: str = "Multiwfn") -> str:
    """Resolve Multiwfn executable path from explicit path, PATH, or ``Multiwfnpath`` env var."""
    raw = str(multiwfn_exe).strip().strip('"').strip("'")
    cand = Path(raw)
    if cand.is_file():
        return str(cand.resolve())
    if cand.is_dir():
        for name in ("Multiwfn_noGUI.exe", "Multiwfn.exe", "Multiwfn_noGUI", "Multiwfn"):
            p = cand / name
            if p.is_file():
                return str(p.resolve())
    if not cand.suffix:
        cand_exe = Path(raw + ".exe")
        if cand_exe.is_file():
            return str(cand_exe.resolve())

    which_hit = shutil.which(raw)
    if which_hit:
        return which_hit
    if raw.lower() in ("multiwfn", "multiwfn.exe"):
        for alias in ("Multiwfn_noGUI.exe", "Multiwfn.exe", "Multiwfn_noGUI", "Multiwfn"):
            hit = shutil.which(alias)
            if hit:
                return hit

    env_dir = os.environ.get("Multiwfnpath") or os.environ.get("MULTIWFNPATH")
    if env_dir:
        base = Path(env_dir.strip().strip('"').strip("'"))
        for name in ("Multiwfn_noGUI.exe", "Multiwfn.exe", "Multiwfn_noGUI", "Multiwfn"):
            p = base / name
            if p.is_file():
                return str(p.resolve())

    raise FileNotFoundError(
        f"Multiwfn executable not found: '{multiwfn_exe}'. "
        "Please pass the full path via --multiwfn-exe (e.g. "
        r'--multiwfn-exe "D:\Software\Multiwfn\Multiwfn.exe"'
        "), add Multiwfn's folder to PATH / Multiwfnpath, "
        "or use '--tasks none' for pure-Python .fchk/.molden/.log extraction."
    )


def _run_multiwfn_task(
    wfn_path: Path,
    task_dir: Path,
    stdin_script: str,
    multiwfn_exe: str = "Multiwfn",
    skip_existing: bool = True,
    timeout_sec: int = 180,
) -> tuple[str, Path]:
    """Execute one Multiwfn task in an isolated subdirectory with stdout caching."""
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "multiwfn.log"
    if skip_existing and log_path.is_file() and log_path.stat().st_size > 0:
        return log_path.read_text(encoding="utf-8", errors="ignore"), task_dir

    env = os.environ.copy()
    exe_path = Path(multiwfn_exe)
    if exe_path.is_file():
        env.setdefault("Multiwfnpath", str(exe_path.resolve().parent))
    env.setdefault("KMP_STACKSIZE", "200M")

    proc = subprocess.run(
        [multiwfn_exe, str(wfn_path.resolve())],
        input=stdin_script,
        cwd=str(task_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    stdout_text = proc.stdout or ""
    stderr_text = proc.stderr or ""
    combined = stdout_text if not stderr_text else f"{stdout_text}\n{stderr_text}"
    log_path.write_text(combined, encoding="utf-8")

    if proc.returncode != 0 and not stdout_text.strip():
        raise RuntimeError(
            f"Multiwfn exited with code {proc.returncode} on '{wfn_path.name}'. "
            f"Tail: {combined[-400:]}"
        )
    return stdout_text, task_dir


# ==============================================================================
# 5. Safe 3D Coordinate-Aligned Molecular Graph Enricher
# ==============================================================================

def _extract_node_atomic_nums(nodes_df: pd.DataFrame) -> list[int] | None:
    for col in ("atomic_num", "atomic_number", "Z", "z_num"):
        if col in nodes_df.columns:
            try:
                return [int(round(float(v))) for v in nodes_df[col].tolist()]
            except (TypeError, ValueError):
                return None
    return None


def match_graph_nodes_to_qc_atoms(
    nodes_df: pd.DataFrame,
    qc_coords_ang: np.ndarray | None,
    qc_atomic_nums: list[int] | None = None,
    coord_tol_ang: float = 0.25,
) -> tuple[dict[int, int] | None, str]:
    """Map 0-based ``*_nodes.csv`` row indices to 1-based QC atom indices.

    Prefers exact 3D coordinate nearest-neighbor matching (handles reordered atoms
    and H-stripped heavy-atom graphs cleanly), with safe element-checked fallbacks.
    Returns ``(mapping_dict_or_None, status_tag)``.
    """
    n_nodes = len(nodes_df)
    if n_nodes == 0:
        return {}, "empty"

    node_z = _extract_node_atomic_nums(nodes_df)
    has_node_xyz = all(c in nodes_df.columns for c in ("x", "y", "z"))

    if (
        has_node_xyz
        and qc_coords_ang is not None
        and len(qc_coords_ang) >= n_nodes
    ):
        node_xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        qc_xyz = np.asarray(qc_coords_ang, dtype=np.float64)

        def _try_coord_match(a_xyz: np.ndarray, b_xyz: np.ndarray) -> dict[int, int] | None:
            diff = a_xyz[:, None, :] - b_xyz[None, :, :]
            dist_mat = np.linalg.norm(diff, axis=-1)
            nearest = np.argmin(dist_mat, axis=1)
            min_dists = dist_mat[np.arange(n_nodes), nearest]
            if float(np.max(min_dists)) > float(coord_tol_ang):
                return None
            if len(set(int(j) for j in nearest.tolist())) != n_nodes:
                return None
            if node_z is not None and qc_atomic_nums and len(qc_atomic_nums) == len(b_xyz):
                for i, j in enumerate(nearest.tolist()):
                    if node_z[i] > 0 and qc_atomic_nums[j] > 0 and node_z[i] != qc_atomic_nums[j]:
                        return None
            return {i: int(j) + 1 for i, j in enumerate(nearest.tolist())}

        direct = _try_coord_match(node_xyz, qc_xyz)
        if direct is not None:
            return direct, "coord_matched"

        if len(qc_xyz) == n_nodes:
            centered = _try_coord_match(
                node_xyz - node_xyz.mean(axis=0, keepdims=True),
                qc_xyz - qc_xyz.mean(axis=0, keepdims=True),
            )
            if centered is not None:
                return centered, "coord_centered_matched"

    n_qc = (
        len(qc_coords_ang)
        if qc_coords_ang is not None and len(qc_coords_ang) > 0
        else (len(qc_atomic_nums) if qc_atomic_nums else 0)
    )
    if n_qc == n_nodes:
        if node_z is not None and qc_atomic_nums and len(qc_atomic_nums) == n_nodes:
            if all(
                (nz == qz or nz <= 0 or qz <= 0)
                for nz, qz in zip(node_z, qc_atomic_nums)
            ):
                return {i: i + 1 for i in range(n_nodes)}, "index_matched"
            return None, "element_mismatch"
        return {i: i + 1 for i in range(n_nodes)}, "index_fallback"

    if qc_atomic_nums:
        heavy_qc_1based = [idx + 1 for idx, z in enumerate(qc_atomic_nums) if z > 1]
        if len(heavy_qc_1based) == n_nodes:
            if node_z is not None:
                heavy_z = [qc_atomic_nums[idx - 1] for idx in heavy_qc_1based]
                if all(
                    (nz == qz or nz <= 0 or qz <= 0)
                    for nz, qz in zip(node_z, heavy_z)
                ):
                    return {i: heavy_qc_1based[i] for i in range(n_nodes)}, "heavy_index_matched"
                return None, "heavy_element_mismatch"
            return {i: heavy_qc_1based[i] for i in range(n_nodes)}, "heavy_index_fallback"

    return None, "unmatched"


def _planned_graph_columns(tasks: list[str]) -> tuple[list[str], list[str]]:
    node_cols: list[str] = []
    edge_cols: list[str] = []
    if "charges" in tasks:
        node_cols.append("mwfn_charge")
    if "fmo" in tasks:
        node_cols.extend(
            [
                "mwfn_homo1_contrib",
                "mwfn_homo_contrib",
                "mwfn_lumo_contrib",
                "mwfn_lumo1_contrib",
                "mwfn_hl_ct_delta",
            ]
        )
    if "bond_order" in tasks:
        node_cols.append("mwfn_mayer_valency")
        edge_cols.append("mwfn_mayer_bo")
    if "surface" in tasks:
        node_cols.extend(
            [
                "mwfn_atom_surf_area",
                "mwfn_atom_esp_min",
                "mwfn_atom_esp_max",
                "mwfn_atom_esp_avg",
            ]
        )
    return node_cols, edge_cols


def _enrich_graph_files_for_molecule(
    mol_id: str,
    graph_dir: Path,
    output_graph_dir: Path,
    planned_node_cols: list[str],
    planned_edge_cols: list[str],
    mol_payload: dict[str, Any] | None,
    coord_tol_ang: float = 0.25,
) -> str:
    """Write enriched ``*_nodes.csv`` & ``*_edges.csv`` (uniform schema) and copy ``*_distances.csv``."""
    src_nodes = graph_dir / f"{mol_id}_nodes.csv"
    src_edges = graph_dir / f"{mol_id}_edges.csv"
    src_dist = graph_dir / f"{mol_id}_distances.csv"

    if not src_nodes.is_file() or not src_edges.is_file():
        return "missing_graph"

    nodes_df = pd.read_csv(src_nodes)
    edges_df = pd.read_csv(src_edges)
    distances = None
    if "cm5_charge" in planned_node_cols:
        # Never carry stale Multiwfn features into partial reruns.
        for frame in (nodes_df, edges_df):
            frame.drop(columns=[c for c in frame if c.startswith("mwfn_")], inplace=True)
    n_nodes = len(nodes_df)
    n_edges = len(edges_df)

    # Always initialize uniform schema as NaN so GraphScaler imputes strictly fold-local
    # training medians for missing QC molecules / failed tasks (never physically impossible 0.0)
    for col in planned_node_cols:
        nodes_df[col] = np.full(n_nodes, np.nan, dtype=np.float32)
    for col in planned_edge_cols:
        edges_df[col] = np.full(n_edges, np.nan, dtype=np.float32)

    status = "no_qc_data"
    if mol_payload is not None:
        qc_coords = mol_payload.get("coords_ang")
        qc_z = mol_payload.get("atomic_nums")
        node_to_qc, status = match_graph_nodes_to_qc_atoms(
            nodes_df=nodes_df,
            qc_coords_ang=qc_coords,
            qc_atomic_nums=qc_z,
            coord_tol_ang=coord_tol_ang,
        )

        if node_to_qc is not None and len(node_to_qc) == n_nodes:
            if (mol_payload.get("source") and len(qc_coords)
                    and {"source_atom_idx", "target_atom_idx"} <= set(edges_df)):
                aligned = qc_coords[[node_to_qc[i] - 1 for i in range(n_nodes)]]
                distances = refresh_geometry(nodes_df, edges_df, aligned)
            charges: dict[int, float] = mol_payload.get("charges", {})
            fmo_comp: dict[str, dict[int, float]] = mol_payload.get("fmo_compositions", {})
            valency: dict[int, float] = mol_payload.get("total_valency", {})
            atom_surf: dict[int, dict[str, float]] = mol_payload.get("atom_surface", {})
            mayer_bonds: dict[tuple[int, int], float] = mol_payload.get("mayer_bonds", {})

            if "cm5_charge" in planned_node_cols:
                cm5 = mol_payload["cm5_charges"]
                nodes_df["cm5_charge"] = [cm5.get(node_to_qc[i], np.nan) for i in range(n_nodes)]

            if "mwfn_charge" in planned_node_cols and charges:
                nodes_df["mwfn_charge"] = [
                    float(charges.get(node_to_qc[i], 0.0)) for i in range(n_nodes)
                ]

            if "mwfn_homo_contrib" in planned_node_cols and fmo_comp:
                h1_map = fmo_comp.get("homo1", {})
                h_map = fmo_comp.get("homo", {})
                l_map = fmo_comp.get("lumo", {})
                l1_map = fmo_comp.get("lumo1", {})
                h_vals = [float(h_map.get(node_to_qc[i], np.nan)) for i in range(n_nodes)]
                l_vals = [float(l_map.get(node_to_qc[i], np.nan)) for i in range(n_nodes)]
                nodes_df["mwfn_homo1_contrib"] = [
                    float(h1_map.get(node_to_qc[i], np.nan)) for i in range(n_nodes)
                ]
                nodes_df["mwfn_homo_contrib"] = h_vals
                nodes_df["mwfn_lumo_contrib"] = l_vals
                nodes_df["mwfn_lumo1_contrib"] = [
                    float(l1_map.get(node_to_qc[i], np.nan)) for i in range(n_nodes)
                ]
                nodes_df["mwfn_hl_ct_delta"] = [lv - hv for hv, lv in zip(h_vals, l_vals)]

            if "mwfn_mayer_valency" in planned_node_cols and valency:
                nodes_df["mwfn_mayer_valency"] = [
                    float(valency.get(node_to_qc[i], 0.0)) for i in range(n_nodes)
                ]

            if "mwfn_atom_surf_area" in planned_node_cols and atom_surf:
                for col in (
                    "mwfn_atom_surf_area",
                    "mwfn_atom_esp_min",
                    "mwfn_atom_esp_max",
                    "mwfn_atom_esp_avg",
                ):
                    nodes_df[col] = [
                        float(atom_surf.get(node_to_qc[i], {}).get(col, 0.0 if col == "mwfn_atom_surf_area" else np.nan))
                        for i in range(n_nodes)
                    ]

            if (
                "mwfn_mayer_bo" in planned_edge_cols
                and mayer_bonds
                and n_edges > 0
                and "source_atom_idx" in edges_df.columns
                and "target_atom_idx" in edges_df.columns
            ):
                src_arr = edges_df["source_atom_idx"].to_numpy(dtype=np.int64)
                dst_arr = edges_df["target_atom_idx"].to_numpy(dtype=np.int64)
                edge_mbo = np.zeros(n_edges, dtype=np.float32)
                for e_i, (u, v) in enumerate(zip(src_arr.tolist(), dst_arr.tolist())):
                    qu = node_to_qc.get(int(u))
                    qv = node_to_qc.get(int(v))
                    if qu is not None and qv is not None and qu != qv:
                        key = (min(qu, qv), max(qu, qv))
                        edge_mbo[e_i] = float(mayer_bonds.get(key, np.nan))
                edges_df["mwfn_mayer_bo"] = edge_mbo

    output_graph_dir.mkdir(parents=True, exist_ok=True)
    nodes_df.to_csv(output_graph_dir / f"{mol_id}_nodes.csv", index=False)
    edges_df.to_csv(output_graph_dir / f"{mol_id}_edges.csv", index=False)
    if distances is not None:
        pd.DataFrame(distances).to_csv(output_graph_dir / f"{mol_id}_distances.csv", index=False)
    elif src_dist.is_file():
        dst_dist = output_graph_dir / f"{mol_id}_distances.csv"
        if src_dist.resolve() != dst_dist.resolve():
            shutil.copy2(src_dist, dst_dist)

    return status


# ==============================================================================
# 6. Per-Molecule Orchestration & Batch Dataset Driver
# ==============================================================================

def _process_single_molecule_multiwfn(
    mol_id: str,
    qc_dir: Path,
    work_dir: Path,
    tasks: list[str],
    charge_method: str,
    multiwfn_exe: str,
    filename_pattern: str,
    skip_existing: bool,
    timeout_sec: int,
    e_files: dict[str, Path] | None = None,
) -> tuple[str, dict[str, Any], list[str]]:
    """Extract ground-state single-point & Multiwfn descriptors for one molecule."""
    found = e_files if e_files is not None else _find_qc_files_for_id(
        qc_dir, mol_id, filename_pattern=filename_pattern
    )
    if not found:
        return (
            mol_id,
            {},
            [f"No matching .fchk/.fch/.mwfn/.molden/.wfx/.wfn/.log found for id='{mol_id}'"],
        )

    globals_feat: dict[str, float] = {}
    atomic_nums: list[int] = []
    coords_ang = np.zeros((0, 3), dtype=np.float64)
    warnings_list: list[str] = []
    qc_meta: dict[str, Any] = {
        "qc_job_type": "",
        "qc_method": "",
        "qc_method_norm": "",
        "qc_basis": "",
        "qc_solvent": "",
        "qc_charge": None,
        "qc_multiplicity": None,
    }

    # 1. Pure-Python ground-state electronic, metadata & coordinate extraction
    if "fchk" in found:
        qc_meta.update(parse_fchk_metadata(found["fchk"]))
        globals_feat.update(parse_fchk_electronic_features(found["fchk"]))
        globals_feat.update(_parse_fchk_extra_electronic(found["fchk"]))
        atomic_nums, coords_ang = parse_fchk_coordinates(found["fchk"])
    elif "molden" in found:
        globals_feat.update(parse_molden_electronic_features(found["molden"]))
        atomic_nums, coords_ang = parse_molden_coordinates(found["molden"])

    if "log" in found:
        log_meta = parse_gaussian_log_metadata(found["log"])
        for mk, mv in log_meta.items():
            if qc_meta.get(mk) in ("", None) and mv not in ("", None):
                qc_meta[mk] = mv
        log_feats = parse_gaussian_log_electronic_features(found["log"])
        for k, v in log_feats.items():
            if k not in globals_feat:
                globals_feat[k] = v
        if len(coords_ang) == 0:
            atomic_nums, coords_ang = parse_gaussian_log_coordinates(found["log"])

    charges: dict[int, float] = {}
    fmo_compositions: dict[str, dict[int, float]] = {}
    mayer_bonds: dict[tuple[int, int], float] = {}
    total_valency: dict[int, float] = {}
    atom_surface: dict[int, dict[str, float]] = {}
    completed_tasks: list[str] = []

    mol_work = work_dir / str(mol_id)
    provenance = {}
    cm5_charges = {}
    if e_files is not None:
        mol_work, sha = source_cache(mol_work, found["fchk"])
        provenance = source_info(found, qc_meta, sha)

    # 2. Multiwfn tasks (skip cleanly if tasks is empty)
    if tasks:
        wfn_path = _select_multiwfn_input(found)
        if wfn_path is None:
            warnings_list.append(
                f"No wavefunction file (.fchk/.mwfn/.molden/.wfx/.wfn) for Multiwfn on id='{mol_id}' "
                f"(only found {sorted(found.keys())}); kept pure-Python single-point features."
            )
        else:
            # Recompute the original graph's CM5 channel from the same E input.
            if "charges" in tasks:
                methods = [charge_method]
                if e_files is not None and charge_method != "cm5":
                    methods.append("cm5")
                for method in methods:
                    try:
                        menu_code = _CHARGE_MENU_CODES[method]
                        stdout_chg, tdir = _run_multiwfn_task(
                            wfn_path=wfn_path,
                            task_dir=mol_work / f"charges_{method}",
                            stdin_script=f"7\n{menu_code}\n1\ny\n0\nq\n",
                            multiwfn_exe=multiwfn_exe,
                            skip_existing=skip_existing,
                            timeout_sec=timeout_sec,
                        )
                        chg_files = sorted(tdir.glob("*.chg"))
                        values = {}
                        if chg_files:
                            chg_z, chg_xyz, values = parse_chg_file(chg_files[0])
                            if len(coords_ang) == 0 and len(chg_xyz) > 0:
                                coords_ang, atomic_nums = chg_xyz, chg_z
                            if e_files is not None and (
                                chg_z != atomic_nums or not np.allclose(chg_xyz, coords_ang, atol=1e-4)
                            ):
                                raise ValueError("Charge file atoms differ from E wavefunction")
                        if not values:
                            values = parse_multiwfn_charges_stdout(stdout_chg)
                        if not values or (atomic_nums and len(values) != len(atomic_nums)):
                            raise ValueError(f"Incomplete charge table for id='{mol_id}'")
                        if method == "cm5":
                            cm5_charges = values
                        if method == charge_method:
                            charges = values
                            completed_tasks.append("charges")
                    except Exception as exc:
                        warnings_list.append(f"charges_{method}: {exc}")

            # Task B: Function 8 (Hirshfeld HOMO-1 / HOMO / LUMO / LUMO+1 composition)
            if "fmo" in tasks:
                try:
                    # 8 -> 8 (Hirshfeld) -> 1 (all atoms) -> h-1/h/l/l+1 -> 0 (exit loop) -> -10 (return main menu) -> q
                    stdin_fmo = "8\n8\n1\nh-1\nh\nl\nl+1\n0\n-10\nq\n"
                    stdout_fmo, _ = _run_multiwfn_task(
                        wfn_path=wfn_path,
                        task_dir=mol_work / "fmo_hirshfeld",
                        stdin_script=stdin_fmo,
                        multiwfn_exe=multiwfn_exe,
                        skip_existing=skip_existing,
                        timeout_sec=timeout_sec,
                    )
                    fmo_compositions = parse_multiwfn_fmo_composition(stdout_fmo)
                    if "homo" in fmo_compositions and "lumo" in fmo_compositions:
                        globals_feat.update(
                            summarize_fmo_physics(fmo_compositions, coords_ang=coords_ang)
                        )
                        completed_tasks.append("fmo")
                    else:
                        warnings_list.append(
                            f"fmo: HOMO/LUMO composition missing in Multiwfn output for id='{mol_id}'"
                        )
                except Exception as exc:
                    warnings_list.append(f"fmo: {exc}")

            # Task C: Function 9 (Mayer bond orders & valencies)
            if "bond_order" in tasks:
                try:
                    stdin_bo = "9\n1\nn\n0\nq\n"
                    stdout_bo, _ = _run_multiwfn_task(
                        wfn_path=wfn_path,
                        task_dir=mol_work / "mayer_bo",
                        stdin_script=stdin_bo,
                        multiwfn_exe=multiwfn_exe,
                        skip_existing=skip_existing,
                        timeout_sec=timeout_sec,
                    )
                    mayer_bonds, total_valency, _ = parse_multiwfn_mayer_bond_order(stdout_bo)
                    if mayer_bonds or total_valency:
                        completed_tasks.append("bond_order")
                    else:
                        warnings_list.append(
                            f"bond_order: failed to parse Mayer bond orders for id='{mol_id}'"
                        )
                except Exception as exc:
                    warnings_list.append(f"bond_order: {exc}")

            # Task D: Function 12 (Quantitative molecular surface ESP, MPI & per-atom surface table)
            if "surface" in tasks:
                try:
                    # 12 -> 0 (start analysis) -> 11 (per-atom table) -> n (no locsurf.pqr) -> -1 -> -1 -> q
                    stdin_surf = "12\n0\n11\nn\n-1\n-1\nq\n"
                    stdout_surf, _ = _run_multiwfn_task(
                        wfn_path=wfn_path,
                        task_dir=mol_work / "surface_esp",
                        stdin_script=stdin_surf,
                        multiwfn_exe=multiwfn_exe,
                        skip_existing=skip_existing,
                        timeout_sec=timeout_sec,
                    )
                    surf_globals, atom_surface = parse_multiwfn_surface_analysis(stdout_surf)
                    if surf_globals:
                        globals_feat.update(surf_globals)
                        completed_tasks.append("surface")
                    else:
                        warnings_list.append(
                            f"surface: failed to parse ESP/MPI summary for id='{mol_id}'"
                        )
                except Exception as exc:
                    warnings_list.append(f"surface: {exc}")

    globals_feat.update(
        summarize_charge_and_bond_globals(
            charges=charges,
            mayer_bonds=mayer_bonds,
            total_valency=total_valency,
            atomic_nums=atomic_nums if atomic_nums else None,
        )
    )

    primary_qc_file = _select_multiwfn_input(found) or found.get("log")
    payload: dict[str, Any] = {
        "qc_file": str(primary_qc_file.name) if primary_qc_file is not None else "",
        "qc_metadata": qc_meta,
        "source": provenance,
        "cm5_charges": cm5_charges,
        "globals": globals_feat,
        "atomic_nums": atomic_nums,
        "coords_ang": coords_ang,
        "charges": charges,
        "fmo_compositions": fmo_compositions,
        "mayer_bonds": mayer_bonds,
        "total_valency": total_valency,
        "atom_surface": atom_surface,
        "completed_tasks": completed_tasks,
    }
    return mol_id, payload, warnings_list


def extract_multiwfn_for_dataset(
    dataset_path: str | Path,
    qc_dir: str | Path,
    output_dataset: str | Path,
    graph_dir: str | Path | None = None,
    output_graph_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    id_col: str | None = None,
    smiles_col: str | None = None,
    id_offset: int = 0,
    qc_index_csv: str | Path | None = None,
    qc_index_smiles_col: str | None = None,
    qc_index_start: int = 2,
    verify_formula: bool = True,
    skip_formula_mismatch: bool = False,
    verify_charge: bool = True,
    skip_charge_mismatch: bool = False,
    required_method: str | None = None,
    required_basis: str | None = None,
    sheet_name: int | str = 0,
    tasks: list[str] | tuple[str, ...] | None = None,
    charge_method: str = "adch",
    multiwfn_exe: str = "Multiwfn",
    filename_pattern: str = "{id}E",
    coord_tol_ang: float = 0.25,
    workers: int = 4,
    skip_existing: bool = True,
    timeout_sec: int = 2400,
    include_unmapped_e: bool = False,
) -> dict[str, Any]:
    """Batch-extract single-point + Multiwfn electronic features onto dataset CSV & optional 3D graph CSVs."""
    t0 = time.time()
    df = read_tabular_file(dataset_path, sheet_name=sheet_name)
    qc_root = Path(qc_dir)
    if not qc_root.exists():
        raise FileNotFoundError(f"Quantum chemistry directory not found: {qc_root}")

    if tasks is None:
        active_tasks = list(VALID_MULTIWFN_TASKS)
    else:
        raw_tasks = [str(t).strip().lower() for t in tasks if str(t).strip()]
        if raw_tasks == ["none"] or not raw_tasks:
            active_tasks = []
        else:
            bad = [t for t in raw_tasks if t not in VALID_MULTIWFN_TASKS]
            if bad:
                raise ValueError(
                    f"Unsupported Multiwfn tasks {bad}. Valid options: {list(VALID_MULTIWFN_TASKS)} or ['none']."
                )
            active_tasks = list(dict.fromkeys(raw_tasks))

    charge_method = charge_method.strip().lower()
    if charge_method not in VALID_CHARGE_METHODS:
        raise ValueError(
            f"Unsupported charge_method='{charge_method}'. Valid options: {list(VALID_CHARGE_METHODS)}."
        )

    if (graph_dir is None) ^ (output_graph_dir is None):
        raise ValueError(
            "Provide both `graph_dir` and `output_graph_dir` (or neither) to enrich 3D graphs."
        )

    resolved_multiwfn_exe = multiwfn_exe
    if active_tasks:
        resolved_multiwfn_exe = resolve_multiwfn_executable(multiwfn_exe)

    out_csv = Path(output_dataset)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    e_mode = filename_pattern == "{id}E"
    if include_unmapped_e and not e_mode:
        raise ValueError("--include-unmapped-e requires the default E filename pattern")
    cache_name = "multiwfn_work_E" if e_mode else "multiwfn_work"
    work_root = Path(work_dir) if work_dir is not None else out_csv.parent / cache_name
    work_root.mkdir(parents=True, exist_ok=True)

    # The project's QC IDs are the original spreadsheet row numbers, not graph IDs.
    index_path = qc_root.parent / "qc_index_smiles.csv"
    if (e_mode and qc_index_csv is None and id_col is None and id_offset == 0
            and Path(dataset_path).resolve() == (qc_root.parent / "dataset.csv").resolve()
            and index_path.is_file()):
        qc_index_csv = index_path
    mol_ids, qc_ids, match_methods, ds_smiles, ref_smiles = resolve_qc_id_mapping(
        df=df,
        id_col=id_col,
        smiles_col=smiles_col,
        id_offset=id_offset,
        qc_index_csv=qc_index_csv,
        qc_index_smiles_col=qc_index_smiles_col,
        qc_index_start=qc_index_start,
        sheet_name=sheet_name,
    )
    qc_match_counts: dict[str, int] = {}
    for m_tag in match_methods:
        qc_match_counts[m_tag] = qc_match_counts.get(m_tag, 0) + 1

    unique_qc_ids = list(dict.fromkeys(qid for qid in qc_ids if qid is not None))
    unique_mol_ids = list(dict.fromkeys(mol_ids))
    e_sources = {}
    jobs = unique_qc_ids
    if e_mode:
        e_sources = discover_e_files(qc_root, work_root)
        if not include_unmapped_e:
            e_sources = {k: v for k, v in e_sources.items() if k in unique_qc_ids}
        jobs = list(e_sources)
        if not jobs:
            raise FileNotFoundError(f"No matching E wavefunctions in {qc_root}")
        # Discard previous extraction columns if an enriched CSV was supplied.
        df = df.drop(columns=[c for c in df if str(c).startswith(("qc_", "multiwfn_"))])
    emit_step_result(
        f"=== Single-Point + Multiwfn Extractor | rows={len(df)} | unique_qc_ids={len(unique_qc_ids)} | "
        f"tasks={active_tasks or ['qc_only']} | charge={charge_method} | workers={workers} | "
        f"qc_mapping={qc_match_counts} ==="
    )

    payload_by_qc_id: dict[str, dict[str, Any]] = {}
    warnings_by_id: dict[str, list[str]] = {}
    task_success_counts: dict[str, int] = {t: 0 for t in active_tasks}

    max_workers = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _process_single_molecule_multiwfn,
                mol_id=qid,
                qc_dir=qc_root,
                work_dir=work_root,
                tasks=active_tasks,
                charge_method=charge_method,
                multiwfn_exe=resolved_multiwfn_exe,
                filename_pattern=filename_pattern,
                skip_existing=skip_existing,
                timeout_sec=timeout_sec,
                e_files=e_sources.get(qid),
            ): qid
            for qid in jobs
        }
        done_count = 0
        for fut in as_completed(future_map):
            qid = future_map[fut]
            try:
                res_id, payload, warn_list = fut.result()
            except Exception as exc:
                res_id, payload, warn_list = qid, {}, [f"Unhandled error: {exc}"]

            if payload:
                payload_by_qc_id[res_id] = payload
                for t in payload.get("completed_tasks", []):
                    if t in task_success_counts:
                        task_success_counts[t] += 1
            if warn_list:
                warnings_by_id[res_id] = warn_list

            done_count += 1
            if done_count % 25 == 0 or done_count == len(jobs):
                n_ok = sum(1 for p in payload_by_qc_id.values() if p.get("globals"))
                emit_step_result(
                    f"[Multiwfn] progress={done_count}/{len(jobs)} | "
                    f"with_globals={n_ok} | with_warnings={len(warnings_by_id)}"
                )

    if e_mode:
        annotate_geometry(qc_root, payload_by_qc_id)

    # 1. Cross-verify heavy-atom formulas, net charges & level of theory (functional/basis/solvent)
    req_methods = (
        {_normalize_qc_method(tok) for tok in str(required_method).split(",") if tok.strip()}
        if required_method
        else set()
    )
    req_bases = (
        {_normalize_qc_basis(tok) for tok in str(required_basis).split(",") if tok.strip()}
        if required_basis
        else set()
    )

    audit_rows: list[dict[str, Any]] = []
    effective_row_payloads: list[dict[str, Any] | None] = []
    payload_by_graph_id: dict[str, dict[str, Any]] = {}
    formula_matched = 0
    formula_mismatched = 0
    formula_unverified = 0
    charge_matched = 0
    charge_mismatched = 0
    charge_unverified = 0
    skipped_method_count = 0
    skipped_basis_count = 0
    method_counts: dict[str, int] = {}
    method_norm_counts: dict[str, int] = {}
    basis_counts: dict[str, int] = {}
    solvent_counts: dict[str, int] = {}
    charge_counts: dict[str, int] = {}
    sample_mismatches: list[dict[str, Any]] = []
    sample_charge_mismatches: list[dict[str, Any]] = []
    sample_method_mismatches: list[dict[str, Any]] = []

    for idx in range(len(df)):
        mid = mol_ids[idx]
        qid = qc_ids[idx]
        raw_payload = payload_by_qc_id.get(qid) if qid is not None else None
        smi = ds_smiles[idx]
        qc_meta = raw_payload.get("qc_metadata", {}) if raw_payload is not None else {}

        qc_method = str(qc_meta.get("qc_method") or "")
        qc_method_norm = str(qc_meta.get("qc_method_norm") or "")
        qc_basis = str(qc_meta.get("qc_basis") or "")
        qc_basis_norm = _normalize_qc_basis(qc_basis)
        qc_solvent = str(qc_meta.get("qc_solvent") or "")
        qc_charge = qc_meta.get("qc_charge")
        qc_mult = qc_meta.get("qc_multiplicity")

        if raw_payload is not None:
            if qc_method:
                method_counts[qc_method] = method_counts.get(qc_method, 0) + 1
            if qc_method_norm:
                method_norm_counts[qc_method_norm] = method_norm_counts.get(qc_method_norm, 0) + 1
            if qc_basis:
                basis_counts[qc_basis] = basis_counts.get(qc_basis, 0) + 1
            if qc_solvent:
                solvent_counts[qc_solvent] = solvent_counts.get(qc_solvent, 0) + 1
            if qc_charge is not None:
                ck = str(int(qc_charge))
                charge_counts[ck] = charge_counts.get(ck, 0) + 1

        f_match: bool | None = None
        smi_f = ""
        qc_f = ""
        if verify_formula and raw_payload is not None:
            f_match, smi_f, qc_f = check_heavy_formula_match(
                smiles=smi,
                qc_atomic_nums=raw_payload.get("atomic_nums"),
            )
            if f_match is True:
                formula_matched += 1
            elif f_match is False:
                formula_mismatched += 1
                if len(sample_mismatches) < 20:
                    sample_mismatches.append(
                        {
                            "data_row": idx + 1,
                            "dataset_id": mid,
                            "qc_id": qid,
                            "qc_file": raw_payload.get("qc_file", ""),
                            "smiles_heavy_formula": smi_f,
                            "qc_heavy_formula": qc_f,
                        }
                    )
            else:
                formula_unverified += 1
        elif raw_payload is not None:
            formula_unverified += 1

        c_match: bool | None = None
        smi_full_q: int | None = None
        smi_frag_q: int | None = None
        if verify_charge and raw_payload is not None:
            c_match, smi_full_q, smi_frag_q = check_qc_charge_match(
                smiles=smi,
                qc_charge=qc_charge,
            )
            if c_match is True:
                charge_matched += 1
            elif c_match is False:
                charge_mismatched += 1
                if len(sample_charge_mismatches) < 25:
                    sample_charge_mismatches.append(
                        {
                            "data_row": idx + 1,
                            "dataset_id": mid,
                            "qc_id": qid,
                            "qc_file": raw_payload.get("qc_file", ""),
                            "qc_charge": int(qc_charge) if qc_charge is not None else None,
                            "smiles_formal_charge": smi_full_q,
                            "smiles_frag_charge": smi_frag_q,
                            "qc_method": qc_method,
                            "qc_basis": qc_basis,
                        }
                    )
            else:
                charge_unverified += 1
        elif raw_payload is not None:
            charge_unverified += 1

        method_ok: bool | None = None
        if raw_payload is not None and req_methods:
            method_ok = bool(qc_method_norm and qc_method_norm in req_methods)
            if not method_ok:
                skipped_method_count += 1
                if len(sample_method_mismatches) < 25:
                    sample_method_mismatches.append(
                        {
                            "data_row": idx + 1,
                            "dataset_id": mid,
                            "qc_id": qid,
                            "qc_file": raw_payload.get("qc_file", ""),
                            "qc_method": qc_method,
                            "qc_basis": qc_basis,
                        }
                    )

        basis_ok: bool | None = None
        if raw_payload is not None and req_bases:
            basis_ok = bool(qc_basis_norm and qc_basis_norm in req_bases)
            if not basis_ok:
                skipped_basis_count += 1

        skip_reasons: list[str] = []
        if e_mode and raw_payload is None:
            if qid is None:
                skip_reasons.append("no_smiles_match")
            elif qid not in e_sources:
                skip_reasons.append("missing_E_wavefunction")
            else:
                skip_reasons.append("extraction_failed")
        if skip_formula_mismatch and f_match is False:
            skip_reasons.append("formula_mismatch")
        if skip_charge_mismatch and c_match is False:
            skip_reasons.append("charge_mismatch")
        if req_methods and method_ok is False:
            skip_reasons.append("method_mismatch")
        if req_bases and basis_ok is False:
            skip_reasons.append("basis_mismatch")

        use_payload = None if skip_reasons else raw_payload
        effective_row_payloads.append(use_payload)
        if use_payload is not None and mid not in payload_by_graph_id:
            payload_by_graph_id[mid] = use_payload

        audit_rows.append(
            {
                "data_row": idx + 1,
                "dataset_id": mid,
                "qc_id": qid if qid is not None else "",
                "match_method": match_methods[idx],
                "used_in_dataset": use_payload is not None,
                "qc_job_type": qc_meta.get("qc_job_type", ""),
                **(raw_payload.get("source", {}) if raw_payload else {}),
                "qc_file": raw_payload.get("qc_file", "") if raw_payload is not None else "",
                "qc_method": qc_method,
                "qc_method_norm": qc_method_norm,
                "qc_basis": qc_basis,
                "qc_solvent": qc_solvent,
                "qc_charge": ("" if qc_charge is None else int(qc_charge)),
                "qc_multiplicity": ("" if qc_mult is None else int(qc_mult)),
                "smiles_formal_charge": ("" if smi_full_q is None else int(smi_full_q)),
                "smiles_frag_charge": ("" if smi_frag_q is None else int(smi_frag_q)),
                "charge_match": ("" if c_match is None else bool(c_match)),
                "method_match": ("" if method_ok is None else bool(method_ok)),
                "smiles_heavy_formula": smi_f,
                "qc_heavy_formula": qc_f,
                "formula_match": ("" if f_match is None else bool(f_match)),
                "skipped_due_to_mismatch": raw_payload is not None and bool(skip_reasons),
                "skipped_reason": ";".join(skip_reasons),
                "dataset_smiles": smi,
                "ref_smiles": ref_smiles[idx],
            }
        )

    audit_csv_path = out_csv.with_suffix(".alignment_audit.csv")
    source_exports = {}
    if e_mode:
        source_exports = export_sources(out_csv, e_sources, payload_by_qc_id, warnings_by_id, audit_rows)

    if verify_formula and (formula_matched + formula_mismatched) > 0:
        emit_step_result(
            f"[Multiwfn] Heavy-atom formula verification: matched={formula_matched}, "
            f"mismatched={formula_mismatched}, unverified={formula_unverified} | "
            f"audit='{audit_csv_path}'"
        )
        if formula_mismatched > 0 and (
            formula_mismatched / float(formula_matched + formula_mismatched) > 0.10
        ):
            emit_step_result(
                "[Multiwfn] WARNING: >10% heavy-atom formula mismatches detected! "
                "Please inspect alignment_audit.csv (check --qc-index-csv / --qc-index-start / --id-offset / Pre vs Post SMILES)."
            )

    if method_norm_counts or basis_counts or (charge_matched + charge_mismatched) > 0:
        emit_step_result(
            f"[Multiwfn] QC consistency audit: methods={method_norm_counts} | "
            f"basis={basis_counts} | solvent={solvent_counts} | "
            f"charge_match={charge_matched}, charge_mismatch={charge_mismatched}, unverified={charge_unverified}"
        )
        if len(method_norm_counts) > 1 and not req_methods:
            dominant_method = max(method_norm_counts.items(), key=lambda kv: kv[1])[0]
            emit_step_result(
                f"[Multiwfn] WARNING: Multiple DFT functionals detected ({method_norm_counts})! "
                "Mixing functionals (e.g. B3LYP vs wB97XD) shifts HOMO/LUMO/gap by ~2-4 eV and can degrade ML models. "
                f"Consider re-running with `--required-method {dominant_method}` or recomputing QC at a uniform level of theory."
            )
        if charge_mismatched > 0 and not skip_charge_mismatch:
            emit_step_result(
                f"[Multiwfn] WARNING: {charge_mismatched} molecule(s) have QC net charge disagreeing with SMILES formal charge! "
                "Inspect `charge_match=False` in alignment_audit.csv, or re-run with `--skip-charge-mismatch` to exclude corrupted wavefunctions."
            )

    # 2. Merge global features into output dataset CSV
    all_global_cols = sorted(
        {
            col
            for payload in effective_row_payloads
            if payload is not None
            for col in payload.get("globals", {}).keys()
        }
    )
    out_df = df.copy()
    for col in all_global_cols:
        out_df[col] = [
            (payload.get("globals", {}).get(col, np.nan) if payload is not None else np.nan)
            for payload in effective_row_payloads
        ]
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 3. Optionally enrich 3D molecular graph files without mutating source graph_dir
    planned_node_cols, planned_edge_cols = _planned_graph_columns(active_tasks)
    if e_mode:
        # Leave CM5 missing on unmatched rows, including partial extractions.
        planned_node_cols.append("cm5_charge")
    graph_alignment_counts: dict[str, int] = {}
    if graph_dir is not None and output_graph_dir is not None:
        g_src = Path(graph_dir)
        g_dst = Path(output_graph_dir)
        if not g_src.exists():
            raise FileNotFoundError(f"Source graph directory not found: {g_src}")
        if g_src.resolve() == g_dst.resolve():
            raise ValueError("Choose a separate output graph directory")
        g_dst.mkdir(parents=True, exist_ok=True)
        status_by_id = {}

        graph_ids_on_disk = [
            p.name[:-10]
            for p in sorted(g_src.glob("*_nodes.csv"))
        ]
        all_graph_ids = list(dict.fromkeys(unique_mol_ids + graph_ids_on_disk))
        for gid in all_graph_ids:
            status = _enrich_graph_files_for_molecule(
                mol_id=gid,
                graph_dir=g_src,
                output_graph_dir=g_dst,
                planned_node_cols=planned_node_cols,
                planned_edge_cols=planned_edge_cols,
                mol_payload=payload_by_graph_id.get(gid),
                coord_tol_ang=coord_tol_ang,
            )
            graph_alignment_counts[status] = graph_alignment_counts.get(status, 0) + 1
            status_by_id[gid] = status
        for entry in audit_rows:
            entry["graph_alignment"] = status_by_id[entry["dataset_id"]]

        emit_step_result(
            f"[Multiwfn] Enriched 3D graphs written to '{g_dst}' | "
            f"added_node_cols={len(planned_node_cols)} | added_edge_cols={len(planned_edge_cols)} | "
            f"alignment={graph_alignment_counts}"
        )

    pd.DataFrame(audit_rows).to_csv(audit_csv_path, index=False, encoding="utf-8-sig")
    elapsed = float(time.time() - t0)
    n_with_globals = sum(
        1 for payload in effective_row_payloads if payload is not None and payload.get("globals")
    )
    summary: dict[str, Any] = {
        "dataset_path": str(dataset_path),
        "qc_dir": str(qc_root),
        "output_dataset": str(out_csv),
        "alignment_audit_csv": str(audit_csv_path),
        "qc_index_csv": str(qc_index_csv) if qc_index_csv is not None else None,
        "qc_index_start": int(qc_index_start) if qc_index_csv is not None else None,
        "id_offset": int(id_offset),
        "graph_dir": str(graph_dir) if graph_dir is not None else None,
        "output_graph_dir": str(output_graph_dir) if output_graph_dir is not None else None,
        "work_dir": str(work_root),
        "filename_pattern": filename_pattern,
        "n_source_jobs": len(jobs),
        "source_exports": source_exports,
        "cm5_count": sum(bool(p["cm5_charges"]) for p in payload_by_qc_id.values()),
        "tasks": active_tasks,
        "charge_method": charge_method,
        "n_rows": int(len(df)),
        "n_unique_molecules": int(len(unique_mol_ids)),
        "n_unique_qc_ids": int(len(unique_qc_ids)),
        "n_rows_with_global_features": int(n_with_globals),
        "n_with_warnings": int(len(warnings_by_id)),
        "qc_match_methods": qc_match_counts,
        "formula_verification": {
            "enabled": bool(verify_formula),
            "skip_formula_mismatch": bool(skip_formula_mismatch),
            "matched": int(formula_matched),
            "mismatched": int(formula_mismatched),
            "unverified": int(formula_unverified),
        },
        "qc_consistency_audit": {
            "method_counts": method_counts,
            "method_norm_counts": method_norm_counts,
            "basis_counts": basis_counts,
            "solvent_counts": solvent_counts,
            "charge_counts": charge_counts,
            "charge_verification": {
                "enabled": bool(verify_charge),
                "skip_charge_mismatch": bool(skip_charge_mismatch),
                "matched": int(charge_matched),
                "mismatched": int(charge_mismatched),
                "unverified": int(charge_unverified),
            },
            "level_of_theory_filter": {
                "required_method": required_method,
                "required_basis": required_basis,
                "skipped_method_mismatch": int(skipped_method_count),
                "skipped_basis_mismatch": int(skipped_basis_count),
            },
            "sample_charge_mismatches": sample_charge_mismatches,
            "sample_method_mismatches": sample_method_mismatches,
        },
        "task_success_counts": task_success_counts,
        "added_global_columns": all_global_cols,
        "added_graph_node_columns": planned_node_cols if graph_dir is not None else [],
        "added_graph_edge_columns": planned_edge_cols if graph_dir is not None else [],
        "graph_alignment_counts": graph_alignment_counts,
        "elapsed_seconds": elapsed,
        "sample_formula_mismatches": sample_mismatches,
        "sample_warnings": dict(list(warnings_by_id.items())[:20]),
    }

    summary_path = out_csv.with_suffix(".multiwfn_summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    emit_step_result(
        f"Single-point + Multiwfn extraction finished in {elapsed:.1f}s | "
        f"output='{out_csv}' | global_cols={len(all_global_cols)} | summary='{summary_path}'"
    )
    return summary
