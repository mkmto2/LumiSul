"""Batch sTDA / sTD-DFT and ground-state single-point wavefunction feature extraction.

Supports:
  1. Pure-Python extraction of ground-state FMO (HOMO/LUMO/Gap/HOMO-1/LUMO+1),
     Koopmans CDFT (mu, eta, softness, electrophilicity omega), and dipole magnitude
     directly from Gaussian ``.fchk``/``.fch`` or ``.molden``/``.molden.input`` files.
  2. Automatic ``.fchk -> .molden`` conversion via Multiwfn (``100 -> 2 -> 6``).
  3. Parallel per-molecule execution of Grimme's ``stda`` (sTDA or full RPA sTD-DFT)
     in isolated working directories (preventing ``tda.dat`` collisions), plus optional
     ``xtb4stda -> stda -xtb`` mode for rapid screening of new molecules without DFT.
  4. Robust dual-source parsing of ``stda`` stdout tables and ``tda.dat`` into physical
     Delta-Learning baselines (S1, lowest-energy bright state, brightest state, and
     Gaussian-broadened UV-Vis spectrum peak) and rich excited-state descriptors.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from lumisul_training.data import read_tabular_file
from lumisul_training.metrics import HC_EV_NM, compute_regression_metrics
from lumisul_training.runtime import emit_step_result

HARTREE_TO_EV = 27.211386245988
AU_TO_DEBYE = 2.541746473

FUNCTIONAL_AX_PRESETS: dict[str, float | None] = {
    "b3lyp": 0.20,
    "b3pw91": 0.20,
    "pbe0": 0.25,
    "pbe1pbe": 0.25,
    "bhlyp": 0.50,
    "bhandhlyp": 0.50,
    "m062x": 0.54,
    "m06-2x": 0.54,
    "cam-b3lyp": None,
    "wb97xd": None,
    "xtb": None,
}

DEFAULT_DELTA_BASELINE_CANDIDATES = (
    "stddft_first_bright_nm",
    "stddft_spec_peak_nm",
    "stddft_bright_nm",
    "stddft_s1_nm",
    "qc_gap_nm",
)


@dataclass(frozen=True)
class ExcitedState:
    """Single electronic excited state parsed from sTDA / sTD-DFT output."""

    index: int
    energy_ev: float
    wavelength_nm: float
    f_length: float
    f_velocity: float | None = None
    r_length: float | None = None
    r_velocity: float | None = None


def _compute_fmo_cdft_summary(
    occupied_ev: list[float],
    virtual_ev: list[float],
) -> dict[str, float]:
    """Build standardized FMO + Koopmans CDFT descriptors from occupied & virtual orbital energies (eV)."""
    out: dict[str, float] = {}
    if not occupied_ev or not virtual_ev:
        return out

    occ_sorted = sorted(float(v) for v in occupied_ev)
    vir_sorted = sorted(float(v) for v in virtual_ev)

    homo = occ_sorted[-1]
    lumo = vir_sorted[0]
    gap = max(1e-4, lumo - homo)
    mu = 0.5 * (homo + lumo)
    eta = gap
    softness = 1.0 / eta
    omega = (mu * mu) / (2.0 * eta)

    out["qc_homo_ev"] = float(homo)
    out["qc_lumo_ev"] = float(lumo)
    out["qc_gap_ev"] = float(gap)
    out["qc_gap_nm"] = float(HC_EV_NM / gap)
    out["qc_cdft_mu_ev"] = float(mu)
    out["qc_cdft_eta_ev"] = float(eta)
    out["qc_cdft_softness_ev"] = float(softness)
    out["qc_cdft_omega_ev"] = float(omega)

    if len(occ_sorted) >= 2:
        homo1 = occ_sorted[-2]
        out["qc_homo1_ev"] = float(homo1)
        out["qc_gap_h1_l_ev"] = float(max(1e-4, lumo - homo1))
        out["qc_homo_homo1_gap_ev"] = float(homo - homo1)
    if len(vir_sorted) >= 2:
        lumo1 = vir_sorted[1]
        out["qc_lumo1_ev"] = float(lumo1)
        out["qc_gap_h_l1_ev"] = float(max(1e-4, lumo1 - homo))
        out["qc_lumo1_lumo_gap_ev"] = float(lumo1 - lumo)

    return out


def parse_fchk_electronic_features(fchk_path: str | Path) -> dict[str, float]:
    """Parse ground-state FMO, Koopmans CDFT, dipole magnitude, and SCF energy directly from Gaussian ``.fchk``."""
    lines = Path(fchk_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    n_alpha: int | None = None
    n_beta: int | None = None
    scf_energy: float | None = None
    alpha_orb: list[float] | None = None
    beta_orb: list[float] | None = None
    dipole_au: list[float] | None = None

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if line.startswith("Number of alpha electrons"):
            parts = line.split()
            try:
                n_alpha = int(parts[-1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("Number of beta electrons"):
            parts = line.split()
            try:
                n_beta = int(parts[-1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("SCF Energy"):
            parts = line.split()
            try:
                scf_energy = float(parts[-1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("Alpha Orbital Energies"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                count = int(m.group(1))
                vals: list[float] = []
                i += 1
                while i < n_lines and len(vals) < count:
                    for tok in lines[i].split():
                        try:
                            vals.append(float(tok))
                        except ValueError:
                            break
                    i += 1
                alpha_orb = vals[:count]
                continue
        elif line.startswith("Beta Orbital Energies"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                count = int(m.group(1))
                vals = []
                i += 1
                while i < n_lines and len(vals) < count:
                    for tok in lines[i].split():
                        try:
                            vals.append(float(tok))
                        except ValueError:
                            break
                    i += 1
                beta_orb = vals[:count]
                continue
        elif line.startswith("Dipole Moment"):
            m = re.search(r"N=\s*(\d+)", line)
            if m:
                count = int(m.group(1))
                vals = []
                i += 1
                while i < n_lines and len(vals) < count:
                    for tok in lines[i].split():
                        try:
                            vals.append(float(tok))
                        except ValueError:
                            break
                    i += 1
                dipole_au = vals[:count]
                continue
        i += 1

    occ_ev: list[float] = []
    vir_ev: list[float] = []
    if alpha_orb and n_alpha is not None and 0 < n_alpha < len(alpha_orb):
        occ_ev.extend(v * HARTREE_TO_EV for v in alpha_orb[:n_alpha])
        vir_ev.extend(v * HARTREE_TO_EV for v in alpha_orb[n_alpha:])
    if beta_orb and n_beta is not None and 0 < n_beta < len(beta_orb):
        occ_ev.extend(v * HARTREE_TO_EV for v in beta_orb[:n_beta])
        vir_ev.extend(v * HARTREE_TO_EV for v in beta_orb[n_beta:])

    out = _compute_fmo_cdft_summary(occ_ev, vir_ev)
    if dipole_au and len(dipole_au) >= 3:
        mu_mag = math.sqrt(sum(v * v for v in dipole_au[:3])) * AU_TO_DEBYE
        out["qc_dipole_debye"] = float(mu_mag)
    if scf_energy is not None and math.isfinite(scf_energy):
        out["qc_scf_energy_hartree"] = float(scf_energy)
    return out


def parse_molden_electronic_features(molden_path: str | Path) -> dict[str, float]:
    """Parse ground-state FMO & Koopmans CDFT descriptors directly from a ``.molden`` file."""
    lines = Path(molden_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    in_mo = False
    cur_ene: float | None = None
    cur_occ: float | None = None
    occ_ev: list[float] = []
    vir_ev: list[float] = []

    def _flush() -> None:
        nonlocal cur_ene, cur_occ
        if cur_ene is not None and cur_occ is not None:
            ev = cur_ene * HARTREE_TO_EV
            if cur_occ > 0.5:
                occ_ev.append(ev)
            else:
                vir_ev.append(ev)
        cur_ene = None
        cur_occ = None

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            if in_mo:
                _flush()
            in_mo = s.lower() == "[mo]"
            continue
        if not in_mo:
            continue

        low = s.lower()
        if low.startswith("sym="):
            _flush()
        elif low.startswith("ene="):
            if cur_ene is not None and cur_occ is not None:
                _flush()
            try:
                cur_ene = float(s.split("=", 1)[1].strip().replace("D", "E").replace("d", "e"))
            except ValueError:
                cur_ene = None
        elif low.startswith("occup="):
            try:
                cur_occ = float(s.split("=", 1)[1].strip().replace("D", "E").replace("d", "e"))
            except ValueError:
                cur_occ = None
            _flush()

    if in_mo:
        _flush()
    return _compute_fmo_cdft_summary(occ_ev, vir_ev)


def _parse_stda_stdout_table(stdout_text: str) -> list[ExcitedState]:
    """Parse Grimme ``stda`` standard output excitation table (``state eV nm fL fV ...``)."""
    states: list[ExcitedState] = []
    in_table = False
    for raw in stdout_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if "state" in low and "ev" in low and "nm" in low and ("fl" in low or "f_l" in low):
            in_table = True
            continue
        if not in_table:
            continue
        if set(line) <= {"-", "=", "*"}:
            continue

        toks = line.split()
        if len(toks) < 4:
            if states:
                break
            continue
        try:
            idx = int(toks[0])
            ev = float(toks[1])
            nm = float(toks[2])
            f_l = float(toks[3])
            f_v = float(toks[4]) if len(toks) >= 5 else None
            r_l = float(toks[5]) if len(toks) >= 6 else None
            r_v = float(toks[6]) if len(toks) >= 7 else None
        except ValueError:
            if states:
                break
            continue

        if ev > 0.0 and nm > 0.0 and math.isfinite(f_l):
            states.append(
                ExcitedState(
                    index=idx,
                    energy_ev=ev,
                    wavelength_nm=nm,
                    f_length=max(0.0, f_l),
                    f_velocity=(max(0.0, f_v) if f_v is not None and math.isfinite(f_v) else None),
                    r_length=(r_l if r_l is not None and math.isfinite(r_l) else None),
                    r_velocity=(r_v if r_v is not None and math.isfinite(r_v) else None),
                )
            )
    return states


def _parse_tda_dat(tda_dat_path: str | Path) -> list[ExcitedState]:
    """Parse Grimme ``stda`` ``tda.dat`` file (header flags + ``DATXY`` block)."""
    path = Path(tda_dat_path)
    if not path.is_file():
        return []

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    is_nm_scale = False
    in_data = False
    states: list[ExcitedState] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        up = line.upper()
        if not in_data:
            if up.startswith("NM"):
                is_nm_scale = True
            elif up.startswith("EV"):
                is_nm_scale = False
            elif up.startswith("DATXY"):
                in_data = True
            continue

        toks = line.split()
        if len(toks) < 3:
            continue
        try:
            idx = int(toks[0])
            val_e = float(toks[1])
            f_l = float(toks[2])
            f_v = float(toks[3]) if len(toks) >= 4 else None
            r_l = float(toks[4]) if len(toks) >= 5 else None
            r_v = float(toks[5]) if len(toks) >= 6 else None
        except ValueError:
            continue

        if val_e <= 0.0 or not math.isfinite(f_l):
            continue
        if is_nm_scale:
            nm = val_e
            ev = HC_EV_NM / nm
        else:
            ev = val_e
            nm = HC_EV_NM / ev

        states.append(
            ExcitedState(
                index=idx,
                energy_ev=float(ev),
                wavelength_nm=float(nm),
                f_length=max(0.0, float(f_l)),
                f_velocity=(max(0.0, float(f_v)) if f_v is not None and math.isfinite(f_v) else None),
                r_length=(float(r_l) if r_l is not None and math.isfinite(r_l) else None),
                r_velocity=(float(r_v) if r_v is not None and math.isfinite(r_v) else None),
            )
        )
    return states


def parse_stda_states(
    tda_dat_path: str | Path | None = None,
    stdout_text: str | None = None,
) -> list[ExcitedState]:
    """Parse excited states using ``stda`` stdout first, falling back to ``tda.dat``."""
    states = _parse_stda_stdout_table(stdout_text or "")
    if not states and tda_dat_path is not None:
        states = _parse_tda_dat(tda_dat_path)
    states.sort(key=lambda s: s.energy_ev)
    return states


def _compute_gaussian_spectrum_peak(
    states: list[ExcitedState],
    min_nm: float,
    max_nm: float,
    sigma_ev: float = 0.30,
) -> tuple[float, float]:
    """Simulate Gaussian-broadened UV-Vis envelope and locate the lowest-energy prominent absorption peak."""
    e_lo = HC_EV_NM / float(max_nm)
    e_hi = HC_EV_NM / float(min_nm)
    grid = np.linspace(e_lo, e_hi, 1200, dtype=np.float64)

    energies = np.asarray([s.energy_ev for s in states], dtype=np.float64)
    osc = np.asarray([s.f_length for s in states], dtype=np.float64)
    if float(osc.sum()) <= 1e-12:
        return float(states[0].energy_ev), float(states[0].wavelength_nm)

    diff = grid[:, None] - energies[None, :]
    spec = np.sum(osc[None, :] * np.exp(-0.5 * (diff / float(sigma_ev)) ** 2), axis=1)
    max_spec = float(spec.max())
    if max_spec <= 1e-12:
        return float(states[0].energy_ev), float(states[0].wavelength_nm)

    # Locate local maxima above 25% of peak intensity and pick the lowest-energy prominent band
    prominent_peaks: list[int] = []
    for k in range(1, len(spec) - 1):
        if spec[k] >= spec[k - 1] and spec[k] > spec[k + 1] and spec[k] >= 0.25 * max_spec:
            prominent_peaks.append(k)

    best_idx = prominent_peaks[0] if prominent_peaks else int(np.argmax(spec))
    peak_ev = float(grid[best_idx])
    return peak_ev, float(HC_EV_NM / peak_ev)


def summarize_excited_states(
    states: list[ExcitedState],
    min_nm: float = 250.0,
    max_nm: float = 1200.0,
    bright_f_threshold: float = 0.05,
    sigma_ev: float = 0.30,
) -> dict[str, float]:
    """Convert raw sTDA/sTD-DFT states into Delta-Learning baselines & spectral features."""
    if not states:
        return {}

    ordered = sorted(states, key=lambda s: s.energy_ev)
    s1 = ordered[0]
    in_win = [s for s in ordered if min_nm <= s.wavelength_nm <= max_nm]
    pool = in_win if in_win else ordered

    bright_candidates = [s for s in pool if s.f_length >= float(bright_f_threshold)]
    brightest = max(pool, key=lambda s: s.f_length)
    first_bright = bright_candidates[0] if bright_candidates else brightest

    spec_ev, spec_nm = _compute_gaussian_spectrum_peak(
        ordered, min_nm=min_nm, max_nm=max_nm, sigma_ev=sigma_ev
    )

    # Oscillator-strength weighted average transition energy in window
    w_osc = np.asarray([s.f_length for s in pool], dtype=np.float64)
    e_pool = np.asarray([s.energy_ev for s in pool], dtype=np.float64)
    sum_f = float(w_osc.sum())
    if sum_f > 1e-8:
        fw_ev = float(np.sum(w_osc * e_pool) / sum_f)
    else:
        fw_ev = float(first_bright.energy_ev)

    out: dict[str, float] = {
        "stddft_s1_ev": float(s1.energy_ev),
        "stddft_s1_nm": float(s1.wavelength_nm),
        "stddft_s1_f": float(s1.f_length),
        "stddft_first_bright_ev": float(first_bright.energy_ev),
        "stddft_first_bright_nm": float(first_bright.wavelength_nm),
        "stddft_first_bright_f": float(first_bright.f_length),
        "stddft_bright_ev": float(brightest.energy_ev),
        "stddft_bright_nm": float(brightest.wavelength_nm),
        "stddft_bright_f": float(brightest.f_length),
        "stddft_spec_peak_ev": float(spec_ev),
        "stddft_spec_peak_nm": float(spec_nm),
        "stddft_f_weighted_ev": float(fw_ev),
        "stddft_f_weighted_nm": float(HC_EV_NM / max(fw_ev, 1e-3)),
        "stddft_sum_f_vis": float(sum_f),
        "stddft_n_states_vis": float(len(in_win)),
    }

    if len(ordered) >= 2:
        s2 = ordered[1]
        out["stddft_s2_ev"] = float(s2.energy_ev)
        out["stddft_s2_f"] = float(s2.f_length)
        out["stddft_s2_s1_gap_ev"] = float(max(0.0, s2.energy_ev - s1.energy_ev))
    else:
        out["stddft_s2_ev"] = float(s1.energy_ev)
        out["stddft_s2_f"] = float(s1.f_length)
        out["stddft_s2_s1_gap_ev"] = 0.0

    if first_bright.f_velocity is not None and first_bright.f_velocity > 1e-4:
        out["stddft_fL_fV_ratio"] = float(
            np.clip(first_bright.f_length / first_bright.f_velocity, 0.0, 10.0)
        )
    else:
        out["stddft_fL_fV_ratio"] = 1.0

    return out


def convert_fchk_to_molden_via_multiwfn(
    fchk_path: Path,
    out_molden_path: Path,
    multiwfn_exe: str = "Multiwfn",
    molden_menu_option: str = "6",
    timeout_sec: int = 120,
) -> Path:
    """Convert Gaussian ``.fchk``/``.fch`` to ``.molden`` using Multiwfn (``100 -> 2 -> 6``)."""
    work_dir = out_molden_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    stdin_script = f"100\n2\n{molden_menu_option}\n{out_molden_path.name}\n0\nq\n"

    proc = subprocess.run(
        [multiwfn_exe, str(fchk_path.resolve())],
        input=stdin_script,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if not out_molden_path.is_file() or out_molden_path.stat().st_size == 0:
        raise RuntimeError(
            f"Multiwfn failed to export '{out_molden_path.name}' from '{fchk_path.name}' "
            f"(exit={proc.returncode}). Tail: {(proc.stdout + proc.stderr)[-400:]}"
        )
    return out_molden_path


def run_stda_command(
    molden_or_xyz_path: Path,
    mol_work_dir: Path,
    stda_exe: str = "stda",
    xtb4stda_exe: str = "xtb4stda",
    method: str = "stddft",
    energy_cutoff_ev: float = 7.0,
    ax: float | None = None,
    extra_stda_args: list[str] | None = None,
    timeout_sec: int = 180,
) -> tuple[Path | None, str]:
    """Run Grimme ``stda`` (sTDA/sTD-DFT or xTB-sTDA/sTD-DFT) in an isolated working directory."""
    mol_work_dir.mkdir(parents=True, exist_ok=True)
    log_path = mol_work_dir / "stda.log"
    tda_path = mol_work_dir / "tda.dat"

    use_rpa = method in ("stddft", "xtb_stddft")
    use_xtb = method in ("xtb_stda", "xtb_stddft")

    if use_xtb:
        xtb_proc = subprocess.run(
            [xtb4stda_exe, str(molden_or_xyz_path.resolve())],
            cwd=str(mol_work_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if not (mol_work_dir / "wfn.xtb").is_file():
            raise RuntimeError(
                f"xtb4stda failed for '{molden_or_xyz_path.name}' (exit={xtb_proc.returncode}). "
                f"Tail: {(xtb_proc.stdout + xtb_proc.stderr)[-400:]}"
            )
        cmd = [stda_exe, "-xtb", "-e", str(energy_cutoff_ev)]
    else:
        cmd = [stda_exe, "-f", str(molden_or_xyz_path.resolve()), "-e", str(energy_cutoff_ev)]
        if ax is not None:
            cmd.extend(["-ax", f"{float(ax):.4f}"])

    if use_rpa:
        cmd.append("-rpa")
    if extra_stda_args:
        cmd.extend(extra_stda_args)

    proc = subprocess.run(
        cmd,
        cwd=str(mol_work_dir),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    stdout_all = proc.stdout or ""
    log_path.write_text(stdout_all + "\n" + (proc.stderr or ""), encoding="utf-8")

    if proc.returncode != 0 and not tda_path.is_file():
        raise RuntimeError(
            f"stda failed for '{molden_or_xyz_path.name}' (exit={proc.returncode}). "
            f"Tail: {(stdout_all + (proc.stderr or ''))[-400:]}"
        )
    return (tda_path if tda_path.is_file() else None), stdout_all


def _find_qc_file_for_id(
    qc_dir: Path,
    mol_id: str,
    filename_pattern: str = "{id}",
) -> dict[str, Path]:
    """Locate matching wavefunction / geometry / precomputed sTD-DFT files for one molecule ID."""
    stem = filename_pattern.format(id=mol_id)
    found: dict[str, Path] = {}
    candidates = [
        ("molden", [f"{stem}.molden", f"{stem}.molden.input", f"{stem}.molden.inp"]),
        ("fchk", [f"{stem}.fchk", f"{stem}.fch"]),
        ("xyz", [f"{stem}.xyz"]),
        ("tda_dat", [f"{stem}_tda.dat", f"{stem}.tda.dat"]),
        ("stda_log", [f"{stem}_stda.log", f"{stem}.stda.out", f"{stem}.stda.log"]),
    ]
    for kind, names in candidates:
        for name in names:
            p = qc_dir / name
            if p.is_file():
                found[kind] = p
                break
        # Also check per-molecule subdirectory <qc_dir>/<stem>/tda.dat
        if kind == "tda_dat" and kind not in found:
            sub_tda = qc_dir / stem / "tda.dat"
            if sub_tda.is_file():
                found[kind] = sub_tda
        if kind == "stda_log" and kind not in found:
            sub_log = qc_dir / stem / "stda.log"
            if sub_log.is_file():
                found[kind] = sub_log
    return found


def _process_single_molecule(
    mol_id: str,
    qc_dir: Path,
    work_dir: Path,
    method: str,
    stda_exe: str,
    multiwfn_exe: str,
    xtb4stda_exe: str,
    molden_menu_option: str,
    energy_cutoff_ev: float,
    ax: float | None,
    extra_stda_args: list[str] | None,
    min_nm: float,
    max_nm: float,
    bright_f_threshold: float,
    sigma_ev: float,
    filename_pattern: str,
    skip_existing: bool,
    timeout_sec: int,
) -> tuple[str, dict[str, float], str | None]:
    """Extract ground-state QC + excited-state sTDA/sTD-DFT descriptors for one molecule."""
    found = _find_qc_file_for_id(qc_dir, mol_id, filename_pattern=filename_pattern)
    if not found:
        return mol_id, {}, f"No matching .molden/.fchk/.xyz/tda.dat found for id='{mol_id}'"

    mol_work = work_dir / str(mol_id)
    feats: dict[str, float] = {}

    # 1. Ground-state electronic features (pure Python, zero extra QC compute)
    if "fchk" in found:
        feats.update(parse_fchk_electronic_features(found["fchk"]))
    elif "molden" in found:
        feats.update(parse_molden_electronic_features(found["molden"]))

    if method == "qc_only":
        if not feats:
            return mol_id, {}, f"No FMO/orbital data parsed for id='{mol_id}'"
        return mol_id, feats, None

    # 2. Reuse cached or precomputed sTDA/sTD-DFT output if available
    cached_tda = mol_work / "tda.dat"
    cached_log = mol_work / "stda.log"
    tda_path: Path | None = None
    stdout_text: str | None = None

    if "tda_dat" in found or "stda_log" in found:
        tda_path = found.get("tda_dat")
        if "stda_log" in found:
            stdout_text = found["stda_log"].read_text(encoding="utf-8", errors="ignore")
    elif skip_existing and (cached_tda.is_file() or cached_log.is_file()):
        tda_path = cached_tda if cached_tda.is_file() else None
        if cached_log.is_file():
            stdout_text = cached_log.read_text(encoding="utf-8", errors="ignore")
    else:
        # 3. Run sTDA / sTD-DFT
        if method in ("xtb_stda", "xtb_stddft"):
            if "xyz" not in found:
                return mol_id, feats, f"Method '{method}' requires '{mol_id}.xyz' in {qc_dir}"
            tda_path, stdout_text = run_stda_command(
                molden_or_xyz_path=found["xyz"],
                mol_work_dir=mol_work,
                stda_exe=stda_exe,
                xtb4stda_exe=xtb4stda_exe,
                method=method,
                energy_cutoff_ev=energy_cutoff_ev,
                ax=None,
                extra_stda_args=extra_stda_args,
                timeout_sec=timeout_sec,
            )
        else:
            molden_path = found.get("molden")
            if molden_path is None:
                if "fchk" not in found:
                    return (
                        mol_id,
                        feats,
                        f"Neither .molden nor .fchk found for id='{mol_id}' in {qc_dir}",
                    )
                converted = mol_work / f"{mol_id}.molden"
                if skip_existing and converted.is_file() and converted.stat().st_size > 0:
                    molden_path = converted
                else:
                    molden_path = convert_fchk_to_molden_via_multiwfn(
                        fchk_path=found["fchk"],
                        out_molden_path=converted,
                        multiwfn_exe=multiwfn_exe,
                        molden_menu_option=molden_menu_option,
                        timeout_sec=timeout_sec,
                    )
            if not feats:
                feats.update(parse_molden_electronic_features(molden_path))
            tda_path, stdout_text = run_stda_command(
                molden_or_xyz_path=molden_path,
                mol_work_dir=mol_work,
                stda_exe=stda_exe,
                xtb4stda_exe=xtb4stda_exe,
                method=method,
                energy_cutoff_ev=energy_cutoff_ev,
                ax=ax,
                extra_stda_args=extra_stda_args,
                timeout_sec=timeout_sec,
            )

    states = parse_stda_states(tda_dat_path=tda_path, stdout_text=stdout_text)
    if not states:
        return mol_id, feats, f"No excited states parsed from sTDA/sTD-DFT output for id='{mol_id}'"

    feats.update(
        summarize_excited_states(
            states,
            min_nm=min_nm,
            max_nm=max_nm,
            bright_f_threshold=bright_f_threshold,
            sigma_ev=sigma_ev,
        )
    )
    return mol_id, feats, None


def extract_stddft_for_dataset(
    dataset_path: str | Path,
    qc_dir: str | Path,
    output_dataset: str | Path,
    work_dir: str | Path | None = None,
    id_col: str | None = None,
    smiles_col: str | None = None,
    id_offset: int = 0,
    qc_index_csv: str | Path | None = None,
    qc_index_smiles_col: str | None = None,
    qc_index_start: int = 2,
    target_col: str | None = None,
    sheet_name: int | str = 0,
    method: str = "stddft",  # "stddft" | "stda" | "xtb_stddft" | "xtb_stda" | "qc_only"
    functional: str | None = "b3lyp",
    ax: float | None = None,
    energy_cutoff_ev: float = 7.0,
    min_nm: float = 250.0,
    max_nm: float = 1200.0,
    bright_f_threshold: float = 0.05,
    sigma_ev: float = 0.30,
    stda_exe: str = "stda",
    multiwfn_exe: str = "Multiwfn",
    xtb4stda_exe: str = "xtb4stda",
    molden_menu_option: str = "6",
    extra_stda_args: list[str] | None = None,
    filename_pattern: str = "{id}",
    workers: int = 4,
    skip_existing: bool = True,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Batch-extract ground-state QC + sTDA/sTD-DFT features and merge them onto a dataset CSV."""
    from lumisul_training.quantum.multiwfn import resolve_qc_id_mapping

    t0 = time.time()
    df = read_tabular_file(dataset_path, sheet_name=sheet_name)
    qc_root = Path(qc_dir)
    if not qc_root.exists():
        raise FileNotFoundError(f"Quantum chemistry directory not found: {qc_root}")

    out_csv = Path(output_dataset)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path(work_dir) if work_dir is not None else (out_csv.parent / "stddft_work")
    work_root.mkdir(parents=True, exist_ok=True)

    resolved_ax = ax
    if resolved_ax is None and functional:
        resolved_ax = FUNCTIONAL_AX_PRESETS.get(functional.strip().lower())

    _, qc_ids, match_methods, _, _ = resolve_qc_id_mapping(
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

    unique_ids = list(dict.fromkeys(qid for qid in qc_ids if qid is not None))
    emit_step_result(
        f"=== sTDA/sTD-DFT Batch Extractor | method={method} | unique_qc_ids={len(unique_ids)} | "
        f"functional={functional} (ax={resolved_ax}) | cutoff={energy_cutoff_ev} eV | workers={workers} | "
        f"qc_mapping={qc_match_counts} ==="
    )

    results_map: dict[str, dict[str, float]] = {}
    failures: dict[str, str] = {}

    def _run_one(mid: str):
        try:
            return _process_single_molecule(
                mol_id=mid,
                qc_dir=qc_root,
                work_dir=work_root,
                method=method,
                stda_exe=stda_exe,
                multiwfn_exe=multiwfn_exe,
                xtb4stda_exe=xtb4stda_exe,
                molden_menu_option=molden_menu_option,
                energy_cutoff_ev=energy_cutoff_ev,
                ax=resolved_ax,
                extra_stda_args=extra_stda_args,
                min_nm=min_nm,
                max_nm=max_nm,
                bright_f_threshold=bright_f_threshold,
                sigma_ev=sigma_ev,
                filename_pattern=filename_pattern,
                skip_existing=skip_existing,
                timeout_sec=timeout_sec,
            )
        except Exception as exc:
            return mid, {}, str(exc)

    n_done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        fut_map = {ex.submit(_run_one, mid): mid for mid in unique_ids}
        for fut in as_completed(fut_map):
            mid, fdict, err = fut.result()
            n_done += 1
            if fdict:
                results_map[mid] = fdict
            if err:
                failures[mid] = err
            if n_done % max(1, min(25, len(unique_ids))) == 0 or n_done == len(unique_ids):
                emit_step_result(
                    f"[QC-Extract] {n_done}/{len(unique_ids)} processed | "
                    f"succeeded={len(results_map)} | warnings/failures={len(failures)}"
                )

    all_new_cols = sorted({k for d in results_map.values() for k in d.keys()})
    out_df = df.copy()
    for col in all_new_cols:
        out_df[col] = [
            (results_map.get(qid, {}).get(col, np.nan) if qid is not None else np.nan)
            for qid in qc_ids
        ]
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Optional pre-ML baseline benchmark against experimental target
    baseline_benchmarks: dict[str, Any] = {}
    if target_col and target_col in out_df.columns:
        yt_series = pd.to_numeric(out_df[target_col], errors="coerce")
        for bcol in DEFAULT_DELTA_BASELINE_CANDIDATES:
            if bcol not in out_df.columns:
                continue
            b_series = pd.to_numeric(out_df[bcol], errors="coerce")
            valid = yt_series.notna() & b_series.notna()
            if int(valid.sum()) >= 3:
                m = compute_regression_metrics(
                    yt_series[valid].to_numpy(dtype=np.float64),
                    b_series[valid].to_numpy(dtype=np.float64),
                )
                baseline_benchmarks[bcol] = m
                emit_step_result(
                    f"  [Raw Baseline {bcol:<24}] n={m['n_samples']} | "
                    f"R²={m['r2']:.4f} | MAE={m['mae']:.2f} | RMSE={m['rmse']:.2f} | "
                    f"r={m['pearson_r']:.4f}" if m.get("pearson_r") is not None
                    else f"  [Raw Baseline {bcol:<24}] n={m['n_samples']} | R²={m['r2']:.4f} | MAE={m['mae']:.2f}"
                )

    recommended_extra = [c for c in all_new_cols if c != "qc_scf_energy_hartree"]
    summary = {
        "method": method,
        "dataset_path": str(dataset_path),
        "qc_dir": str(qc_root),
        "output_dataset": str(out_csv),
        "work_dir": str(work_root),
        "n_rows": len(out_df),
        "n_unique_ids": len(unique_ids),
        "qc_index_csv": str(qc_index_csv) if qc_index_csv is not None else None,
        "qc_match_methods": qc_match_counts,
        "n_succeeded": len(results_map),
        "n_failures": len(failures),
        "extracted_columns": all_new_cols,
        "recommended_extra_feature_cols": recommended_extra,
        "baseline_benchmarks": baseline_benchmarks,
        "sample_failures": dict(list(failures.items())[:20]),
        "elapsed_seconds": float(time.time() - t0),
    }
    summary_path = out_csv.with_suffix(".qc_summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    emit_step_result(
        f"=== Saved merged dataset -> {out_csv} ({len(all_new_cols)} QC/sTD-DFT columns, "
        f"{time.time() - t0:.1f}s) ==="
    )
    return summary
