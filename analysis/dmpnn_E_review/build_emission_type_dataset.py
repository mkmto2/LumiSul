"""Build the emission labels separately from computed descriptors and joint groups."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from .emission_corrections import PRE, POST, OFF_ROWS, PEAKS, corrected
else:
    from emission_corrections import PRE, POST, OFF_ROWS, PEAKS, corrected

ROOT = Path(__file__).resolve().parents[2]
IN_CSV = ROOT / "molecular_data" / "dataset_multiwfn_E_curated_stddft_post_v2.csv"
OUT_CSV = Path(__file__).resolve().parent / "dataset_emission_type_cls.csv"


def emission_types(frame):
    peaks = frame[[PRE,POST]].apply(pd.to_numeric,errors="raise")
    if (peaks < 0).any().any() or np.isinf(peaks.to_numpy(float)).any():
        raise ValueError("Invalid emission peak")
    a,b = peaks.fillna(0).gt(0).to_numpy().T
    labels = np.full(len(peaks),np.nan,dtype=object)
    labels[a & b], labels[a & ~b], labels[~a & b] = "Ratiometric", "Turn-Off", "Turn-On"
    return labels


def add_reaction_features(frame):
    """Derive reaction shifts from the two quantum calculations, without target fields."""
    out = frame.copy()
    out["delta_stddft_s1_ev"] = out["post_stddft_s1_ev"] - out["stddft_s1_ev"]
    out["delta_stddft_ph74_s1_ev"] = out["post_stddft_ph74_s1_ev"] - out["stddft_ph74_s1_ev"]
    out["delta_stddft_spec_peak_ev"] = out["post_stddft_spec_peak_ev"] - out["stddft_spec_peak_ev"]
    out["delta_stddft_s1_f"] = out["post_stddft_s1_f"] - out["stddft_s1_f"]
    out["log_ratio_stddft_s1_f"] = np.log(
        (np.maximum(out["post_stddft_s1_f"], 0.0) + 1e-3)
        / (np.maximum(out["stddft_s1_f"], 0.0) + 1e-3)
    )
    out["delta_stddft_bright_f"] = out["post_stddft_bright_f"] - out["stddft_bright_f"]
    out["log_ratio_stddft_bright_f"] = np.log(
        (np.maximum(out["post_stddft_bright_f"], 0.0) + 1e-3)
        / (np.maximum(out["stddft_bright_f"], 0.0) + 1e-3)
    )
    out["delta_stddft_s2_s1_gap_ev"] = out["post_stddft_s2_s1_gap_ev"] - out["stddft_s2_s1_gap_ev"]
    out["delta_orca_homo_ev"] = out["post_orca_qc_homo_ev"] - out["orca_qc_homo_ev"]
    out["delta_orca_lumo_ev"] = out["post_orca_qc_lumo_ev"] - out["orca_qc_lumo_ev"]
    out["delta_orca_gap_ev"] = out["post_orca_qc_gap_ev"] - out["orca_qc_gap_ev"]
    out["delta_orca_dipole_debye"] = out["post_orca_qc_dipole_debye"] - out["orca_qc_dipole_debye"]
    out["pre_stddft_s1_f_frac"] = out["stddft_s1_f"] / (out["stddft_bright_f"] + 1e-4)
    out["post_stddft_s1_f_frac"] = out["post_stddft_s1_f"] / (out["post_stddft_bright_f"] + 1e-4)

    new_delta_cols = [
        "delta_stddft_s1_ev", "delta_stddft_ph74_s1_ev", "delta_stddft_spec_peak_ev",
        "delta_stddft_s1_f", "log_ratio_stddft_s1_f",
        "delta_stddft_bright_f", "log_ratio_stddft_bright_f",
        "delta_stddft_s2_s1_gap_ev", "delta_orca_homo_ev", "delta_orca_lumo_ev",
        "delta_orca_gap_ev", "delta_orca_dipole_debye",
        "pre_stddft_s1_f_frac", "post_stddft_s1_f_frac",
    ]
    if not np.isfinite(out[new_delta_cols].to_numpy(float)).all():
        raise ValueError("Non-finite computed reaction features")
    return out


def main() -> None:
    df = pd.read_csv(IN_CSV)
    if len(df) != 134:
        raise ValueError("Expected the curated 134-row release")

    out = corrected(df)
    out.insert(0, "graph_id", np.arange(1, len(out) + 1, dtype=int))
    em_types = emission_types(out)
    out["emission_type"] = em_types
    out["emission_mode_binary"] = [
        "Ratiometric" if t == "Ratiometric" else ("Single-Channel" if isinstance(t, str) else np.nan)
        for t in em_types
    ]
    out = add_reaction_features(out)
    # Provenance and missing-value flags live outside the training matrix.
    audit = out[["graph_id",PRE,POST,"emission_type","emission_mode_binary"]].copy()
    audit["pre_nm_confirmed"] = audit.graph_id.isin(PEAKS)
    audit["post_dark_confirmed"] = audit.graph_id.isin(OFF_ROWS) | df[POST].eq(0)
    audit["assignment"] = np.select(
        [audit.graph_id.eq(34),audit.post_dark_confirmed,audit.pre_nm_confirmed],
        ["researcher_ratiometric","confirmed_zero_no_fluorescence","pre_confirmed_post_blank"],
        default="peak_presence_rule")
    audit.to_csv(OUT_CSV.with_name("emission_label_audit.csv"),index=False,encoding="utf-8-sig")
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig", lineterminator="\r\n")

    labeled = out.dropna(subset=["emission_type"])
    print(f"Saved {OUT_CSV} shape={out.shape}")
    print(f"Labeled samples: {len(labeled)} | unique joint_mol_group: {labeled['joint_mol_group'].nunique()}")
    print("Class distribution (3-class):", labeled["emission_type"].value_counts().to_dict())
    print("Class distribution (binary):", labeled["emission_mode_binary"].value_counts().to_dict())


if __name__ == "__main__":
    main()
