"""Join four predictions by candidate ID and rank a generated probe library."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS = ["emission_nm", "response_time_s", "response_mode", "active_site_probability"]


def indexed_csv(path):
    table = pd.read_csv(path, dtype={"candidate_id": str})
    if "candidate_id" not in table:
        raise ValueError(f"{path}: missing candidate_id")
    ids = table["candidate_id"]
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError(f"{path}: missing or duplicate candidate_id")
    return table.set_index("candidate_id")


def aligned_predictions(library, path, columns):
    table = indexed_csv(path)
    missing = library.index.difference(table.index)
    extra = table.index.difference(library.index)
    if len(missing) or len(extra):
        raise ValueError(f"{path}: {len(missing)} missing and {len(extra)} unexpected candidate IDs")
    table = table.reindex(library.index)
    for field in ("smiles", "bridge_atom_a", "bridge_atom_b"):
        if field in table and field in library and not table[field].equals(library[field]):
            raise ValueError(f"{path}: {field} does not match the candidate IDs")
    if not set(columns).issubset(table):
        raise ValueError(f"{path}: missing columns {sorted(set(columns) - set(table))}")
    return table[list(columns)].rename(columns=columns)


def load_predictions(library, args):
    files = [args.emission, args.time, args.mode, args.site]
    if args.predictions and not any(files):
        return aligned_predictions(library, args.predictions, {k: k for k in PREDICTIONS})
    if args.predictions or not all(files):
        raise ValueError("Use one --predictions CSV or all four --emission/--time/--mode/--site files.")
    if not args.site_col or not args.site_col.startswith("prob_class_"):
        raise ValueError("Specify the active class probability with --site-col prob_class_N.")
    sources = ["predicted", "predicted", "predicted_label", args.site_col]
    return pd.concat([
        aligned_predictions(library, path, {source: target})
        for path, source, target in zip(files, sources, PREDICTIONS)
    ], axis=1)


def rank(table, *, threshold_nm=500, mae_nm=40, max_seconds=60, min_site_prob=0.8,
         mode_label="ratiometric"):
    if (not all(map(math.isfinite, (threshold_nm, mae_nm, max_seconds, min_site_prob)))
            or min_site_prob < 0 or min_site_prob > 1 or threshold_nm <= 0
            or mae_nm < 0 or max_seconds <= 0 or not mode_label.strip()):
        raise ValueError("Invalid screening thresholds or empty mode label.")
    df = table.copy()
    for col in ("emission_nm", "response_time_s", "active_site_probability"):
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Non-finite or missing prediction in {col}")
    if (df.emission_nm <= 0).any() or (df.response_time_s < 0).any():
        raise ValueError("Emission must be positive (nm), time must be nonnegative (seconds).")
    if not df.active_site_probability.between(0, 1).all():
        raise ValueError("Active-site probabilities must be in [0, 1].")
    mode = df.response_mode.astype("string").str.strip().str.casefold()
    if mode.isna().any() or mode.eq("").any():
        raise ValueError("Missing response mode.")

    df["fast"] = df.response_time_s < max_seconds
    df["ratiometric"] = mode == mode_label.strip().casefold()
    df["high_site_probability"] = df.active_site_probability >= min_site_prob
    df["emission_margin_nm"] = df.emission_nm - threshold_nm
    df["within_mae_band"] = df.emission_margin_nm.abs() <= mae_nm
    eligible = df.fast & df.ratiometric & df.high_site_probability
    df["tier"] = "failed_other_criteria"
    df.loc[eligible, "tier"] = "below_band"
    df.loc[eligible & df.within_mae_band, "tier"] = "review"
    df.loc[eligible & (df.emission_margin_nm > 0), "tier"] = "priority"

    # Keep wavelength soft. Within each tier prefer site probability, then lower SA.
    levels = ["priority", "review", "below_band", "failed_other_criteria"]
    df["tier"] = pd.Categorical(df.tier, categories=levels, ordered=True)
    order = {"tier": True, "active_site_probability": False}
    if "sa_score" in df:
        order["sa_score"] = True
    order.update(response_time_s=True, emission_nm=False, candidate_id=True)
    return df.sort_values(list(order), ascending=list(order.values())).reset_index()


def screen(args):
    library = indexed_csv(args.library)
    if library.empty or "smiles" not in library:
        raise ValueError("Provide a nonempty candidate library with a smiles column.")
    predictions = load_predictions(library, args)
    ranked = rank(library.join(predictions), threshold_nm=args.threshold_nm,
                  mae_nm=args.mae_nm, max_seconds=args.max_seconds,
                  min_site_prob=args.min_site_prob, mode_label=args.mode_label)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    inputs = {v.resolve() for k, v in vars(args).items() if isinstance(v, Path) and k != "output_dir"}
    if any((output / file).resolve() in inputs for file in
           ["ranked.csv", "priority.csv", "review.csv", "screening.json"]):
        raise ValueError("Choose a different output directory to preserve the input files.")
    ranked.to_csv(output / "ranked.csv", index=False)
    for tier in ("priority", "review"):
        ranked.loc[ranked.tier == tier].to_csv(output / f"{tier}.csv", index=False)
    counts = ranked.tier.value_counts().to_dict()
    (output / "screening.json").write_text(
        json.dumps({"settings": vars(args), "counts": counts}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return counts


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--library", required=True, type=Path, help="Generated candidates.csv")
    p.add_argument("--predictions", type=Path, help="One CSV with candidate_id and " + ", ".join(PREDICTIONS))
    p.add_argument("--emission", type=Path, help="Emission prediction CSV (predicted in nm)")
    p.add_argument("--time", type=Path, help="Time regression CSV (predicted in seconds)")
    p.add_argument("--mode", type=Path, help="Response mode CSV (predicted_label)")
    p.add_argument("--site", type=Path, help="Active-site classifier CSV")
    p.add_argument("--site-col", help="Probability column for the active class, e.g. prob_class_1")
    p.add_argument("--output-dir", type=Path, default=Path("runs/virtual_screen"), help="Results directory")
    p.add_argument("--threshold-nm", type=float, default=500, help="Soft emission cutoff (strictly above)")
    p.add_argument("--mae-nm", type=float, default=40, help="Review band below the cutoff in nm")
    p.add_argument("--max-seconds", type=float, default=60, help="Exclusive response time bound")
    p.add_argument("--min-site-prob", type=float, default=0.8, help="Inclusive active-class probability bound")
    p.add_argument("--mode-label", default="ratiometric", help="Model label for ratiometric response")
    return p


if __name__ == "__main__":
    cli = parser()
    try:
        print(screen(cli.parse_args()))
    except (OSError, ValueError) as error:
        cli.error(str(error))
