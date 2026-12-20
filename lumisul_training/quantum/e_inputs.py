"""Project wavefunctions named <QC row>E, including the revised <QC row>EE jobs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def discover_e_files(qc_root: Path, work_root: Path) -> dict[str, dict[str, Path]]:
    """Prefer revised EE over E. Keep both for the source-level export.

    A converted checkpoint may live in work_root/formchk. Pair logs by the
    entire stem, even when Gaussian stored the log in the SP_TZVP folder.
    """
    files: dict[str, dict[str, Path]] = {}
    for directory in (qc_root, qc_root / "SP_TZVP", work_root / "formchk"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not re.fullmatch(r"[0-9]+ee?", path.stem, re.I) or not path.is_file():
                continue
            kind = {".fch": "fchk", ".fchk": "fchk", ".log": "log"}.get(path.suffix.lower())
            if kind:
                files.setdefault(path.stem.upper(), {}).setdefault(kind, path)

    result = {}
    for stem, found in files.items():
        if "fchk" not in found:
            continue
        qid = stem.rstrip("E")
        if stem == qid + "E" and "fchk" in files.get(qid + "EE", {}):
            qid += "_alt"
        result[qid] = found
    return result


def source_cache(directory: Path, source: Path) -> tuple[Path, str]:
    """Reuse only tasks from this exact wavefunction. Preserve old logs on change."""
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    for cache in (directory, directory / sha):
        tag = cache / "source.json"
        if tag.is_file():
            if json.loads(tag.read_text(encoding="utf-8")).get("sha256") == sha:
                return cache, sha
        elif not cache.exists() or not any(cache.iterdir()):
            cache.mkdir(parents=True, exist_ok=True)
            tag.write_text(json.dumps({"file": source.as_posix(), "sha256": sha}), encoding="utf-8")
            return cache, sha
    raise ValueError(f"Unverified cache for {source} in {directory}")


def source_info(found: dict[str, Path], meta: dict, sha: str) -> dict:
    normal = None
    if "log" in found:
        with found["log"].open("rb") as fh:
            fh.seek(max(0, found["log"].stat().st_size - 4096))
            normal = b"Normal termination of Gaussian" in fh.read()
    return {
        "source_path": found["fchk"].as_posix(),
        "source_sha256": sha,
        "log_path": found["log"].as_posix() if "log" in found else "",
        "normal_termination": normal,
        "water_wb97xd_tzvp_sp": (
            meta["qc_job_type"] == "SP" and meta["qc_method_norm"] == "wb97xd"
            and meta["qc_basis"].lower() == "tzvp" and meta["qc_solvent"] == "water"
        ),
    }


def annotate_geometry(qc_root: Path, payloads: dict) -> None:
    """Keep the optimization charge when documented in the Gaussian job manifest."""
    queue = qc_root / "SP_TZVP" / "queue.csv"
    if not queue.is_file():
        return
    jobs = pd.read_csv(queue)
    if not {"job", "opt_charge", "sp_charge", "geometry"} <= set(jobs):
        return
    by_name = {r.job.upper(): r for r in jobs.itertuples()}
    for payload in payloads.values():
        row = by_name.get(Path(payload["qc_file"]).stem.upper())
        if row is not None and row.sp_charge == payload["qc_metadata"]["qc_charge"]:
            payload["source"].update({
                "geometry_file": row.geometry,
                "geometry_charge": int(row.opt_charge),
                "cross_charge_geometry": bool(row.opt_charge != row.sp_charge),
            })


def refresh_geometry(nodes: pd.DataFrame, edges: pd.DataFrame, xyz: np.ndarray) -> np.ndarray:
    """Recompute the project's geometric features in graph order from the E coordinates."""
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    nodes[["x", "y", "z"]] = xyz
    if len(nodes) > 1:
        other = distances[~np.eye(len(nodes), dtype=bool)].reshape(len(nodes), -1)
        nodes[["min_dist", "max_dist", "mean_dist", "std_dist"]] = np.column_stack(
            (other.min(1), other.max(1), other.mean(1), other.std(1))
        )
        nodes[["dist_p25", "median_dist", "dist_p75"]] = np.percentile(other, [25, 50, 75], axis=1).T
    u = edges.source_atom_idx.to_numpy(dtype=int)
    v = edges.target_atom_idx.to_numpy(dtype=int)
    lengths = distances[u, v]
    if np.any(lengths <= 0):
        raise ValueError("Coincident atoms on a covalent edge")
    edges["bond_length"] = lengths
    cosines = np.abs((xyz[v] - xyz[u]) / lengths[:, None])
    edges[["angle_x", "angle_y", "angle_z"]] = np.arccos(np.clip(cosines, 0, 1))
    for i in range(len(nodes)):
        nbrs = np.unique(np.r_[v[u == i], u[v == i]])
        if not len(nbrs):
            continue
        r = distances[i, nbrs]
        unit = (xyz[nbrs] - xyz[i]) / r[:, None]
        pairs = np.triu_indices(len(nbrs), k=1)
        angles = np.arccos(np.clip((unit @ unit.T)[pairs], -1, 1))
        for name, values in (("neighbor_dist", r), ("bond_angle", angles)):
            if len(values):
                for stat in ("min", "max", "mean", "std"):
                    nodes.at[i, f"{stat}_{name}"] = getattr(values, stat)()
    return distances


def export_sources(out_csv: Path, sources: dict, payloads: dict, warnings: dict, audit: list[dict]):
    """Export all E files, including alternate calculations and unmatched charge states."""
    rows, atoms, bonds = [], [], []
    links: dict[str, list[dict]] = {}
    for entry in audit:
        links.setdefault(entry["qc_id"], []).append(entry)
    for key in sorted(sources, key=lambda k: (int(k.split("_")[0]), k)):
        qid = key.split("_")[0]
        p = payloads.get(key, {})
        matched = links.get(qid, [])
        reason = "alternate_E" if key != qid else "no_dataset_row" if not matched else ""
        if not reason:
            reason = "|".join(sorted({r["skipped_reason"] for r in matched if r["skipped_reason"]}))
        file = sources[key]["fchk"].name
        rows.append({
            "qc_id": qid, "qc_file": file,
            "dataset_ids": "|".join(r["dataset_id"] for r in matched),
            "used_in_dataset": key == qid and any(r["used_in_dataset"] for r in matched),
            "exclusion_reason": reason, **p.get("qc_metadata", {}), **p.get("source", {}),
            "completed_tasks": "|".join(p.get("completed_tasks", [])),
            "warnings": "|".join(warnings.get(key, [])), **p.get("globals", {}),
        })
        for i, z in enumerate(p.get("atomic_nums", []), 1):
            xyz = p["coords_ang"][i - 1]
            atoms.append({
                "qc_file": file, "atom_1based": i, "atomic_num": z,
                "x_ang": xyz[0], "y_ang": xyz[1], "z_ang": xyz[2],
                "mwfn_charge": p["charges"].get(i), "cm5_charge": p["cm5_charges"].get(i),
                "mwfn_mayer_valency": p["total_valency"].get(i),
                **{f"mwfn_{orb}_contrib": weights.get(i) for orb, weights in p["fmo_compositions"].items()},
                **p["atom_surface"].get(i, {}),
            })
        for (a, b), bo in sorted(p.get("mayer_bonds", {}).items()):
            bonds.append({"qc_file": file, "i_1based": a, "j_1based": b, "mwfn_mayer_bo": bo})

    paths = {}
    for name, records in (("sources", rows), ("atoms", atoms), ("bonds", bonds)):
        path = out_csv.with_suffix(f".{name}.csv")
        pd.DataFrame(records).to_csv(path, index=False, encoding="utf-8-sig")
        paths[name] = str(path)
    return paths
