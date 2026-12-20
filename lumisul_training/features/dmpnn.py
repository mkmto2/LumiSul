"""SMILES-directed heavy-atom graphs with optional, identity-checked electronic inputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lumisul_training.config import GNNConfig
from lumisul_training.features.graphs import RawMolecularGraph

ATOM_TYPES = (6, 7, 8, 9, 15, 16, 17, 35, 53)
ATOM_NAMES = [*(f"Z{z}" for z in ATOM_TYPES), "other", "charge", "degree", "Hs",
              "aromatic", "ring", "ring5", "ring6", "sp", "sp2", "sp3"]
BOND_NAMES = ["single", "aromatic", "double", "triple", "conjugated", "ring", "E", "Z"]
ORBITALS = ["mwfn_homo_contrib", "mwfn_lumo_contrib"]
LOCAL_ATOMS = ["cm5_charge", "mwfn_charge", *ORBITALS, "mwfn_hl_ct_delta", "mwfn_mayer_valency"]
LOCAL_BONDS = ["bond_length", "mwfn_mayer_bo"]


def _align(mol, nodes, edges):
    """Return file rows for RDKit's heavy bonds, or None on any indexed mismatch."""
    from rdkit import Chem

    # Accept explicit-H exports and heavy-only exports. No inferred atom permutation.
    ref = mol if len(nodes) == mol.GetNumAtoms() else Chem.AddHs(mol)
    if [a.GetAtomicNum() for a in ref.GetAtoms()] != nodes["atomic_num"].tolist():
        return None
    if ref.GetNumBonds() != len(edges):
        return None
    mapping = {}
    for i, e in enumerate(edges.itertuples(index=False)):
        pair = tuple(sorted((e.source_atom_idx, e.target_atom_idx)))
        mapping[pair] = (i, e.bond_type)
    indices = []
    for b in ref.GetBonds():
        i, j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        idx, order = mapping.get((i, j), (None, None))
        if order != b.GetBondTypeAsDouble():
            return None
        if j < mol.GetNumAtoms():
            indices.append(idx)
    return indices


def _read_local(mol, root, gid):
    n, m = mol.GetNumAtoms(), mol.GetNumBonds()
    atoms = np.full((n, len(LOCAL_ATOMS)), np.nan, dtype=np.float32)
    bonds = np.full((m, len(LOCAL_BONDS)), np.nan, dtype=np.float32)
    if not gid or "/" in gid or "\\" in gid or ":" in gid:
        raise ValueError(f"Invalid graph ID {gid!r}")
    node_path, edge_path = root / f"{gid}_nodes.csv", root / f"{gid}_edges.csv"
    if not node_path.is_file() or not edge_path.is_file():
        return atoms, bonds, "missing_graph"
    nodes, edges = pd.read_csv(node_path), pd.read_csv(edge_path)
    indices = _align(mol, nodes, edges)
    if indices is None:
        return atoms, bonds, "identity_mismatch"
    atoms[:] = nodes.iloc[:n].reindex(columns=LOCAL_ATOMS).to_numpy(dtype=np.float32)
    bonds[:] = edges.iloc[indices].reindex(columns=LOCAL_BONDS).to_numpy(dtype=np.float32)
    atoms[~np.isfinite(atoms)] = np.nan
    bonds[~np.isfinite(bonds)] = np.nan
    # Zero-filled legacy FMO exports and incomplete channels are missing measurements.
    for col in ORBITALS:
        x = atoms[:, LOCAL_ATOMS.index(col)]
        if not np.isfinite(x).all() or (x < 0).any() or x.sum() <= 0:
            x[:] = np.nan
    atoms[:, LOCAL_ATOMS.index("mwfn_hl_ct_delta")] = (
        atoms[:, LOCAL_ATOMS.index(ORBITALS[1])] - atoms[:, LOCAL_ATOMS.index(ORBITALS[0])]
    )
    return atoms, bonds, "matched"


def _with_local(values, names, extra, extra_names):
    # GraphScaler fits missing-value medians and continuous scales on training graphs only.
    matrix = np.hstack([values, extra, np.isfinite(extra)]).astype(np.float32)
    return matrix, names + extra_names + [f"has_{k}" for k in extra_names]


def directed_graph(smiles: str, graph_id: str, graph_dir: str | Path | None,
                   cfg: GNNConfig) -> RawMolecularGraph:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumHeavyAtoms() or mol.GetNumHeavyAtoms() != mol.GetNumAtoms():
        raise ValueError(f"Invalid heavy-atom SMILES for graph {graph_id!r}: {smiles!r}")
    hybrid = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3)
    atoms = [
        [*(a.GetAtomicNum() == z for z in ATOM_TYPES), a.GetAtomicNum() not in ATOM_TYPES,
         a.GetFormalCharge(), a.GetDegree(), a.GetTotalNumHs(), a.GetIsAromatic(), a.IsInRing(),
         a.IsInRingSize(5), a.IsInRingSize(6), *(a.GetHybridization() == h for h in hybrid)]
        for a in mol.GetAtoms()
    ]
    pairs, bonds = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        pairs.extend([(i, j), (j, i)])
        bonds.append([*(b.GetBondTypeAsDouble() == t for t in (1, 1.5, 2, 3)),
                      b.GetIsConjugated(), b.IsInRing(), b.GetStereo() == Chem.BondStereo.STEREOE,
                      b.GetStereo() == Chem.BondStereo.STEREOZ])
    x = np.array(atoms, dtype=np.float32)
    e = np.array(bonds, dtype=np.float32).reshape(-1, len(BOND_NAMES))
    node_names, edge_names = ATOM_NAMES.copy(), BOND_NAMES.copy()
    weights, status = None, "disabled"
    if cfg.needs_graph_files:
        if graph_dir is None:
            raise ValueError("Electronic D-MPNN requires a graph directory.")
        local_x, local_e, status = _read_local(mol, Path(graph_dir), str(graph_id))
        if cfg.use_orbital_pooling:
            raw = local_x[:, [LOCAL_ATOMS.index(c) for c in ORBITALS]]
            weights = np.nan_to_num(raw, nan=0.0)
        if cfg.use_local_electronic_features:
            x, node_names = _with_local(x, node_names, local_x, LOCAL_ATOMS)
            e, edge_names = _with_local(e, edge_names, local_e, LOCAL_BONDS)
    return RawMolecularGraph(
        graph_id=str(graph_id), node_features=x, coords=None,
        edge_index=np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T,
        edge_features=np.repeat(e, 2, axis=0), edge_distances=np.empty(0, dtype=np.float32),
        node_feature_names=node_names, edge_feature_names=edge_names,
        orbital_weights=weights, local_status=status,
    )


def input_status(graphs: list[RawMolecularGraph]) -> dict[str, list]:
    """Shared diagnostics for OOF and deployment prediction tables."""
    result = {"local_status": [g.local_status for g in graphs]}
    if graphs[0].orbital_weights is not None:
        for j, name in enumerate(("homo", "lumo")):
            result[f"{name}_available"] = [bool(g.orbital_weights[:, j].sum() > 0) for g in graphs]
    return result
