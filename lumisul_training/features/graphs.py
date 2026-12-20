"""3D molecular graph loader with SE(3)-invariant geometry and strictly fold-local GraphScaler."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

from lumisul_training.config import GNNConfig
from lumisul_training.metrics import forward_target_transform, inverse_target_transform

COORD_COLUMNS = ("x", "y", "z")
FRAME_DEPENDENT_EDGE_COLUMNS = ("angle_x", "angle_y", "angle_z")
EDGE_INDEX_COLUMNS = ("source_atom_idx", "target_atom_idx")

GEOM_3D_NODE_NAMES = [
    "geom3d_dist_to_centroid",
    "geom3d_local_planarity_dev",
    "geom3d_mean_bond_angle_cos",
    "geom3d_min_bond_angle_cos",
    "geom3d_steric_crowding",
]

GEOM_3D_EDGE_NAMES = [
    "geom3d_mean_abs_cos_dihedral",
    "geom3d_mean_abs_sin_dihedral",
    "geom3d_mean_edge_angle_cos",
]

GRAPH_GLOBAL_BASE_NAMES = [
    "graph_log1p_num_nodes",
    "graph_log1p_num_edges",
    "graph_edge_node_ratio",
    "graph_bond_len_mean",
    "graph_bond_len_std",
    "graph_bond_len_min",
    "graph_bond_len_max",
    "geom3d_radius_of_gyration",
    "geom3d_asphericity",
    "geom3d_acylindricity",
    "geom3d_planarity_mpp",
    "geom3d_planarity_sdp",
    "geom3d_max_span",
]


@dataclass
class RawMolecularGraph:
    """Unscaled molecular graph parsed directly from ``*_nodes.csv`` / ``*_edges.csv``."""

    graph_id: str
    node_features: np.ndarray  # (N, D_node) float32
    coords: np.ndarray | None  # (N, 3) float32 or None (for centered/raw node coords)
    edge_index: np.ndarray  # (2, E) int64
    edge_features: np.ndarray  # (E, D_edge) float32
    edge_distances: np.ndarray  # (E,) float32 (physical Angstroms for RBF)
    node_feature_names: list[str]
    edge_feature_names: list[str]
    pos: np.ndarray | None = None  # (N, 3) centered coords used ONLY for SE(3)-invariant cdist bias
    global_features: np.ndarray | None = None  # (D_global,) float32 graph + 3D + optional 2D/quantum
    global_feature_names: list[str] = field(default_factory=list)
    # Raw heavy-atom weights never pass through feature scaling or imputation.
    orbital_weights: np.ndarray | None = None
    local_status: str | None = None

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _make_scaler(scaler_type: str):
    if scaler_type == "robust":
        return RobustScaler()
    if scaler_type == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=42)
    if scaler_type == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler_type '{scaler_type}'.")


def _compute_distance_matrix(
    coords: np.ndarray | None,
    dist_path: Path,
    num_nodes: int,
) -> np.ndarray | None:
    if dist_path.is_file():
        mat = pd.read_csv(dist_path).to_numpy(dtype=np.float32)
        if mat.shape == (num_nodes, num_nodes):
            return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    if coords is not None and len(coords) == num_nodes:
        diff = coords[:, None, :] - coords[None, :, :]
        return np.linalg.norm(diff, axis=-1).astype(np.float32)
    return None


def _compute_3d_shape_features(
    raw_coords: np.ndarray | None,
    dist_mat: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Compute 6 SE(3)-invariant 3D shape & planarity descriptors (Rg, asphericity, acylindricity, MPP, SDP, max_span)."""
    if raw_coords is None or len(raw_coords) == 0:
        max_span = float(dist_mat.max()) if (dist_mat is not None and dist_mat.size > 0) else 0.0
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, max_span], dtype=np.float32), 1.0

    centered = np.asarray(raw_coords, dtype=np.float64) - np.mean(raw_coords, axis=0, keepdims=True)
    gyr = (centered.T @ centered) / float(max(1, len(centered)))
    evals, evecs = np.linalg.eigh(gyr)
    evals = np.maximum(evals, 0.0)
    # eigh returns ascending: evals[0] <= evals[1] <= evals[2]
    lam3, lam2, lam1 = float(evals[0]), float(evals[1]), float(evals[2])
    rg = float(np.sqrt(lam1 + lam2 + lam3))
    asphericity = float(lam1 - 0.5 * (lam2 + lam3))
    acylindricity = float(lam2 - lam3)
    mpp = float(np.sqrt(lam3))  # Molecular Planarity Parameter (RMS dev from best-fit plane)
    proj = centered @ evecs[:, 0]
    sdp = float(proj.max() - proj.min()) if len(proj) > 0 else 0.0  # Span of Deviation from Plane

    if dist_mat is not None and dist_mat.size > 0:
        max_span = float(dist_mat.max())
    else:
        diff = centered[:, None, :] - centered[None, :, :]
        max_span = float(np.linalg.norm(diff, axis=-1).max()) if len(centered) > 1 else 0.0

    feats = np.array([rg, asphericity, acylindricity, mpp, sdp, max_span], dtype=np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), max(rg, 1.0)


def _compute_3d_node_features(
    raw_coords: np.ndarray | None,
    cov_adj: list[list[int]],
    dist_mat: np.ndarray | None,
    rg_norm: float,
) -> np.ndarray:
    """Compute 5 SE(3)-invariant per-node 3D geometry features (centroid dist, planarity, angles, sterics)."""
    n = len(cov_adj)
    out = np.zeros((n, len(GEOM_3D_NODE_NAMES)), dtype=np.float32)
    if raw_coords is None or len(raw_coords) != n:
        return out

    coords = np.asarray(raw_coords, dtype=np.float64)
    centroid = coords.mean(axis=0, keepdims=True)
    dists_c = np.linalg.norm(coords - centroid, axis=-1) / max(1.0, float(rg_norm))
    out[:, 0] = dists_c.astype(np.float32)

    if dist_mat is None:
        diff = coords[:, None, :] - coords[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
    else:
        dmat = np.asarray(dist_mat, dtype=np.float64)

    for i in range(n):
        nbrs = cov_adj[i]
        deg = len(nbrs)
        # 1. Local out-of-plane pyramidalization (sp2 planar ~ 0.0, sp3 tetrahedral ~ 0.45-0.55 A)
        if deg >= 3:
            nbr_pts = coords[nbrs]
            nbr_mean = nbr_pts.mean(axis=0)
            rel = nbr_pts - nbr_mean
            try:
                _, _, vh = np.linalg.svd(rel, full_matrices=False)
                normal = vh[-1]
                out[i, 1] = float(abs(np.dot(coords[i] - nbr_mean, normal)))
            except np.linalg.LinAlgError:
                out[i, 1] = 0.0

        # 2. Mean & min bond-angle cosine around atom i
        if deg >= 2:
            vecs = coords[nbrs] - coords[i]
            norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
            valid = norms.reshape(-1) > 1e-6
            if int(valid.sum()) >= 2:
                unit = vecs[valid] / norms[valid]
                cos_mat = np.clip(unit @ unit.T, -1.0, 1.0)
                iu = np.triu_indices(len(unit), k=1)
                pair_cos = cos_mat[iu]
                if len(pair_cos) > 0:
                    out[i, 2] = float(pair_cos.mean())
                    out[i, 3] = float(pair_cos.min())

        # 3. Non-bonded 3D steric crowding within 4.5 A
        excluded = set(nbrs)
        excluded.add(i)
        row_d = dmat[i]
        crowding = 0.0
        for k in np.where((row_d > 1e-6) & (row_d <= 4.5))[0].tolist():
            if k not in excluded:
                crowding += float(np.exp(-((row_d[k] / 3.0) ** 2)))
        out[i, 4] = float(crowding)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_3d_edge_features(
    raw_coords: np.ndarray | None,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    cov_adj: list[list[int]],
    n_covalent_edges: int,
) -> np.ndarray:
    """Compute 3 SE(3)-invariant per-edge 3D torsion & incident-angle features for covalent edges."""
    num_e = len(edge_src)
    out = np.zeros((num_e, len(GEOM_3D_EDGE_NAMES)), dtype=np.float32)
    if raw_coords is None or num_e == 0 or n_covalent_edges == 0:
        return out

    coords = np.asarray(raw_coords, dtype=np.float64)
    cache: dict[tuple[int, int], tuple[float, float, float]] = {}

    for e_idx in range(min(num_e, n_covalent_edges)):
        u = int(edge_src[e_idx])
        v = int(edge_dst[e_idx])
        key = (u, v) if u <= v else (v, u)
        if key in cache:
            out[e_idx] = cache[key]
            continue

        b2 = coords[v] - coords[u]
        b2_norm = float(np.linalg.norm(b2))
        if b2_norm <= 1e-6:
            cache[key] = (0.0, 0.0, 0.0)
            continue
        b2_unit = b2 / b2_norm

        u_nbrs = [a for a in cov_adj[u] if a != v]
        v_nbrs = [b for b in cov_adj[v] if b != u]

        # Incident bond angle cosines along (a-u-v) and (u-v-b)
        angle_cos_vals: list[float] = []
        for a in u_nbrs:
            va = coords[a] - coords[u]
            na = float(np.linalg.norm(va))
            if na > 1e-6:
                angle_cos_vals.append(float(np.clip(np.dot(va / na, b2_unit), -1.0, 1.0)))
        for b in v_nbrs:
            vb = coords[b] - coords[v]
            nb = float(np.linalg.norm(vb))
            if nb > 1e-6:
                angle_cos_vals.append(float(np.clip(np.dot(vb / nb, -b2_unit), -1.0, 1.0)))

        # Proper dihedral angles (a-u-v-b): |cos(phi)| ~ 1 for planar conjugation, ~ 0 for 90 deg twist
        abs_cos_vals: list[float] = []
        abs_sin_vals: list[float] = []
        for a in u_nbrs:
            b1 = coords[u] - coords[a]
            n1 = np.cross(b1, b2)
            nn1 = float(np.linalg.norm(n1))
            if nn1 <= 1e-6:
                continue
            n1_u = n1 / nn1
            for b in v_nbrs:
                b3 = coords[b] - coords[v]
                n2 = np.cross(b2, b3)
                nn2 = float(np.linalg.norm(n2))
                if nn2 <= 1e-6:
                    continue
                n2_u = n2 / nn2
                abs_cos_vals.append(float(min(1.0, abs(np.dot(n1_u, n2_u)))))
                abs_sin_vals.append(float(min(1.0, np.linalg.norm(np.cross(n1_u, n2_u)))))

        res = (
            float(np.mean(abs_cos_vals)) if abs_cos_vals else 0.0,
            float(np.mean(abs_sin_vals)) if abs_sin_vals else 0.0,
            float(np.mean(angle_cos_vals)) if angle_cos_vals else 0.0,
        )
        cache[key] = res
        out[e_idx] = res

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def load_raw_molecular_graph(
    graph_dir: str | Path,
    graph_id: str,
    gnn_cfg: GNNConfig,
) -> RawMolecularGraph:
    """Parse one molecule's node/edge/distance CSV files without fitting any scalers."""
    root = Path(graph_dir)
    nodes_path = root / f"{graph_id}_nodes.csv"
    edges_path = root / f"{graph_id}_edges.csv"
    dist_path = root / f"{graph_id}_distances.csv"

    if not nodes_path.is_file() or not edges_path.is_file():
        raise FileNotFoundError(
            f"Missing graph files for id '{graph_id}' in {root}"
        )

    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)
    num_nodes = len(nodes_df)
    if num_nodes == 0:
        raise ValueError(f"Molecule '{graph_id}' has 0 nodes in {nodes_path}")

    avail_coords = [c for c in COORD_COLUMNS if c in nodes_df.columns]
    raw_coords: np.ndarray | None = None
    if len(avail_coords) == 3:
        raw_coords = np.nan_to_num(
            # Preserve precision through centering, angle and plane computations.
            nodes_df[avail_coords].to_numpy(dtype=np.float64 if gnn_cfg.geometry_float64 else np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    # Node feature selection based on geometry_mode (preserve NaN for fold-local median imputation in GraphScaler)
    node_cols = [c for c in nodes_df.columns if c not in COORD_COLUMNS]
    if node_cols:
        raw_nf = nodes_df[node_cols].to_numpy(dtype=np.float32)
        node_features = np.where(np.isfinite(raw_nf), raw_nf, np.nan).astype(np.float32)
    else:
        node_features = np.zeros((num_nodes, 0), dtype=np.float32)

    kept_coords: np.ndarray | None = None
    centered_pos: np.ndarray | None = None
    if raw_coords is not None:
        centered_pos = (raw_coords - raw_coords.mean(axis=0, keepdims=True)).astype(
            np.float32
        )
        if gnn_cfg.geometry_mode == "centered":
            kept_coords = centered_pos
        elif gnn_cfg.geometry_mode == "raw":
            kept_coords = raw_coords.astype(np.float32)

    # Edge parsing
    drop_edge_cols = set(EDGE_INDEX_COLUMNS)
    if gnn_cfg.geometry_mode != "raw":
        drop_edge_cols.update(FRAME_DEPENDENT_EDGE_COLUMNS)

    edge_feat_cols = [c for c in edges_df.columns if c not in drop_edge_cols]
    has_bond_length = "bond_length" in edges_df.columns

    covalent_pairs: set[tuple[int, int]] = set()
    cov_adj: list[list[int]] = [[] for _ in range(num_nodes)]
    cov_dist_raw = np.zeros(0, dtype=np.float32)
    if len(edges_df) > 0:
        src = edges_df["source_atom_idx"].to_numpy(dtype=np.int64)
        dst = edges_df["target_atom_idx"].to_numpy(dtype=np.int64)
        valid_mask = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
        src = src[valid_mask]
        dst = dst[valid_mask]
        edges_valid = edges_df.loc[valid_mask]

        if edge_feat_cols:
            raw_ea = edges_valid[edge_feat_cols].to_numpy(dtype=np.float32)
            cov_attr = np.where(np.isfinite(raw_ea), raw_ea, np.nan).astype(np.float32)
        else:
            cov_attr = np.zeros((len(src), 0), dtype=np.float32)

        if has_bond_length:
            cov_dist = np.nan_to_num(
                edges_valid["bond_length"].to_numpy(dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        elif raw_coords is not None:
            cov_dist = np.linalg.norm(raw_coords[src] - raw_coords[dst], axis=-1).astype(
                np.float32
            )
        else:
            cov_dist = np.ones(len(src), dtype=np.float32)

        cov_dist_raw = cov_dist
        # Make undirected (bidirectional)
        edge_src = np.concatenate([src, dst], axis=0)
        edge_dst = np.concatenate([dst, src], axis=0)
        edge_attr = np.concatenate([cov_attr, cov_attr], axis=0)
        edge_dist = np.concatenate([cov_dist, cov_dist], axis=0)
        for u, v in zip(edge_src.tolist(), edge_dst.tolist()):
            if (u, v) not in covalent_pairs:
                covalent_pairs.add((u, v))
                if u != v:
                    cov_adj[u].append(v)
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_attr = np.zeros((0, len(edge_feat_cols)), dtype=np.float32)
        edge_dist = np.zeros(0, dtype=np.float32)

    n_covalent_edges = len(edge_src)
    final_edge_names = list(edge_feat_cols)
    dist_mat: np.ndarray | None = None
    if gnn_cfg.use_radius_edges or gnn_cfg.use_3d_geometry_features:
        dist_mat = _compute_distance_matrix(raw_coords, dist_path, num_nodes)

    # Optional SE(3)-invariant 3D radius graph augmentation (non-bonded spatial edges)
    if gnn_cfg.use_radius_edges:
        cov_indicator = np.ones((len(edge_src), 1), dtype=np.float32)
        edge_attr = np.hstack([edge_attr, cov_indicator])
        final_edge_names.append("is_covalent_edge")

        if dist_mat is not None:
            extra_src: list[int] = []
            extra_dst: list[int] = []
            extra_dist: list[float] = []
            cutoff = float(gnn_cfg.radius_cutoff)
            max_k = int(gnn_cfg.max_radius_neighbors)

            seen_extra: set[tuple[int, int]] = set()
            for i in range(num_nodes):
                row_d = dist_mat[i]
                cand = np.where((row_d > 1e-6) & (row_d <= cutoff))[0]
                if len(cand) > max_k:
                    order = np.argsort(row_d[cand])[:max_k]
                    cand = cand[order]
                for j in cand.tolist():
                    if (i, j) in covalent_pairs or (i, j) in seen_extra:
                        continue
                    d_sym = float(0.5 * (dist_mat[i, j] + dist_mat[j, i]))
                    extra_src.append(i)
                    extra_dst.append(j)
                    extra_dist.append(d_sym)
                    seen_extra.add((i, j))
                    if (j, i) not in covalent_pairs and (j, i) not in seen_extra:
                        extra_src.append(j)
                        extra_dst.append(i)
                        extra_dist.append(d_sym)
                        seen_extra.add((j, i))

            if extra_src:
                n_extra = len(extra_src)
                extra_attr = np.zeros((n_extra, edge_attr.shape[1]), dtype=np.float32)
                if "bond_length" in final_edge_names:
                    bl_idx = final_edge_names.index("bond_length")
                    extra_attr[:, bl_idx] = np.asarray(extra_dist, dtype=np.float32)
                # is_covalent_edge stays 0.0 for spatial edges
                edge_src = np.concatenate(
                    [edge_src, np.asarray(extra_src, dtype=np.int64)], axis=0
                )
                edge_dst = np.concatenate(
                    [edge_dst, np.asarray(extra_dst, dtype=np.int64)], axis=0
                )
                edge_attr = np.concatenate([edge_attr, extra_attr], axis=0)
                edge_dist = np.concatenate(
                    [edge_dist, np.asarray(extra_dist, dtype=np.float32)], axis=0
                )

    # SE(3)-invariant 3D geometry enrichment (bond angles, dihedral conjugation twist, planarity, sterics)
    final_node_names = list(node_cols)
    shape_feats, rg_norm = _compute_3d_shape_features(raw_coords, dist_mat)
    if gnn_cfg.use_3d_geometry_features:
        geom_node = _compute_3d_node_features(raw_coords, cov_adj, dist_mat, rg_norm)
        node_features = (
            np.hstack([node_features, geom_node]).astype(np.float32)
            if node_features.shape[1] > 0
            else geom_node
        )
        final_node_names.extend(GEOM_3D_NODE_NAMES)

        geom_edge = _compute_3d_edge_features(
            raw_coords, edge_src, edge_dst, cov_adj, n_covalent_edges
        )
        edge_attr = (
            np.hstack([edge_attr, geom_edge]).astype(np.float32)
            if edge_attr.shape[1] > 0
            else geom_edge
        )
        final_edge_names.extend(GEOM_3D_EDGE_NAMES)

    # Graph-level structural + 3D shape global vector (always SE(3)-invariant)
    n_undir_cov = max(0, n_covalent_edges // 2)
    bl_mean = float(np.mean(cov_dist_raw)) if len(cov_dist_raw) > 0 else 0.0
    bl_std = float(np.std(cov_dist_raw)) if len(cov_dist_raw) > 0 else 0.0
    bl_min = float(np.min(cov_dist_raw)) if len(cov_dist_raw) > 0 else 0.0
    bl_max = float(np.max(cov_dist_raw)) if len(cov_dist_raw) > 0 else 0.0
    graph_stats = np.array(
        [
            float(np.log1p(num_nodes)),
            float(np.log1p(n_undir_cov)),
            float(n_undir_cov) / float(max(1, num_nodes)),
            bl_mean,
            bl_std,
            bl_min,
            bl_max,
        ],
        dtype=np.float32,
    )
    global_features = np.concatenate([graph_stats, shape_feats], axis=0).astype(np.float32)
    global_features = np.nan_to_num(global_features, nan=0.0, posinf=0.0, neginf=0.0)

    edge_index = np.stack([edge_src, edge_dst], axis=0).astype(np.int64)

    return RawMolecularGraph(
        graph_id=str(graph_id),
        node_features=node_features,
        coords=kept_coords,
        edge_index=edge_index,
        edge_features=edge_attr.astype(np.float32),
        edge_distances=edge_dist.astype(np.float32),
        node_feature_names=final_node_names,
        edge_feature_names=final_edge_names,
        pos=centered_pos,
        global_features=global_features,
        global_feature_names=list(GRAPH_GLOBAL_BASE_NAMES),
    )


def attach_global_features(
    graphs: list[RawMolecularGraph],
    feature_matrix: np.ndarray,
    feature_names: list[str],
) -> list[RawMolecularGraph]:
    """Return copies of ``graphs`` with an aligned 2D/quantum global feature block appended."""
    mat = np.asarray(feature_matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != len(graphs):
        raise ValueError(
            f"Global feature matrix shape {mat.shape} does not match {len(graphs)} graphs."
        )
    # Preserve NaN for strictly fold-local median imputation inside GraphScaler; convert only +/-inf -> NaN
    mat = np.where(np.isfinite(mat), mat, np.nan).astype(np.float32)
    enriched: list[RawMolecularGraph] = []
    for idx, g in enumerate(graphs):
        row = mat[idx]
        if g.global_features is not None and g.global_features.size > 0:
            new_gf = np.concatenate([g.global_features, row], axis=0).astype(np.float32)
            new_names = list(g.global_feature_names) + list(feature_names)
        else:
            new_gf = row.copy()
            new_names = list(feature_names)
        enriched.append(
            replace(g, global_features=new_gf, global_feature_names=new_names)
        )
    return enriched


def load_molecular_graphs(
    graph_dir: str | Path | None,
    graph_ids: list[str],
    gnn_cfg: GNNConfig,
    smiles: list[str] | None = None,
) -> list[RawMolecularGraph]:
    """Load and schema-validate a sequence of raw molecular graphs."""
    if gnn_cfg.is_dmpnn:
        from lumisul_training.features.dmpnn import directed_graph

        if smiles is None or len(smiles) != len(graph_ids):
            raise ValueError("D-MPNN requires one SMILES per graph ID.")
        return [directed_graph(s, gid, graph_dir, gnn_cfg) for s, gid in zip(smiles, graph_ids)]
    if graph_dir is None:
        raise ValueError("3D GNN requires a graph directory.")
    graphs: list[RawMolecularGraph] = []
    expected_node_dim: int | None = None
    expected_edge_dim: int | None = None

    for gid in graph_ids:
        g = load_raw_molecular_graph(graph_dir, gid, gnn_cfg)
        if expected_node_dim is None:
            expected_node_dim = g.node_features.shape[1]
            expected_edge_dim = g.edge_features.shape[1]
        else:
            if g.node_features.shape[1] != expected_node_dim:
                raise ValueError(
                    f"Graph '{gid}' has node dim {g.node_features.shape[1]}, "
                    f"expected {expected_node_dim}."
                )
            if g.edge_features.shape[1] != expected_edge_dim:
                raise ValueError(
                    f"Graph '{gid}' has edge dim {g.edge_features.shape[1]}, "
                    f"expected {expected_edge_dim}."
                )
        graphs.append(g)

    return graphs


def _fit_column_medians(arr: np.ndarray) -> np.ndarray:
    """Compute per-column medians over finite training entries (fallback 0.0 if all-NaN)."""
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros(0, dtype=np.float32)
    a = np.asarray(arr, dtype=np.float64)
    finite_mask = np.isfinite(a)
    medians = np.zeros(a.shape[1], dtype=np.float32)
    for j in range(a.shape[1]):
        col_finite = a[finite_mask[:, j], j]
        if col_finite.size > 0:
            medians[j] = float(np.median(col_finite))
    return medians


def _impute_with_medians(arr: np.ndarray, medians: np.ndarray | None) -> np.ndarray:
    """Replace non-finite entries column-wise using training-fold medians (or 0.0 fallback)."""
    out = np.asarray(arr, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        return out
    bad = ~np.isfinite(out)
    if not bool(np.any(bad)):
        return out
    if medians is not None and len(medians) == out.shape[1]:
        row_idx, col_idx = np.where(bad)
        out[row_idx, col_idx] = np.asarray(medians, dtype=np.float32)[col_idx]
    else:
        out[bad] = 0.0
    return out


def _identify_scalable_columns(arr: np.ndarray) -> np.ndarray:
    """Return boolean mask of columns that should be scaled (exclude constant & binary 0/1 flags)."""
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros(0, dtype=bool)
    mask = np.zeros(arr.shape[1], dtype=bool)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        if float(np.ptp(col)) <= 1e-12:
            continue
        # Keep pure 0/1 binary indicator features untouched (e.g. is_aromatic, is_in_ring, is_covalent_edge)
        is_binary = bool(np.all((np.abs(col) <= 1e-6) | (np.abs(col - 1.0) <= 1e-6)))
        if not is_binary:
            mask[j] = True
    return mask


def _fit_safe_scaler(arr: np.ndarray, scaler_type: str):
    """Fit a feature scaler while preventing zero-IQR degeneracy under RobustScaler."""
    scaler = _make_scaler(scaler_type)
    scaler.fit(arr)
    if scaler_type == "robust" and hasattr(scaler, "scale_"):
        q25, q75 = np.percentile(arr, [25.0, 75.0], axis=0)
        zero_iqr = (q75 - q25) <= 1e-6
        if np.any(zero_iqr):
            stds = np.std(arr, axis=0)
            new_scale = np.asarray(scaler.scale_, dtype=np.float64).copy()
            for j in np.where(zero_iqr)[0]:
                if stds[j] > 1e-6:
                    new_scale[j] = float(stds[j])
            scaler.scale_ = new_scale
    return scaler


class GraphScaler:
    """Strictly fold-local scaler for node, edge, global (2D/3D/quantum), optional coords, and targets."""

    def __init__(
        self,
        scaler_type: str = "robust",
        target_scaler_type: str = "standard",
        task: str = "regression",
        geometry_mode: str = "invariant",
        target_transform: str = "none",
        clip_value: float = 15.0,
    ):
        self.scaler_type = scaler_type
        self.target_scaler_type = target_scaler_type
        self.task = task
        self.geometry_mode = geometry_mode
        self.target_transform = (target_transform or "none").lower()
        self.clip_value = float(clip_value)

        self.node_scaler: Any = None
        self.node_scale_mask: np.ndarray | None = None
        self.node_medians: np.ndarray | None = None
        self.coord_scaler: Any = None
        self.edge_scaler: Any = None
        self.edge_scale_mask: np.ndarray | None = None
        self.edge_medians: np.ndarray | None = None
        self.global_scaler: Any = None
        self.global_scale_mask: np.ndarray | None = None
        self.global_medians: np.ndarray | None = None
        self.target_scaler: Any = None
        self.node_dim: int = 0
        self.edge_dim: int = 0
        self.global_dim: int = 0
        self.is_fitted: bool = False

    def fit(
        self,
        train_graphs: list[RawMolecularGraph],
        train_y: np.ndarray | None = None,
    ) -> GraphScaler:
        if not train_graphs:
            raise ValueError("Cannot fit GraphScaler on an empty graph list.")

        node_blocks = [g.node_features for g in train_graphs if g.node_features.shape[1] > 0]
        if node_blocks:
            stacked_nodes = np.vstack(node_blocks)
            self.node_medians = _fit_column_medians(stacked_nodes)
            stacked_nodes_imp = _impute_with_medians(stacked_nodes, self.node_medians)
            mask = _identify_scalable_columns(stacked_nodes_imp)
            self.node_scale_mask = mask
            if bool(np.any(mask)):
                self.node_scaler = _fit_safe_scaler(stacked_nodes_imp[:, mask], self.scaler_type)

        coord_blocks = [
            g.coords
            for g in train_graphs
            if self.geometry_mode in ("centered", "raw") and g.coords is not None
        ]
        if coord_blocks:
            self.coord_scaler = _fit_safe_scaler(np.vstack(coord_blocks), self.scaler_type)

        edge_blocks = [
            g.edge_features
            for g in train_graphs
            if g.edge_features.shape[0] > 0 and g.edge_features.shape[1] > 0
        ]
        if edge_blocks:
            stacked_edges = np.vstack(edge_blocks)
            self.edge_medians = _fit_column_medians(stacked_edges)
            stacked_edges_imp = _impute_with_medians(stacked_edges, self.edge_medians)
            e_mask = _identify_scalable_columns(stacked_edges_imp)
            self.edge_scale_mask = e_mask
            if bool(np.any(e_mask)):
                self.edge_scaler = _fit_safe_scaler(stacked_edges_imp[:, e_mask], self.scaler_type)

        global_blocks = [
            g.global_features.reshape(1, -1)
            for g in train_graphs
            if g.global_features is not None and g.global_features.size > 0
        ]
        if global_blocks:
            stacked_global = np.vstack(global_blocks)
            self.global_medians = _fit_column_medians(stacked_global)
            stacked_global_imp = _impute_with_medians(stacked_global, self.global_medians)
            g_mask = _identify_scalable_columns(stacked_global_imp)
            self.global_scale_mask = g_mask
            if bool(np.any(g_mask)):
                self.global_scaler = _fit_safe_scaler(
                    stacked_global_imp[:, g_mask], self.scaler_type
                )
            self.global_dim = int(stacked_global.shape[1])
        else:
            self.global_dim = 0

        if self.task == "regression" and train_y is not None:
            y_trans = forward_target_transform(
                np.asarray(train_y, dtype=np.float64), self.target_transform
            )
            self.target_scaler = _fit_safe_scaler(
                y_trans.reshape(-1, 1),
                self.target_scaler_type,
            )

        sample = train_graphs[0]
        self.node_dim = int(sample.node_features.shape[1]) + (
            3 if self.coord_scaler is not None else 0
        )
        self.edge_dim = int(sample.edge_features.shape[1])
        self.is_fitted = True
        return self

    def _transform_block(
        self,
        raw: np.ndarray,
        scaler: Any,
        mask: np.ndarray | None,
        medians: np.ndarray | None = None,
    ) -> np.ndarray:
        out = _impute_with_medians(raw, medians)
        clip_v = float(getattr(self, "clip_value", 15.0))
        if scaler is not None and out.shape[0] > 0 and out.shape[1] > 0:
            if mask is None:
                # Backward compatibility with legacy checkpoints lacking column masks
                out = scaler.transform(out).astype(np.float32)
                out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
                if clip_v > 0:
                    out = np.clip(out, -clip_v, clip_v)
            elif bool(np.any(mask)):
                scaled = scaler.transform(out[:, mask]).astype(np.float32)
                scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
                if clip_v > 0:
                    scaled = np.clip(scaled, -clip_v, clip_v)
                out[:, mask] = scaled
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_graph(
        self,
        graph: RawMolecularGraph,
        target: float | int | None = None,
    ):
        """Convert one RawMolecularGraph into a PyTorch Geometric ``Data`` object."""
        import torch
        from torch_geometric.data import Data

        if not self.is_fitted:
            raise RuntimeError("GraphScaler must be fitted on training data before transform.")

        parts: list[np.ndarray] = []
        if graph.node_features.shape[1] > 0:
            nf = self._transform_block(
                graph.node_features,
                self.node_scaler,
                getattr(self, "node_scale_mask", None),
                getattr(self, "node_medians", None),
            )
            parts.append(nf)
        if self.coord_scaler is not None:
            coords = (
                graph.coords
                if graph.coords is not None
                else np.zeros((graph.num_nodes, 3), dtype=np.float32)
            )
            cf = self._transform_block(coords, self.coord_scaler, None, None)
            parts.append(cf)

        x_arr = (
            np.hstack(parts).astype(np.float32)
            if parts
            else np.zeros((graph.num_nodes, max(1, self.node_dim)), dtype=np.float32)
        )

        if graph.edge_features.shape[0] > 0 and graph.edge_features.shape[1] > 0:
            ef = self._transform_block(
                graph.edge_features,
                self.edge_scaler,
                getattr(self, "edge_scale_mask", None),
                getattr(self, "edge_medians", None),
            )
        else:
            ef = np.zeros((graph.num_edges, self.edge_dim), dtype=np.float32)

        kwargs: dict[str, Any] = {
            "x": torch.from_numpy(x_arr),
            "edge_index": torch.from_numpy(graph.edge_index.copy()),
            "edge_attr": torch.from_numpy(ef),
            "edge_dist": torch.from_numpy(graph.edge_distances.astype(np.float32, copy=True)),
        }

        if graph.orbital_weights is not None:
            kwargs["orbital_weights"] = torch.from_numpy(graph.orbital_weights.copy())
        if graph.pos is not None and graph.pos.shape == (graph.num_nodes, 3):
            kwargs["pos"] = torch.from_numpy(graph.pos.astype(np.float32, copy=True))

        g_dim = int(getattr(self, "global_dim", 0))
        if g_dim > 0:
            if graph.global_features is not None and graph.global_features.size == g_dim:
                raw_gf = graph.global_features.reshape(1, g_dim)
                gf = self._transform_block(
                    raw_gf,
                    getattr(self, "global_scaler", None),
                    getattr(self, "global_scale_mask", None),
                    getattr(self, "global_medians", None),
                )
            else:
                gf = np.zeros((1, g_dim), dtype=np.float32)
            kwargs["u"] = torch.from_numpy(gf)

        if target is not None:
            if self.task == "regression":
                t_transform = getattr(self, "target_transform", "none")
                t_val = float(
                    forward_target_transform(np.array([float(target)]), t_transform)[0]
                )
                scaled_t = (
                    float(self.target_scaler.transform([[t_val]])[0, 0])
                    if self.target_scaler is not None
                    else t_val
                )
                kwargs["y"] = torch.tensor([scaled_t], dtype=torch.float32)
                kwargs["y_raw"] = torch.tensor([float(target)], dtype=torch.float32)
            else:
                kwargs["y"] = torch.tensor([int(target)], dtype=torch.long)

        return Data(**kwargs)

    def transform_many(
        self,
        graphs: list[RawMolecularGraph],
        targets: np.ndarray | None = None,
    ) -> list[Any]:
        if targets is None:
            return [self.transform_graph(g, None) for g in graphs]
        return [self.transform_graph(g, targets[i]) for i, g in enumerate(graphs)]

    def inverse_transform_targets(self, scaled_preds: np.ndarray) -> np.ndarray:
        arr = np.asarray(scaled_preds, dtype=np.float64).reshape(-1, 1)
        if self.target_scaler is not None:
            arr = self.target_scaler.inverse_transform(arr)
        t_transform = getattr(self, "target_transform", "none")
        return inverse_target_transform(arr.reshape(-1), t_transform)
