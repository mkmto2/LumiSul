"""Unified tabular & molecular dataset loading, canonicalization, and grouping."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

from lumisul_training.config import ExperimentConfig


def read_tabular_file(path: str | Path, sheet_name: int | str = 0) -> pd.DataFrame:
    """Read CSV, TSV, Excel (including misnamed ``.xlsx`` with ``.csv`` extension), or Parquet."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with file_path.open("rb") as fh:
        magic = fh.read(4)

    suffix = file_path.suffix.lower()
    if magic.startswith(b"PK\x03\x04") or suffix in (".xlsx", ".xlsm"):
        return pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    if magic.startswith(b"\xd0\xcf\x11\xe0") or suffix == ".xls":
        return pd.read_excel(file_path, sheet_name=sheet_name)
    if suffix == ".parquet":
        return pd.read_parquet(file_path)

    try:
        return pd.read_csv(file_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="gbk")


def canonicalize_smiles(smiles: str) -> str | None:
    """Return RDKit canonical SMILES, or ``None`` if invalid."""
    from rdkit import Chem

    if smiles is None or pd.isna(smiles):
        return None
    text = str(smiles).strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def extract_murcko_scaffold(smiles: str) -> str | None:
    """Return the Bemis-Murcko scaffold SMILES, falling back to canonical SMILES for acyclic molecules."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if not scaffold:
        return Chem.MolToSmiles(mol, canonical=True)
    return scaffold


def _resolve_column(df: pd.DataFrame, target_name: str, label: str) -> str:
    if target_name in df.columns:
        return target_name
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    key = target_name.strip().lower()
    if key in lower_map:
        return str(lower_map[key])
    raise KeyError(
        f"Column '{target_name}' ({label}) not found. Available columns: {list(df.columns)}"
    )


def resolve_id_column(df: pd.DataFrame, id_col: str | None) -> str | None:
    """Resolve an explicit id_col or auto-detect 'graph_id' consistently across training & inference."""
    if id_col is not None:
        return _resolve_column(df, id_col, "id_col")
    if "graph_id" in df.columns:
        return "graph_id"
    return None


def _format_cutoff_class_names(cutoffs: list[float]) -> list[str]:
    names = [f"<={cutoffs[0]:g}"]
    for lo, hi in zip(cutoffs[:-1], cutoffs[1:]):
        names.append(f"({lo:g},{hi:g}]")
    names.append(f">{cutoffs[-1]:g}")
    return names


def encode_classification_targets(
    raw_series: pd.Series,
    cutoffs: list[float] | None = None,
    auto_bins: int | None = None,
) -> tuple[np.ndarray, list[str], dict[str, int], list[float] | None]:
    """Encode discrete labels or thresholded continuous targets into 0-based int64 class IDs."""
    if cutoffs is not None:
        numeric = pd.to_numeric(raw_series, errors="raise").to_numpy(dtype=np.float64)
        # np.digitize(..., right=True) places values <= cutoff[0] in bin 0
        encoded = np.digitize(numeric, bins=np.asarray(cutoffs, dtype=np.float64), right=True).astype(
            np.int64
        )
        class_names = _format_cutoff_class_names(cutoffs)
        label_mapping = {name: i for i, name in enumerate(class_names)}
        return encoded, class_names, label_mapping, list(cutoffs)

    if auto_bins is not None:
        warnings.warn(
            "Using `auto_bins` computes quantile thresholds on the full dataset before CV. "
            "For strictly leak-free classification boundaries, prefer explicit domain `--cutoffs`.",
            UserWarning,
            stacklevel=2,
        )
        numeric = pd.to_numeric(raw_series, errors="raise").to_numpy(dtype=np.float64)
        quantiles = np.linspace(0.0, 100.0, auto_bins + 1)[1:-1]
        edges = sorted(set(float(v) for v in np.percentile(numeric, quantiles)))
        if not edges:
            raise ValueError("Cannot create quantile bins from a constant target column.")
        encoded = np.digitize(numeric, bins=np.asarray(edges, dtype=np.float64), right=True).astype(
            np.int64
        )
        class_names = _format_cutoff_class_names(edges)
        label_mapping = {name: i for i, name in enumerate(class_names)}
        return encoded, class_names, label_mapping, edges

    # Direct discrete class labels (integer or categorical strings)
    numeric_try = pd.to_numeric(raw_series, errors="coerce")
    if numeric_try.notna().all() and np.all(np.isclose(numeric_try, np.round(numeric_try))):
        raw_ints = np.round(numeric_try.to_numpy(dtype=np.float64)).astype(np.int64)
        unique_vals = sorted(set(int(v) for v in raw_ints))
        remap = {v: i for i, v in enumerate(unique_vals)}
        encoded = np.asarray([remap[int(v)] for v in raw_ints], dtype=np.int64)
        class_names = [str(v) for v in unique_vals]
        label_mapping = {str(v): i for v, i in remap.items()}
        return encoded, class_names, label_mapping, None

    raw_strs = [str(v).strip() for v in raw_series.tolist()]
    unique_strs = sorted(set(raw_strs))
    label_mapping = {s: i for i, s in enumerate(unique_strs)}
    encoded = np.asarray([label_mapping[s] for s in raw_strs], dtype=np.int64)
    return encoded, unique_strs, label_mapping, None


@dataclass
class LoadedDataset:
    """Validated, aligned dataset ready for fingerprint or GNN nested CV."""

    row_ids: list[str]
    data_rows: list[int]  # 1-based row numbers in source file
    y: np.ndarray
    raw_targets: np.ndarray
    groups: np.ndarray
    smiles: list[str] | None = None
    canonical_smiles: list[str] | None = None
    graph_ids: list[str] | None = None
    class_names: list[str] | None = None
    label_mapping: dict[str, int] | None = None
    cutoffs_used: list[float] | None = None
    rows_missing_target: list[int] = field(default_factory=list)
    rows_invalid_smiles: list[int] = field(default_factory=list)
    rows_missing_graph: list[int] = field(default_factory=list)
    rows_missing_baseline: list[int] = field(default_factory=list)
    source_rows_total: int = 0
    baseline: np.ndarray | None = None
    baseline_col: str | None = None
    extra_features: np.ndarray | None = None
    extra_feature_names: list[str] = field(default_factory=list)
    dataframe: pd.DataFrame | None = None

    @property
    def n_samples(self) -> int:
        return int(len(self.y))

    @property
    def n_groups(self) -> int:
        return int(len(set(self.groups.tolist())))

    @property
    def n_classes(self) -> int:
        if self.class_names is not None:
            return len(self.class_names)
        return int(len(np.unique(self.y)))


def discover_graph_prefixes(graph_dir: str | Path) -> set[str]:
    """Return prefixes that have both ``<prefix>_nodes.csv`` and ``<prefix>_edges.csv``."""
    root = Path(graph_dir)
    if not root.exists():
        raise FileNotFoundError(f"Graph directory not found: {root}")
    prefixes: set[str] = set()
    for node_file in root.iterdir():
        if node_file.is_file() and node_file.name.endswith("_nodes.csv"):
            prefix = node_file.name[: -len("_nodes.csv")]
            if (root / f"{prefix}_edges.csv").is_file():
                prefixes.add(prefix)
    return prefixes


def load_dataset(cfg: ExperimentConfig) -> LoadedDataset:
    """Load, validate, align, and group records according to ``ExperimentConfig``."""
    cfg.validate()
    df = read_tabular_file(cfg.data.dataset_path, sheet_name=cfg.data.sheet_name)
    source_rows_total = len(df)

    target_col = _resolve_column(df, cfg.data.target_col, "target_col")
    smiles_col = (
        _resolve_column(df, cfg.data.smiles_col, "smiles_col")
        if cfg.data.smiles_col
        else None
    )
    id_col = resolve_id_column(df, cfg.data.id_col)
    group_col = (
        _resolve_column(df, cfg.data.group_col, "group_col")
        if cfg.data.group_col
        else None
    )
    baseline_col = (
        _resolve_column(df, cfg.data.baseline_col, "baseline_col")
        if cfg.data.baseline_col
        else None
    )

    available_graphs: set[str] | None = None
    directed = cfg.model_type == "gnn" and cfg.gnn.is_dmpnn
    if cfg.model_type == "gnn" and cfg.gnn.needs_graph_files:
        assert cfg.data.graph_dir is not None
        available_graphs = discover_graph_prefixes(cfg.data.graph_dir)
        if not available_graphs:
            raise ValueError(
                f"No complete '*_nodes.csv' + '*_edges.csv' pairs found in {cfg.data.graph_dir}"
            )

    rows_missing_target: list[int] = []
    rows_invalid_smiles: list[int] = []
    rows_missing_graph: list[int] = []
    rows_missing_baseline: list[int] = []

    kept_indices: list[int] = []
    data_rows: list[int] = []
    row_ids: list[str] = []
    raw_smiles_list: list[str] = []
    canonical_list: list[str] = []
    graph_ids: list[str] = []
    group_keys: list[str] = []

    need_rdkit = (
        cfg.model_type == "fingerprint"
        or directed
        or (smiles_col is not None and cfg.data.grouping in ("molecule", "scaffold"))
    )

    for idx in range(len(df)):
        row_num = idx + 1  # 1-based data row number
        raw_target = df.iloc[idx][target_col]

        # 1. Check target presence & parseability
        if pd.isna(raw_target) or str(raw_target).strip() == "":
            rows_missing_target.append(row_num)
            continue
        if cfg.task == "regression" or cfg.data.cutoffs is not None or cfg.data.auto_bins is not None:
            try:
                t_num = float(raw_target)
                if not np.isfinite(t_num):
                    rows_missing_target.append(row_num)
                    continue
                if cfg.task == "regression" and cfg.cv.target_transform == "ev" and t_num <= 0.0:
                    rows_missing_target.append(row_num)
                    continue
            except (TypeError, ValueError):
                rows_missing_target.append(row_num)
                continue

        # 1b. Check physics baseline presence & domain validity for delta-learning
        if baseline_col is not None:
            raw_base = df.iloc[idx][baseline_col]
            if pd.isna(raw_base) or str(raw_base).strip() == "":
                rows_missing_baseline.append(row_num)
                continue
            try:
                b_num = float(raw_base)
                if not np.isfinite(b_num):
                    rows_missing_baseline.append(row_num)
                    continue
                if cfg.cv.target_transform == "ev" and b_num <= 0.0:
                    rows_missing_baseline.append(row_num)
                    continue
                if cfg.cv.target_transform in ("log1p", "sqrt") and b_num < 0.0:
                    rows_missing_baseline.append(row_num)
                    continue
            except (TypeError, ValueError):
                rows_missing_baseline.append(row_num)
                continue

        # 2. Row / Graph ID resolution
        if id_col is not None:
            raw_id = df.iloc[idx][id_col]
            if pd.isna(raw_id) or str(raw_id).strip() == "":
                row_id = str(row_num)
            else:
                # Normalize float-like integer IDs from Excel (e.g., 1.0 -> "1")
                if isinstance(raw_id, (float, np.floating)) and float(raw_id).is_integer():
                    row_id = str(int(raw_id))
                else:
                    row_id = str(raw_id).strip()
        else:
            row_id = str(row_num)

        if available_graphs is not None and row_id not in available_graphs:
            rows_missing_graph.append(row_num)
            if not directed:
                continue

        # 3. SMILES canonicalization & grouping key
        canon: str | None = None
        raw_smi_str: str | None = None
        if smiles_col is not None:
            raw_smi = df.iloc[idx][smiles_col]
            if pd.isna(raw_smi) or str(raw_smi).strip() == "":
                if need_rdkit and cfg.data.drop_invalid_smiles:
                    rows_invalid_smiles.append(row_num)
                    continue
            else:
                raw_smi_str = str(raw_smi).strip()
                if need_rdkit:
                    canon = canonicalize_smiles(raw_smi_str)
                    if canon is None and cfg.data.drop_invalid_smiles:
                        rows_invalid_smiles.append(row_num)
                        continue

        if cfg.data.grouping != "none" and group_col is not None:
            raw_g = df.iloc[idx][group_col]
            if pd.isna(raw_g) or str(raw_g).strip() == "":
                raise ValueError(
                    f"Missing group identifier in group_col '{group_col}' at 1-based data row {row_num}."
                )
            if isinstance(raw_g, (float, np.floating)) and float(raw_g).is_integer():
                g_key = str(int(raw_g))
            else:
                g_key = str(raw_g).strip()
            if cfg.data.grouping == "scaffold":
                scaf = extract_murcko_scaffold(g_key)
                if scaf is not None:
                    g_key = scaf
        elif cfg.data.grouping == "molecule":
            if canon is not None:
                g_key = canon
            elif raw_smi_str is not None:
                g_key = raw_smi_str
            else:
                g_key = f"row_{row_id}"
        elif cfg.data.grouping == "scaffold":
            if canon is not None:
                scaf = extract_murcko_scaffold(canon)
                g_key = scaf if scaf is not None else canon
            else:
                g_key = f"row_{row_id}"
        else:
            g_key = f"row_{row_id}"

        kept_indices.append(idx)
        data_rows.append(row_num)
        row_ids.append(row_id)
        if smiles_col is not None:
            raw_smiles_list.append(raw_smi_str or "")
            canonical_list.append(canon or "")
        if available_graphs is not None or directed:
            graph_ids.append(row_id)
        group_keys.append(g_key)

    if not kept_indices:
        raise ValueError("No valid samples remained after filtering missing targets/SMILES/graphs.")

    sub_df = df.iloc[kept_indices].reset_index(drop=True)
    raw_target_series = sub_df[target_col]

    class_names: list[str] | None = None
    label_mapping: dict[str, int] | None = None
    cutoffs_used: list[float] | None = None

    if cfg.task == "regression":
        y = pd.to_numeric(raw_target_series, errors="raise").to_numpy(dtype=np.float64)
        raw_targets = y.copy()
    else:
        y, class_names, label_mapping, cutoffs_used = encode_classification_targets(
            raw_target_series,
            cutoffs=cfg.data.cutoffs,
            auto_bins=cfg.data.auto_bins,
        )
        raw_targets = raw_target_series.to_numpy()

    baseline_arr: np.ndarray | None = None
    if baseline_col is not None:
        baseline_arr = pd.to_numeric(sub_df[baseline_col], errors="raise").to_numpy(
            dtype=np.float64
        )

    # Resolve explicit extra_feature_cols + optional auto-discovered safe QC/sTD-DFT columns
    resolved_extra: list[str] = []
    seen_extra: set[str] = set()
    if cfg.data.extra_feature_cols:
        for col in cfg.data.extra_feature_cols:
            rc = _resolve_column(sub_df, col, "extra_feature_cols")
            if rc not in seen_extra:
                resolved_extra.append(rc)
                seen_extra.add(rc)

    if cfg.data.auto_include_qc_cols:
        excluded_auto = {target_col, smiles_col, id_col, group_col, "qc_scf_energy_hartree"}
        if baseline_col is not None and cfg.cv.include_baseline_as_feature:
            excluded_auto.add(baseline_col)
        for col in sub_df.columns:
            col_s = str(col)
            if col_s in excluded_auto or col_s in seen_extra:
                continue
            if col_s.startswith(("stddft_", "stda_", "qc_", "multiwfn_")):
                num_s = pd.to_numeric(sub_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                # Include only numeric columns with >=50% finite entries and non-zero variance
                if float(num_s.notna().mean()) >= 0.5 and float(num_s.std(skipna=True) or 0.0) > 1e-12:
                    resolved_extra.append(col_s)
                    seen_extra.add(col_s)

    extra_features: np.ndarray | None = None
    extra_feature_names: list[str] = []
    if resolved_extra:
        extra_cols_arr = [
            pd.to_numeric(sub_df[c], errors="coerce").to_numpy(dtype=np.float32)
            for c in resolved_extra
        ]
        raw_extra = np.column_stack(extra_cols_arr).astype(np.float32)
        # Preserve NaN so downstream CV pipelines / GraphScaler perform strictly fold-local
        # median imputation (converting only +/-inf -> NaN).
        extra_features = np.where(np.isfinite(raw_extra), raw_extra, np.nan).astype(np.float32)
        extra_feature_names = list(resolved_extra)

    return LoadedDataset(
        row_ids=row_ids,
        data_rows=data_rows,
        y=y,
        raw_targets=raw_targets,
        groups=np.asarray(group_keys, dtype=object),
        smiles=raw_smiles_list if smiles_col is not None else None,
        canonical_smiles=canonical_list if smiles_col is not None else None,
        graph_ids=graph_ids if available_graphs is not None or directed else None,
        class_names=class_names,
        label_mapping=label_mapping,
        cutoffs_used=cutoffs_used,
        rows_missing_target=rows_missing_target,
        rows_invalid_smiles=rows_invalid_smiles,
        rows_missing_graph=rows_missing_graph,
        rows_missing_baseline=rows_missing_baseline,
        source_rows_total=source_rows_total,
        baseline=baseline_arr,
        baseline_col=baseline_col,
        extra_features=extra_features,
        extra_feature_names=extra_feature_names,
        dataframe=sub_df,
    )


def filter_training_outliers(
    y_train: np.ndarray,
    method: str = "iqr",
    threshold: float = 1.5,
) -> np.ndarray:
    """Return a boolean keep-mask computed STRICTLY on ``y_train`` (never on val/test!)."""
    y_arr = np.asarray(y_train, dtype=np.float64)
    if len(y_arr) < 4:
        return np.ones(len(y_arr), dtype=bool)

    if method == "iqr":
        q25, q75 = np.percentile(y_arr, [25.0, 75.0])
        iqr = q75 - q25
        if iqr <= 0.0:
            return np.ones(len(y_arr), dtype=bool)
        lo = q25 - threshold * iqr
        hi = q75 + threshold * iqr
        mask = (y_arr >= lo) & (y_arr <= hi)
    elif method == "zscore":
        std = float(np.std(y_arr))
        if std <= 0.0:
            return np.ones(len(y_arr), dtype=bool)
        z = np.abs((y_arr - float(np.mean(y_arr))) / std)
        mask = z <= threshold
    elif method == "quantile":
        lo, hi = np.percentile(y_arr, [5.0, 95.0])
        mask = (y_arr >= lo) & (y_arr <= hi)
    else:
        raise ValueError(f"Unknown outlier method '{method}'.")

    # Safety guard: never filter out too much of the training fold
    if int(mask.sum()) < max(4, int(0.5 * len(y_arr))):
        return np.ones(len(y_arr), dtype=bool)
    return mask
