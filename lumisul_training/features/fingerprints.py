"""Modern RDKit molecular fingerprint featurization (leak-free, unscaled extraction)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from lumisul_training.config import FingerprintConfig

LEGACY_RDKIT_2D_DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "FractionCSP3",
    "RingCount",
    "HeavyAtomCount",
    "LabuteASA",
    "MolMR",
    "NumHeteroatoms",
    "NumValenceElectrons",
    "QED",
]

RDKIT_2D_DESCRIPTOR_NAMES = [
    *LEGACY_RDKIT_2D_DESCRIPTOR_NAMES,
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "BertzCT",
    "BalabanJ",
    "HallKierAlpha",
    "Kappa1",
    "Kappa2",
    "Chi0v",
    "Chi1v",
    "ConjugatedBondCount",
    "ConjugatedBondFraction",
    "Sp2AtomFraction",
    "MaxPartialCharge",
    "MinPartialCharge",
    "PartialChargeSpan",
]


@dataclass
class FingerprintFeatureMatrix:
    """Raw (unscaled) fingerprint feature matrix with block metadata for fold-local scaling and SHAP."""

    X: np.ndarray  # float32 (N, D)
    feature_names: list[str]
    block_slices: dict[str, tuple[int, int]]
    continuous_indices: list[int]
    count_indices: list[int] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


def _compute_gasteiger_extrema(mol) -> tuple[float, float, float]:
    from rdkit.Chem import AllChem

    try:
        m_copy = type(mol)(mol)
        AllChem.ComputeGasteigerCharges(m_copy)
        charges: list[float] = []
        for atom in m_copy.GetAtoms():
            if atom.HasProp("_GasteigerCharge"):
                v = float(atom.GetProp("_GasteigerCharge"))
                if np.isfinite(v):
                    charges.append(v)
        if not charges:
            return 0.0, 0.0, 0.0
        q_max = float(max(charges))
        q_min = float(min(charges))
        return q_max, q_min, float(q_max - q_min)
    except Exception:
        return 0.0, 0.0, 0.0


def _compute_rdkit_2d_descriptors(
    mol,
    descriptor_names: list[str] | None = None,
) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED

    names = descriptor_names or RDKIT_2D_DESCRIPTOR_NAMES
    need_charges = any(
        n in ("MaxPartialCharge", "MinPartialCharge", "PartialChargeSpan") for n in names
    )
    q_max, q_min, q_span = _compute_gasteiger_extrema(mol) if need_charges else (0.0, 0.0, 0.0)

    n_bonds = mol.GetNumBonds()
    n_conj = sum(1 for b in mol.GetBonds() if b.GetIsConjugated())
    n_atoms = mol.GetNumAtoms()
    n_sp2 = sum(
        1
        for a in mol.GetAtoms()
        if a.GetHybridization()
        in (Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP)
    )

    values: list[float] = []
    for name in names:
        if name == "QED":
            val = float(QED.qed(mol))
        elif name == "ConjugatedBondCount":
            val = float(n_conj)
        elif name == "ConjugatedBondFraction":
            val = float(n_conj) / float(max(1, n_bonds))
        elif name == "Sp2AtomFraction":
            val = float(n_sp2) / float(max(1, n_atoms))
        elif name == "MaxPartialCharge":
            val = q_max
        elif name == "MinPartialCharge":
            val = q_min
        elif name == "PartialChargeSpan":
            val = q_span
        else:
            fn = getattr(Descriptors, name)
            val = float(fn(mol))
        values.append(val)
    arr = np.asarray(values, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def compute_2d_fusion_features(
    smiles_list: list[str],
    include_maccs: bool = True,
    descriptor_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract compact, dense 2D RDKit + optional MACCS features for Hybrid 2D/3D GNN fusion."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys

    desc_names = list(descriptor_names or RDKIT_2D_DESCRIPTOR_NAMES)
    mols = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx} for 2D fusion: '{smi}'")
        mols.append(mol)

    desc_arr = np.vstack(
        [_compute_rdkit_2d_descriptors(m, desc_names) for m in mols]
    ).astype(np.float32)
    blocks = [desc_arr]
    names = [f"RDKit2D_{n}" for n in desc_names]

    if include_maccs:
        maccs_arr = np.vstack(
            [np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.float32) for m in mols]
        )
        blocks.append(maccs_arr)
        names.extend(f"MACCS_{i}" for i in range(maccs_arr.shape[1]))

    mat = np.hstack(blocks).astype(np.float32, copy=False)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, names


class FingerprintFeaturizer:
    """Stateless RDKit molecular fingerprint generator (never fits on dataset statistics)."""

    def __init__(
        self,
        cfg: FingerprintConfig,
        descriptor_names: list[str] | None = None,
    ):
        self.cfg = cfg
        self.descriptor_names = list(descriptor_names or RDKIT_2D_DESCRIPTOR_NAMES)

    def transform_smiles(self, smiles_list: list[str]) -> FingerprintFeatureMatrix:
        from rdkit import Chem
        from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

        mols = []
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(smi).strip())
            if mol is None:
                raise ValueError(f"Invalid SMILES at index {idx}: '{smi}'")
            mols.append(mol)

        blocks: list[np.ndarray] = []
        feature_names: list[str] = []
        block_slices: dict[str, tuple[int, int]] = {}
        continuous_indices: list[int] = []
        count_indices: list[int] = []
        cursor = 0

        if self.cfg.use_ecfp4:
            morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=self.cfg.ecfp4_radius,
                fpSize=self.cfg.ecfp4_bits,
            )
            if self.cfg.ecfp4_counts:
                arr = np.vstack(
                    [morgan_gen.GetCountFingerprintAsNumPy(m) for m in mols]
                ).astype(np.float32)
                count_indices.extend(range(cursor, cursor + arr.shape[1]))
            else:
                arr = np.vstack(
                    [morgan_gen.GetFingerprintAsNumPy(m) for m in mols]
                ).astype(np.float32)
            blocks.append(arr)
            feature_names.extend(f"ECFP4_{i}" for i in range(arr.shape[1]))
            block_slices["ecfp4"] = (cursor, cursor + arr.shape[1])
            cursor += arr.shape[1]

        if self.cfg.use_tt:
            # Fixed hashed Topological Torsion fingerprint (fixes legacy positional index bug)
            tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(
                fpSize=self.cfg.tt_bits
            )
            if self.cfg.tt_counts:
                arr = np.vstack(
                    [tt_gen.GetCountFingerprintAsNumPy(m) for m in mols]
                ).astype(np.float32)
                count_indices.extend(range(cursor, cursor + arr.shape[1]))
            else:
                arr = np.vstack(
                    [tt_gen.GetFingerprintAsNumPy(m) for m in mols]
                ).astype(np.float32)
            blocks.append(arr)
            feature_names.extend(f"TT_{i}" for i in range(arr.shape[1]))
            block_slices["tt"] = (cursor, cursor + arr.shape[1])
            cursor += arr.shape[1]

        if self.cfg.use_maccs:
            arr = np.vstack(
                [np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.float32) for m in mols]
            )
            blocks.append(arr)
            feature_names.extend(f"MACCS_{i}" for i in range(arr.shape[1]))
            block_slices["maccs"] = (cursor, cursor + arr.shape[1])
            cursor += arr.shape[1]

        if self.cfg.use_rdkit_descriptors:
            arr = np.vstack(
                [_compute_rdkit_2d_descriptors(m, self.descriptor_names) for m in mols]
            ).astype(np.float32)
            continuous_indices.extend(range(cursor, cursor + arr.shape[1]))
            blocks.append(arr)
            feature_names.extend(f"RDKit2D_{name}" for name in self.descriptor_names)
            block_slices["rdkit2d"] = (cursor, cursor + arr.shape[1])
            cursor += arr.shape[1]

        X = np.hstack(blocks).astype(np.float32, copy=False)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return FingerprintFeatureMatrix(
            X=X,
            feature_names=feature_names,
            block_slices=block_slices,
            continuous_indices=continuous_indices,
            count_indices=count_indices,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "use_ecfp4": self.cfg.use_ecfp4,
            "ecfp4_radius": self.cfg.ecfp4_radius,
            "ecfp4_bits": self.cfg.ecfp4_bits,
            "ecfp4_counts": self.cfg.ecfp4_counts,
            "use_tt": self.cfg.use_tt,
            "tt_bits": self.cfg.tt_bits,
            "tt_counts": self.cfg.tt_counts,
            "use_maccs": self.cfg.use_maccs,
            "use_rdkit_descriptors": self.cfg.use_rdkit_descriptors,
            "rdkit_descriptor_names": list(self.descriptor_names),
        }


def _identity_float32(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float32)


def _clean_binary_float32(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _log1p_counts_float32(X: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.log1p(np.maximum(arr, 0.0)).astype(np.float32, copy=False)


class SafeMedianImputer(BaseEstimator, TransformerMixin):
    """Clone- and pickle-safe fold-local median imputer preserving exact column shape.

    Fits per-column medians strictly on finite training entries (falling back to
    ``fill_value`` if a column is entirely NaN in a given fold). Fast-paths when
    inputs contain no non-finite values.
    """

    def __init__(self, fill_value: float = 0.0):
        self.fill_value = fill_value

    def fit(self, X: np.ndarray, y=None):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_cols = arr.shape[1]
        medians = np.full(n_cols, float(self.fill_value), dtype=np.float32)
        finite_mask = np.isfinite(arr)
        for j in range(n_cols):
            col_finite = arr[finite_mask[:, j], j]
            if col_finite.size > 0:
                medians[j] = float(np.median(col_finite))
        self.statistics_ = medians
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        bad = ~np.isfinite(arr)
        if bool(np.any(bad)):
            row_idx, col_idx = np.where(bad)
            arr[row_idx, col_idx] = self.statistics_[col_idx]
        return arr


class SafeVarianceThreshold(BaseEstimator, TransformerMixin):
    """Drop zero-variance columns strictly on training folds while never failing on all-constant inputs."""

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def fit(self, X: np.ndarray, y=None):
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        variances = np.var(arr, axis=0)
        mask = variances > float(self.threshold)
        if not bool(np.any(mask)):
            mask = np.ones(arr.shape[1], dtype=bool)
        self.support_mask_ = mask
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        return arr[:, self.support_mask_]


def build_feature_preprocessor(
    n_features: int,
    continuous_indices: list[int],
    needs_scaling: bool,
    count_indices: list[int] | None = None,
):
    """Build a fold-local sklearn preprocessor (fit strictly inside Pipeline/CV folds).

    - Tree / Tanimoto-kernel models (``needs_scaling=False``): ``SafeMedianImputer``
      imputes missing QC/continuous NaNs strictly from each training fold's medians
      while preserving exact column order and dimension for SHAP interpretability.
    - Scale-sensitive models (``needs_scaling=True``):
        * True continuous descriptors (RDKit 2D / QC / Multiwfn) -> ``SafeMedianImputer`` + ``StandardScaler``
        * Sparse count fingerprints (ECFP4/TT counts) -> ``log1p`` (avoids 1/std rare-bit blowup)
        * Binary fingerprints (ECFP4/MACCS bits) -> clean float32 passthrough (keeps 0/1 geometry intact)
        * Followed by ``SafeVarianceThreshold(0.0)`` to remove dead all-zero columns per fold.
    """
    if not needs_scaling:
        return SafeMedianImputer(fill_value=0.0)

    cont_set = set(continuous_indices or [])
    cnt_set = set(count_indices or []) - cont_set
    bin_indices = [i for i in range(n_features) if i not in cont_set and i not in cnt_set]

    transformers: list[tuple[str, Any, list[int]]] = []
    if cont_set:
        transformers.append(
            (
                "continuous",
                Pipeline(
                    [
                        ("impute", SafeMedianImputer(fill_value=0.0)),
                        ("scale", StandardScaler()),
                    ]
                ),
                sorted(cont_set),
            )
        )
    if cnt_set:
        transformers.append(
            (
                "counts",
                FunctionTransformer(_log1p_counts_float32, validate=False),
                sorted(cnt_set),
            )
        )
    if bin_indices:
        transformers.append(
            (
                "binary",
                FunctionTransformer(_clean_binary_float32, validate=False),
                bin_indices,
            )
        )

    if not transformers:
        return Pipeline(
            [
                ("impute", SafeMedianImputer(fill_value=0.0)),
                ("drop_zero_var", SafeVarianceThreshold(0.0)),
            ]
        )

    col_tx = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        [
            ("columns", col_tx),
            ("drop_zero_var", SafeVarianceThreshold(0.0)),
        ]
    )
