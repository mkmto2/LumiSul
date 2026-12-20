"""Typed configuration dataclasses with YAML/JSON serialization and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import yaml

ALL_REGRESSION_MODELS = [
    "ridge",
    "lasso",
    "elasticnet",
    "krr_tanimoto",
    "svr_tanimoto",
    "svr",
    "knn",
    "dt",
    "rf",
    "et",
    "gbdt",
    "xgboost",
    "lightgbm",
    "mlp",
    "catboost",
]

DEFAULT_REGRESSION_MODELS = [
    "ridge",
    "elasticnet",
    "krr_tanimoto",
    "svr_tanimoto",
    "svr",
    "rf",
    "et",
    "xgboost",
    "lightgbm",
]

ALL_CLASSIFICATION_MODELS = [
    "lr_l2",
    "lr_l1",
    "lr_elasticnet",
    "svc_tanimoto",
    "svc",
    "knn",
    "dt",
    "rf",
    "et",
    "gbdt",
    "xgboost",
    "lightgbm",
    "mlp",
    "catboost",
]

DEFAULT_CLASSIFICATION_MODELS = [
    "lr_l2",
    "lr_elasticnet",
    "svc_tanimoto",
    "svc",
    "rf",
    "et",
    "xgboost",
    "lightgbm",
]

VALID_GNN_BACKBONES = [
    "gine",
    "gatv2",
    "transformer",
    "mpnn",
    "dmpnn",
    "gps",
]

DEFAULT_GNN_BACKBONES = [
    "gps",
    "gine",
]

VALID_TARGET_TRANSFORMS = ("none", "ev", "log1p", "sqrt")

VALID_REGRESSION_METRICS = ("mae", "rmse", "r2")
VALID_CLASSIFICATION_METRICS = (
    "f1_macro",
    "balanced_accuracy",
    "accuracy",
    "roc_auc",
    "log_loss",
)


@dataclass
class DataConfig:
    """Input dataset, target definition, and molecule grouping settings."""

    dataset_path: str = "molecular_data/dataset.csv"
    target_col: str = "Pre-binding Absorption Peak"
    smiles_col: str | None = "Pre-binding SMILES"
    id_col: str | None = None
    graph_dir: str | None = None
    sheet_name: int | str = 0
    grouping: str = "molecule"  # "molecule" | "scaffold" | "none"
    group_col: str | None = None  # optional explicit grouping column (e.g. joint_mol_group)
    strict_graph_match: bool = False
    cutoffs: list[float] | None = None
    auto_bins: int | None = None
    baseline_col: str | None = None
    extra_feature_cols: list[str] | None = None
    auto_include_qc_cols: bool = False
    drop_invalid_smiles: bool = True

    def validate(self, model_type: str, task: str, *, require_graph_dir: bool = True) -> None:
        if self.grouping not in ("molecule", "scaffold", "none"):
            raise ValueError(
                f"Invalid grouping '{self.grouping}'. Must be 'molecule', 'scaffold', or 'none'."
            )
        if model_type == "fingerprint" and not self.smiles_col:
            raise ValueError("Fingerprint experiments require `data.smiles_col`.")
        if model_type == "gnn" and require_graph_dir and not self.graph_dir:
            raise ValueError("GNN experiments require `data.graph_dir`.")
        if self.baseline_col is not None and task != "regression":
            raise ValueError("`data.baseline_col` (delta-learning) is only valid for regression tasks.")
        if self.cutoffs is not None and self.auto_bins is not None:
            raise ValueError("Specify at most one of `data.cutoffs` or `data.auto_bins`.")
        if self.cutoffs is not None:
            if task != "classification":
                raise ValueError("`data.cutoffs` is only valid for classification tasks.")
            if len(self.cutoffs) == 0:
                raise ValueError("`data.cutoffs` cannot be empty.")
            if sorted(self.cutoffs) != list(self.cutoffs) or len(set(self.cutoffs)) != len(
                self.cutoffs
            ):
                raise ValueError("`data.cutoffs` must be strictly increasing unique numbers.")
        if self.auto_bins is not None:
            if task != "classification":
                raise ValueError("`data.auto_bins` is only valid for classification tasks.")
            if self.auto_bins < 2:
                raise ValueError("`data.auto_bins` must be >= 2.")


@dataclass
class CVConfig:
    """Strict nested cross-validation configuration."""

    outer_folds: int = 10
    inner_folds: int = 5
    seed: int = 42
    selection_metric: str | None = None
    stratify_regression: bool = True
    target_transform: str = "none"  # "none" | "ev" | "log1p" | "sqrt" (regression only)
    include_baseline_as_feature: bool = True
    tune_classification_threshold: bool = True
    remove_outliers_train_only: bool = False
    outlier_method: str = "iqr"  # "iqr" | "zscore" | "quantile"
    outlier_threshold: float = 1.5

    def validate(self, task: str) -> None:
        if self.outer_folds < 2:
            raise ValueError("`cv.outer_folds` must be >= 2.")
        if self.inner_folds < 2:
            raise ValueError("`cv.inner_folds` must be >= 2.")
        if self.target_transform not in VALID_TARGET_TRANSFORMS:
            raise ValueError(
                f"Invalid target_transform '{self.target_transform}'. "
                f"Must be one of {VALID_TARGET_TRANSFORMS}."
            )
        if task != "regression" and self.target_transform != "none":
            raise ValueError(
                "`cv.target_transform` is only applicable to regression tasks."
            )
        if self.outlier_method not in ("iqr", "zscore", "quantile"):
            raise ValueError(
                f"Invalid outlier_method '{self.outlier_method}'. "
                "Must be 'iqr', 'zscore', or 'quantile'."
            )
        if self.selection_metric is not None:
            valid = (
                VALID_REGRESSION_METRICS
                if task == "regression"
                else VALID_CLASSIFICATION_METRICS
            )
            if self.selection_metric not in valid:
                raise ValueError(
                    f"Invalid selection_metric '{self.selection_metric}' for task '{task}'. "
                    f"Valid choices: {valid}."
                )


@dataclass
class FingerprintConfig:
    """Molecular fingerprint featurization, model suite, and HPO settings."""

    use_ecfp4: bool = True
    ecfp4_radius: int = 2
    ecfp4_bits: int = 2048
    ecfp4_counts: bool = False
    use_tt: bool = True
    tt_bits: int = 2048
    tt_counts: bool = True
    use_maccs: bool = True
    use_rdkit_descriptors: bool = True
    models: list[str] | None = None
    n_trials: int = 30
    timeout_per_model: int | None = None
    enable_ensembles: bool = True
    top_n_ensemble: int = 4
    scale_target_for_linear: bool = True
    match_loss_to_metric: bool = True
    early_stopping_rounds: int | None = 40
    device: str = "cuda"
    n_jobs: int = -1

    def resolved_models(self, task: str) -> list[str]:
        if self.models:
            return list(self.models)
        return (
            list(DEFAULT_REGRESSION_MODELS)
            if task == "regression"
            else list(DEFAULT_CLASSIFICATION_MODELS)
        )

    def validate(self, task: str) -> None:
        if not (
            self.use_ecfp4
            or self.use_tt
            or self.use_maccs
            or self.use_rdkit_descriptors
        ):
            raise ValueError("At least one fingerprint or descriptor block must be enabled.")
        if self.n_trials < 1:
            raise ValueError("`fingerprint.n_trials` must be >= 1.")
        if self.top_n_ensemble < 2:
            raise ValueError("`fingerprint.top_n_ensemble` must be >= 2.")
        valid = set(
            ALL_REGRESSION_MODELS
            if task == "regression"
            else ALL_CLASSIFICATION_MODELS
        )
        for name in self.resolved_models(task):
            if name not in valid:
                raise ValueError(
                    f"Unknown fingerprint model '{name}' for task '{task}'. "
                    f"Valid models: {sorted(valid)}."
                )


@dataclass
class GNNConfig:
    """Modern 3D molecular GNN architecture, geometry, and nested training settings."""

    geometry_mode: str = "invariant"  # "invariant" | "centered" | "raw"
    use_radius_edges: bool = False
    radius_cutoff: float = 4.5
    max_radius_neighbors: int = 16
    use_3d_geometry_features: bool = True
    geometry_float64: bool = True  # retain precision until invariant descriptors are computed
    use_spatial_attn_bias: bool = True
    use_2d_fusion: bool = True
    use_2d_maccs: bool = True
    num_rbf: int = 16
    scaler_type: str = "robust"  # "robust" | "standard" | "quantile"
    target_scaler_type: str = "standard"  # "standard" | "robust"
    backbones: list[str] = field(default_factory=lambda: list(DEFAULT_GNN_BACKBONES))
    # D-MPNN builds a separate, hydrogen-suppressed graph from SMILES.
    use_local_electronic_features: bool = True
    use_orbital_pooling: bool = True
    dmpnn_search: str = "compact"
    tuning_seeds: int = 1
    n_trials: int = 50
    timeout: int | None = None
    max_epochs: int = 150
    min_epochs: int = 10
    inner_patience: int = 25
    refit_strategy: str = "cv_ensemble"  # "cv_ensemble" | "val_split" | "fixed_epochs"
    val_ratio: float = 0.15
    lr_scheduler: str = "plateau"  # "plateau" | "cosine"
    lr_patience: int = 8
    lr_factor: float = 0.5
    enable_pruning: bool = True
    use_virtual_node: bool = True
    grad_clip: float = 1.0
    loss_type: str | None = None  # regression: auto(None)|huber|mse|smooth_l1|l1; cls: cross_entropy|focal
    huber_delta: float = 0.5
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    use_class_weights: bool = False
    device: str = "cuda"
    prestage_to_gpu: bool = True
    num_workers: int = 0
    refit_seeds: int = 1

    @property
    def is_dmpnn(self) -> bool:
        return self.backbones == ["dmpnn"]

    @property
    def needs_graph_files(self) -> bool:
        return not self.is_dmpnn or self.use_local_electronic_features or self.use_orbital_pooling

    def resolved_loss_type(self, task: str, selection_metric: str | None = None) -> str:
        if self.loss_type is not None:
            return self.loss_type
        if task == "regression":
            if selection_metric in ("rmse", "r2"):
                return "mse"
            return "huber"
        return "cross_entropy"

    def validate(self, task: str) -> None:
        if self.geometry_mode not in ("invariant", "centered", "raw"):
            raise ValueError(
                f"Invalid geometry_mode '{self.geometry_mode}'. "
                "Must be 'invariant', 'centered', or 'raw'."
            )
        if self.scaler_type not in ("robust", "standard", "quantile"):
            raise ValueError(
                f"Invalid scaler_type '{self.scaler_type}'. Must be 'robust', 'standard', or 'quantile'."
            )
        if self.target_scaler_type not in ("standard", "robust"):
            raise ValueError(
                f"Invalid target_scaler_type '{self.target_scaler_type}'. Must be 'standard' or 'robust'."
            )
        if not self.backbones:
            raise ValueError("`gnn.backbones` must contain at least one backbone.")
        if "dmpnn" in self.backbones and not self.is_dmpnn:
            raise ValueError("Use backbones: [dmpnn] alone. Its heavy-atom input differs from the 3D backbones.")
        if self.is_dmpnn and (self.use_radius_edges or self.geometry_mode != "invariant"):
            raise ValueError("D-MPNN uses covalent bonds and invariant inputs only.")
        for b in self.backbones:
            if b not in VALID_GNN_BACKBONES:
                raise ValueError(
                    f"Unknown GNN backbone '{b}'. Valid choices: {VALID_GNN_BACKBONES}."
                )
        if self.n_trials < 1:
            raise ValueError("`gnn.n_trials` must be >= 1.")
        if self.max_epochs < 1:
            raise ValueError("`gnn.max_epochs` must be >= 1.")
        if self.min_epochs < 1 or self.min_epochs > self.max_epochs:
            raise ValueError("`gnn.min_epochs` must satisfy 1 <= min_epochs <= max_epochs.")
        if self.refit_strategy not in ("cv_ensemble", "val_split", "fixed_epochs"):
            raise ValueError(
                f"Invalid refit_strategy '{self.refit_strategy}'. "
                "Must be 'cv_ensemble', 'val_split', or 'fixed_epochs'."
            )
        if not (0.05 <= self.val_ratio <= 0.45):
            raise ValueError("`gnn.val_ratio` must satisfy 0.05 <= val_ratio <= 0.45.")
        if self.lr_scheduler not in ("plateau", "cosine"):
            raise ValueError(
                f"Invalid lr_scheduler '{self.lr_scheduler}'. Must be 'plateau' or 'cosine'."
            )
        if self.lr_patience < 1:
            raise ValueError("`gnn.lr_patience` must be >= 1.")
        if not (0.0 < self.lr_factor < 1.0):
            raise ValueError("`gnn.lr_factor` must satisfy 0 < lr_factor < 1.")
        if self.focal_gamma < 0.0:
            raise ValueError("`gnn.focal_gamma` must be >= 0.")
        if self.dmpnn_search not in ("compact", "expanded"):
            raise ValueError("`gnn.dmpnn_search` must be compact or expanded.")
        if type(self.tuning_seeds) is not int or self.tuning_seeds < 1:
            raise ValueError("`gnn.tuning_seeds` must be a positive integer.")
        if not self.is_dmpnn and (self.dmpnn_search != "compact" or self.tuning_seeds != 1):
            raise ValueError("Expanded search and repeated inner seeds require backbones: [dmpnn].")
        if self.refit_seeds < 1:
            raise ValueError("`gnn.refit_seeds` must be >= 1.")
        loss = self.resolved_loss_type(task)
        if task == "regression" and loss not in ("huber", "mse", "smooth_l1", "l1"):
            raise ValueError(f"Invalid regression GNN loss '{loss}'.")
        if task == "classification" and loss not in ("cross_entropy", "focal"):
            raise ValueError(f"Invalid classification GNN loss '{loss}'.")


@dataclass
class OutputConfig:
    """Output directory, plotting, SHAP, warning control, and checkpoint serialization settings."""

    output_dir: str | None = None
    runs_root: str = "runs"
    run_name: str | None = None
    save_plots: bool = True
    run_shap: bool = False
    shap_max_samples: int = 500
    save_all_base_models: bool = False
    ignore_warnings: bool = True
    log_each_trial: bool = True


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    model_type: str = "fingerprint"  # "fingerprint" | "gnn"
    task: str = "regression"  # "regression" | "classification"
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    fingerprint: FingerprintConfig = field(default_factory=FingerprintConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def resolved_selection_metric(self) -> str:
        if self.cv.selection_metric is not None:
            return self.cv.selection_metric
        return "mae" if self.task == "regression" else "f1_macro"

    def validate(self) -> None:
        if self.model_type not in ("fingerprint", "gnn"):
            raise ValueError(
                f"Invalid model_type '{self.model_type}'. Must be 'fingerprint' or 'gnn'."
            )
        if self.task not in ("regression", "classification"):
            raise ValueError(
                f"Invalid task '{self.task}'. Must be 'regression' or 'classification'."
            )
        self.data.validate(self.model_type, self.task, require_graph_dir=self.gnn.needs_graph_files)
        self.cv.validate(self.task)
        if self.model_type == "fingerprint":
            self.fingerprint.validate(self.task)
        else:
            self.gnn.validate(self.task)
            if self.gnn.is_dmpnn and not self.data.smiles_col:
                raise ValueError("D-MPNN requires data.smiles_col for the molecular topology.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        data_cfg = DataConfig(**raw.get("data", {}))
        cv_cfg = CVConfig(**raw.get("cv", {}))
        fp_cfg = FingerprintConfig(**raw.get("fingerprint", {}))
        gnn_cfg = GNNConfig(**raw.get("gnn", {}))
        out_cfg = OutputConfig(**raw.get("output", {}))
        cfg = cls(
            model_type=raw.get("model_type", "fingerprint"),
            task=raw.get("task", "regression"),
            data=data_cfg,
            cv=cv_cfg,
            fingerprint=fp_cfg,
            gnn=gnn_cfg,
            output=out_cfg,
        )
        cfg.validate()
        return cfg

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(payload)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
