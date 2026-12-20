"""Unified CLI for LumiSul nested cross-validation training, inference, SHAP, and auditing."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

from lumisul_training.runtime import suppress_all_warnings

suppress_all_warnings()

from lumisul_training.audit import audit_run_directory
from lumisul_training.config import ExperimentConfig
from lumisul_training.data import load_dataset
from lumisul_training.explain import explain_run_directory
from lumisul_training.inference import predict_from_run
from lumisul_training.quantum import (
    extract_multiwfn_for_dataset,
    extract_stddft_for_dataset,
)
from lumisul_training.trainers import run_fingerprint_nested_cv, run_gnn_nested_cv


def _resolve_run_dir(cfg: ExperimentConfig) -> Path:
    if cfg.output.output_dir:
        return Path(cfg.output.output_dir)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = cfg.output.run_name or f"{cfg.model_type}-{cfg.task}"
    return Path(cfg.output.runs_root) / f"{prefix}-{ts}"


def _build_config_from_train_args(args: argparse.Namespace) -> ExperimentConfig:
    cfg = (
        ExperimentConfig.from_yaml(args.config)
        if args.config
        else ExperimentConfig()
    )

    if args.model is not None:
        cfg.model_type = args.model
    if args.task is not None:
        cfg.task = args.task
    if args.dataset is not None:
        cfg.data.dataset_path = args.dataset
    if args.target is not None:
        cfg.data.target_col = args.target
    if args.smiles is not None:
        cfg.data.smiles_col = args.smiles
    if args.id_col is not None:
        cfg.data.id_col = args.id_col
    if args.graph_dir is not None:
        cfg.data.graph_dir = args.graph_dir
    if args.grouping is not None:
        cfg.data.grouping = args.grouping
    if args.group_col is not None:
        cfg.data.group_col = args.group_col
    if args.strict_graph_match:
        cfg.data.strict_graph_match = True
    if args.cutoffs is not None:
        cfg.data.cutoffs = [float(x) for x in args.cutoffs]
    if args.auto_bins is not None:
        cfg.data.auto_bins = int(args.auto_bins)
    if args.baseline_col is not None:
        cfg.data.baseline_col = args.baseline_col
    if args.extra_feature_cols is not None:
        cfg.data.extra_feature_cols = list(args.extra_feature_cols)
    if args.auto_qc_features:
        cfg.data.auto_include_qc_cols = True

    if args.outer_folds is not None:
        cfg.cv.outer_folds = int(args.outer_folds)
    if args.inner_folds is not None:
        cfg.cv.inner_folds = int(args.inner_folds)
    if args.seed is not None:
        cfg.cv.seed = int(args.seed)
    if args.selection_metric is not None:
        cfg.cv.selection_metric = args.selection_metric
    if args.target_transform is not None:
        cfg.cv.target_transform = args.target_transform
    if args.no_baseline_feature:
        cfg.cv.include_baseline_as_feature = False
    if args.no_tune_threshold:
        cfg.cv.tune_classification_threshold = False
    if args.no_stratify_regression:
        cfg.cv.stratify_regression = False
    if args.remove_outliers_train_only:
        cfg.cv.remove_outliers_train_only = True

    if args.models is not None:
        cfg.fingerprint.models = list(args.models)
    if args.n_trials is not None:
        if cfg.model_type == "fingerprint":
            cfg.fingerprint.n_trials = int(args.n_trials)
        else:
            cfg.gnn.n_trials = int(args.n_trials)
    if args.no_ensembles:
        cfg.fingerprint.enable_ensembles = False
    if args.use_rdkit_descriptors:
        cfg.fingerprint.use_rdkit_descriptors = True
    if args.no_rdkit_descriptors:
        cfg.fingerprint.use_rdkit_descriptors = False
    if args.no_match_loss:
        cfg.fingerprint.match_loss_to_metric = False
    if args.early_stopping_rounds is not None:
        es_val = int(args.early_stopping_rounds)
        cfg.fingerprint.early_stopping_rounds = es_val if es_val > 0 else None

    if args.backbones is not None:
        cfg.gnn.backbones = list(args.backbones)
    if args.no_local_electronic_features:
        cfg.gnn.use_local_electronic_features = False
    if args.no_orbital_pooling:
        cfg.gnn.use_orbital_pooling = False
    if args.tuning_seeds is not None:
        cfg.gnn.tuning_seeds = args.tuning_seeds
    if args.max_epochs is not None:
        cfg.gnn.max_epochs = int(args.max_epochs)
    if args.min_epochs is not None:
        cfg.gnn.min_epochs = int(args.min_epochs)
    if args.inner_patience is not None:
        cfg.gnn.inner_patience = int(args.inner_patience)
    if args.refit_strategy is not None:
        cfg.gnn.refit_strategy = args.refit_strategy
    if args.val_ratio is not None:
        cfg.gnn.val_ratio = float(args.val_ratio)
    if args.lr_scheduler is not None:
        cfg.gnn.lr_scheduler = args.lr_scheduler
    if args.lr_patience is not None:
        cfg.gnn.lr_patience = int(args.lr_patience)
    if args.lr_factor is not None:
        cfg.gnn.lr_factor = float(args.lr_factor)
    if args.no_pruning:
        cfg.gnn.enable_pruning = False
    if args.use_virtual_node:
        cfg.gnn.use_virtual_node = True
    if args.no_virtual_node:
        cfg.gnn.use_virtual_node = False
    if args.no_3d_geom:
        cfg.gnn.use_3d_geometry_features = False
    if args.no_spatial_bias:
        cfg.gnn.use_spatial_attn_bias = False
    if args.no_2d_fusion:
        cfg.gnn.use_2d_fusion = False
    if args.no_2d_maccs:
        cfg.gnn.use_2d_maccs = False
    if args.loss_type is not None:
        cfg.gnn.loss_type = args.loss_type
    if args.huber_delta is not None:
        cfg.gnn.huber_delta = float(args.huber_delta)
    if args.focal_gamma is not None:
        cfg.gnn.focal_gamma = float(args.focal_gamma)
    if args.use_class_weights:
        cfg.gnn.use_class_weights = True
    if args.geometry_mode is not None:
        cfg.gnn.geometry_mode = args.geometry_mode
    if args.use_radius_edges:
        cfg.gnn.use_radius_edges = True
    if args.refit_seeds is not None:
        cfg.gnn.refit_seeds = int(args.refit_seeds)
    if args.device is not None:
        cfg.gnn.device = args.device
        cfg.fingerprint.device = args.device

    if args.output_dir is not None:
        cfg.output.output_dir = args.output_dir
    if args.runs_root is not None:
        cfg.output.runs_root = args.runs_root
    if args.run_name is not None:
        cfg.output.run_name = args.run_name
    if args.no_plots:
        cfg.output.save_plots = False
    if args.shap:
        cfg.output.run_shap = True
    if args.show_warnings:
        cfg.output.ignore_warnings = False
    if args.quiet_trials:
        cfg.output.log_each_trial = False

    cfg.validate()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lumisul_training",
        description="LumiSul leak-free nested cross-validation framework (Fingerprints & 3D GNNs).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose debug logging."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── train ──────────────────────────────────────────────────────────────────
    p_train = sub.add_parser("train", help="Run strict nested cross-validation and final refit.")
    p_train.add_argument("--config", type=str, default=None, help="Path to YAML experiment config.")
    p_train.add_argument("--model", choices=["fingerprint", "gnn"], default=None)
    p_train.add_argument("--task", choices=["regression", "classification"], default=None)
    p_train.add_argument("--dataset", type=str, default=None, help="CSV/Excel/Parquet dataset path.")
    p_train.add_argument("--target", type=str, default=None, help="Target column name.")
    p_train.add_argument("--smiles", type=str, default=None, help="SMILES column name.")
    p_train.add_argument("--id-col", type=str, default=None, help="Explicit molecule/graph ID column.")
    p_train.add_argument("--graph-dir", type=str, default=None, help="Directory with '*_nodes.csv' & '*_edges.csv'.")
    p_train.add_argument("--grouping", choices=["molecule", "scaffold", "none"], default=None)
    p_train.add_argument(
        "--group-col",
        type=str,
        default=None,
        help="Optional explicit grouping column (e.g. joint_mol_group isolating both Pre- and Post-binding identities).",
    )
    p_train.add_argument(
        "--strict-graph-match",
        action="store_true",
        help="Fail training if any D-MPNN graph fails local Multiwfn alignment.",
    )
    p_train.add_argument("--cutoffs", type=float, nargs="+", default=None, help="Explicit classification thresholds.")
    p_train.add_argument("--auto-bins", type=int, default=None, help="Quantile bins (warning: data-dependent).")
    p_train.add_argument(
        "--baseline-col",
        type=str,
        default=None,
        help="Physics baseline column (e.g. stddft_first_bright_nm) to enable Delta-Learning residual training.",
    )
    p_train.add_argument(
        "--extra-feature-cols",
        type=str,
        nargs="+",
        default=None,
        help="Additional numeric columns in dataset (e.g. Multiwfn/sTD-DFT descriptors) fused into both FP & GNN.",
    )
    p_train.add_argument(
        "--auto-qc-features",
        action="store_true",
        help="Automatically include all safe numeric stddft_*/stda_*/qc_*/multiwfn_* columns as features.",
    )
    p_train.add_argument("--outer-folds", type=int, default=None)
    p_train.add_argument("--inner-folds", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--selection-metric", type=str, default=None)
    p_train.add_argument(
        "--target-transform",
        choices=["none", "ev", "log1p", "sqrt"],
        default=None,
        help="Physics-aware regression target transform (e.g. 'ev' for wavelength nm, 'log1p' for response time).",
    )
    p_train.add_argument(
        "--no-baseline-feature",
        action="store_true",
        help="In Delta-Learning mode, do not automatically append baseline_col as an input feature.",
    )
    p_train.add_argument("--no-tune-threshold", action="store_true", help="Disable leak-free binary threshold calibration.")
    p_train.add_argument("--no-stratify-regression", action="store_true")
    p_train.add_argument("--remove-outliers-train-only", action="store_true")

    # Fingerprint options
    p_train.add_argument("--models", type=str, nargs="+", default=None, help="Fingerprint/QSAR model names.")
    p_train.add_argument("--n-trials", type=int, default=None, help="Optuna trials per inner search.")
    p_train.add_argument("--no-ensembles", action="store_true")
    p_train.add_argument("--use-rdkit-descriptors", action="store_true")
    p_train.add_argument("--no-rdkit-descriptors", action="store_true", help="Disable default RDKit 2D descriptors.")
    p_train.add_argument("--no-match-loss", action="store_true", help="Disable automatic MAE/RMSE loss matching for trees/boosting.")
    p_train.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=None,
        help="Validation early-stopping rounds for XGBoost/LightGBM (0 disables).",
    )

    # GNN options
    p_train.add_argument("--backbones", type=str, nargs="+", default=None, help="GNN backbones: gps gine gatv2 transformer mpnn, or dmpnn alone")
    p_train.add_argument("--no-local-electronic-features", action="store_true", help="D-MPNN ablation without local atomic and bond descriptors.")
    p_train.add_argument("--no-orbital-pooling", action="store_true", help="D-MPNN ablation with mean/max readout only.")
    p_train.add_argument("--tuning-seeds", type=int, default=None, help="D-MPNN training seeds per inner fold and trial.")
    p_train.add_argument("--max-epochs", type=int, default=None)
    p_train.add_argument("--min-epochs", type=int, default=None)
    p_train.add_argument("--inner-patience", type=int, default=None)
    p_train.add_argument(
        "--refit-strategy",
        choices=["cv_ensemble", "val_split", "fixed_epochs"],
        default=None,
        help="Outer GNN training strategy (default: cv_ensemble, validation-guided best-epoch checkpointing).",
    )
    p_train.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        help="Validation split fraction inside outer_train when --refit-strategy=val_split.",
    )
    p_train.add_argument(
        "--lr-scheduler",
        choices=["plateau", "cosine"],
        default=None,
        help="GNN LR scheduler (default: plateau driven by validation metric).",
    )
    p_train.add_argument("--lr-patience", type=int, default=None)
    p_train.add_argument("--lr-factor", type=float, default=None)
    p_train.add_argument("--no-pruning", action="store_true", help="Disable Optuna inner-fold pruning.")
    p_train.add_argument("--use-virtual-node", action="store_true", help="Enable global Virtual Node for local GNN backbones.")
    p_train.add_argument("--no-virtual-node", action="store_true", help="Disable default Virtual Node for local GNN backbones.")
    p_train.add_argument("--no-3d-geom", action="store_true", help="Disable SE(3)-invariant 3D angle/dihedral/planarity/steric features.")
    p_train.add_argument("--no-spatial-bias", action="store_true", help="Disable Graphormer-3D pairwise distance attention bias in GPS.")
    p_train.add_argument("--no-2d-fusion", action="store_true", help="Disable Hybrid 2D RDKit+MACCS fusion in GNN.")
    p_train.add_argument("--no-2d-maccs", action="store_true", help="Use only RDKit 2D descriptors (without MACCS) in GNN 2D fusion.")
    p_train.add_argument("--loss-type", type=str, default=None, help="GNN loss: huber|mse|smooth_l1|l1|cross_entropy|focal")
    p_train.add_argument("--huber-delta", type=float, default=None)
    p_train.add_argument("--focal-gamma", type=float, default=None)
    p_train.add_argument("--use-class-weights", action="store_true", help="Use inverse-frequency class weights in GNN classification.")
    p_train.add_argument("--geometry-mode", choices=["invariant", "centered", "raw"], default=None)
    p_train.add_argument("--use-radius-edges", action="store_true")
    p_train.add_argument("--refit-seeds", type=int, default=None)
    p_train.add_argument("--device", type=str, default=None)

    # Output options
    p_train.add_argument("--output-dir", type=str, default=None)
    p_train.add_argument("--runs-root", type=str, default=None)
    p_train.add_argument("--run-name", type=str, default=None)
    p_train.add_argument("--no-plots", action="store_true")
    p_train.add_argument("--shap", action="store_true")
    p_train.add_argument("--show-warnings", action="store_true", help="Do not suppress warnings.")
    p_train.add_argument("--quiet-trials", action="store_true", help="Hide per-trial inner HPO output.")

    # ── predict ────────────────────────────────────────────────────────────────
    p_pred = sub.add_parser("predict", help="Predict on new molecules using a trained run bundle.")
    p_pred.add_argument("--run", required=True, help="Run directory or path to final_model.{joblib,pt}.")
    p_pred.add_argument("--input", type=str, default=None, help="Input CSV/Excel file.")
    p_pred.add_argument("--graph-dir", type=str, default=None, help="Graph directory for GNN prediction.")
    p_pred.add_argument("--smiles-col", type=str, default=None)
    p_pred.add_argument("--id-col", type=str, default=None)
    p_pred.add_argument("--target-col", type=str, default=None, help="Optional true target column for evaluation.")
    p_pred.add_argument("--output", required=True, help="Output predictions CSV path.")
    p_pred.add_argument("--device", type=str, default="cuda")
    p_pred.add_argument("--batch-size", type=int, default=32)
    p_pred.add_argument(
        "--strict-graph-match",
        action="store_true",
        help="Abort D-MPNN inference if any row's local graph file is missing or fails identity alignment.",
    )

    # ── explain ────────────────────────────────────────────────────────────────
    p_exp = sub.add_parser("explain", help="Run SHAP interpretability on a completed fingerprint run.")
    p_exp.add_argument("--run", required=True, help="Completed fingerprint run directory.")
    p_exp.add_argument("--dataset", type=str, default=None, help="Override dataset path if moved.")
    p_exp.add_argument("--model-name", type=str, default=None, help="Specific saved tree model to explain.")
    p_exp.add_argument("--max-samples", type=int, default=500)

    # ── audit ──────────────────────────────────────────────────────────────────
    p_aud = sub.add_parser("audit", help="Verify split integrity and zero-leakage invariants on a run.")
    p_aud.add_argument("--run", required=True, help="Completed run directory.")

    # ── extract-stddft ─────────────────────────────────────────────────────────
    p_qc = sub.add_parser(
        "extract-stddft",
        help="Batch-run sTDA/sTD-DFT & parse ground-state FMO/CDFT from .fchk/.molden/.xyz for Delta-Learning.",
    )
    p_qc.add_argument("--dataset", required=True, help="Input dataset CSV/Excel path.")
    p_qc.add_argument("--qc-dir", required=True, help="Directory with .fchk/.molden/.xyz or precomputed tda.dat files.")
    p_qc.add_argument("--output-dataset", required=True, help="Output CSV path with merged QC & sTD-DFT columns.")
    p_qc.add_argument("--work-dir", type=str, default=None, help="Working/cache directory for converted .molden & tda.dat.")
    p_qc.add_argument("--id-col", type=str, default=None, help="Molecule ID column matching QC filenames (default: 1-based row).")
    p_qc.add_argument("--smiles-col", type=str, default=None, help="SMILES column in --dataset for --qc-index-csv linking (auto-detected if omitted).")
    p_qc.add_argument("--id-offset", type=int, default=0, help="Integer offset added to 1-based row IDs when QC files are numbered from e.g. Excel row 2 (+1).")
    p_qc.add_argument("--qc-index-csv", type=str, default=None, help="Reference CSV/Excel (e.g. B.csv) whose row numbers named the QC files; matched by SMILES.")
    p_qc.add_argument("--qc-index-smiles-col", type=str, default=None, help="SMILES column inside --qc-index-csv (auto-detects 'p'/'Pre-binding SMILES'/'SMILES').")
    p_qc.add_argument("--qc-index-start", type=int, default=2, help="First data row number in --qc-index-csv (default: 2 for Excel row numbers).")
    p_qc.add_argument("--target", type=str, default=None, help="Optional experimental target column to benchmark raw sTD-DFT.")
    p_qc.add_argument(
        "--method",
        choices=["stddft", "stda", "xtb_stddft", "xtb_stda", "qc_only"],
        default="stddft",
        help="Excited-state method (default: stddft = Grimme stda -rpa; qc_only parses .fchk/.molden without binaries).",
    )
    p_qc.add_argument("--functional", type=str, default="b3lyp", help="DFT functional preset for -ax (b3lyp|pbe0|m062x|bhlyp|cam-b3lyp|wb97xd).")
    p_qc.add_argument("--ax", type=float, default=None, help="Explicit exact-exchange fraction -ax passed to stda (overrides --functional).")
    p_qc.add_argument("--energy-cutoff", type=float, default=7.0, help="Excitation energy cutoff in eV (default: 7.0).")
    p_qc.add_argument("--min-nm", type=float, default=250.0, help="Lower wavelength bound (nm) for UV-Vis peak selection.")
    p_qc.add_argument("--max-nm", type=float, default=1200.0, help="Upper wavelength bound (nm) for UV-Vis peak selection.")
    p_qc.add_argument("--bright-f", type=float, default=0.05, help="Oscillator strength threshold for stddft_first_bright_nm.")
    p_qc.add_argument("--sigma-ev", type=float, default=0.30, help="Gaussian broadening width (eV) for stddft_spec_peak_nm.")
    p_qc.add_argument("--stda-exe", type=str, default="stda", help="Path or command name for Grimme stda executable (e.g. stda.exe).")
    p_qc.add_argument("--multiwfn-exe", type=str, default="Multiwfn", help="Path or command name for Multiwfn executable.")
    p_qc.add_argument("--xtb4stda-exe", type=str, default="xtb4stda", help="Path or command name for xtb4stda executable.")
    p_qc.add_argument("--molden-menu-option", type=str, default="6", help="Multiwfn 100->2 sub-option for .molden export (default: 6).")
    p_qc.add_argument("--extra-stda-args", type=str, nargs="*", default=None, help="Additional flags passed directly to stda.")
    p_qc.add_argument("--filename-pattern", type=str, default="{id}", help="Filename stem template matching molecule ID (e.g. 'mol_{id}').")
    p_qc.add_argument("--workers", type=int, default=4, help="Parallel worker threads for batch execution.")
    p_qc.add_argument("--no-skip-existing", action="store_true", help="Re-run even if cached tda.dat/stda.log exists in --work-dir.")
    p_qc.add_argument("--timeout", type=int, default=180, help="Per-molecule timeout in seconds.")

    # ── extract-multiwfn ───────────────────────────────────────────────────────
    p_mw = sub.add_parser(
        "extract-multiwfn",
        help="Batch-extract single-point FMO/CDFT + Multiwfn (charges, FMO composition, Mayer BO, ESP/MPI) features.",
    )
    p_mw.add_argument("--dataset", required=True, help="Input dataset CSV/Excel path.")
    p_mw.add_argument("--qc-dir", required=True, help="Directory containing .fchk/.fch/.mwfn/.molden/.wfx/.wfn/.log files.")
    p_mw.add_argument("--output-dataset", required=True, help="Output CSV path with merged single-point & Multiwfn global columns.")
    p_mw.add_argument("--graph-dir", type=str, default=None, help="Optional source 3D graph directory ('*_nodes.csv', '*_edges.csv').")
    p_mw.add_argument("--output-graph-dir", type=str, default=None, help="Optional target directory to write quantum-enriched 3D graphs.")
    p_mw.add_argument("--work-dir", type=str, default=None, help="Working/cache directory for per-molecule Multiwfn logs & .chg files.")
    p_mw.add_argument("--id-col", type=str, default=None, help="Molecule ID column matching graph/QC filenames (default: 1-based row).")
    p_mw.add_argument("--smiles-col", type=str, default=None, help="SMILES column in --dataset for reference-CSV linking & heavy-atom formula verification.")
    p_mw.add_argument("--id-offset", type=int, default=0, help="Integer offset added to 1-based row IDs when QC files are numbered from Excel row 2 (+1).")
    p_mw.add_argument("--qc-index-csv", type=str, default=None, help="Reference CSV/Excel (e.g. B.csv) whose row numbers named the QC files; matched by SMILES.")
    p_mw.add_argument("--qc-index-smiles-col", type=str, default=None, help="SMILES column inside --qc-index-csv (auto-detects 'p'/'Pre-binding SMILES'/'SMILES').")
    p_mw.add_argument("--qc-index-start", type=int, default=2, help="First data row number in --qc-index-csv (default: 2 for Excel row numbers).")
    p_mw.add_argument("--no-verify-formula", action="store_true", help="Disable RDKit heavy-atom molecular formula cross-verification.")
    p_mw.add_argument("--skip-formula-mismatch", action="store_true", help="Leave features as NaN if heavy-atom formula mismatches SMILES.")
    p_mw.add_argument("--no-verify-charge", action="store_true", help="Disable QC net-charge vs SMILES formal-charge cross-verification.")
    p_mw.add_argument("--skip-charge-mismatch", action="store_true", help="Leave features as NaN if QC net charge mismatches SMILES formal charge.")
    p_mw.add_argument("--required-method", type=str, default=None, help="Optional DFT functional/method whitelist (e.g. 'b3lyp' or 'b3lyp,pbe0'); mismatched QC files are left as NaN.")
    p_mw.add_argument("--required-basis", type=str, default=None, help="Optional basis set whitelist (e.g. '6-31g(d)'); mismatched QC files are left as NaN.")
    p_mw.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        choices=["charges", "fmo", "bond_order", "surface", "none"],
        default=["charges", "fmo", "bond_order", "surface"],
        help="Multiwfn tasks to run (use 'none' to run pure-Python .fchk/.molden/.log parsing without Multiwfn).",
    )
    p_mw.add_argument(
        "--charge-method",
        choices=["adch", "cm5", "hirshfeld"],
        default="adch",
        help="Multiwfn Function 7 atomic charge scheme (default: adch).",
    )
    p_mw.add_argument("--multiwfn-exe", type=str, default="Multiwfn", help="Path or command name for Multiwfn executable.")
    p_mw.add_argument("--filename-pattern", type=str, default="{id}E", help="Default: E/EE formatted checkpoints. Use '{id}' for legacy unmarked inputs.")
    p_mw.add_argument("--include-unmapped-e", action="store_true", help="Also extract alternate and unmatched E files to the separate source tables.")
    p_mw.add_argument("--coord-tol", type=float, default=0.25, help="3D coordinate matching tolerance in Angstroms for graph enrichment.")
    p_mw.add_argument("--workers", type=int, default=4, help="Parallel worker threads for batch execution.")
    p_mw.add_argument("--no-skip-existing", action="store_true", help="Re-run Multiwfn tasks even if cached multiwfn.log exists.")
    p_mw.add_argument("--timeout", type=int, default=2400, help="Per-task timeout in seconds.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "show_warnings", False):
        suppress_all_warnings()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "train":
        cfg = _build_config_from_train_args(args)
        run_dir = _resolve_run_dir(cfg)
        dataset = load_dataset(cfg)

        if cfg.model_type == "fingerprint":
            result = run_fingerprint_nested_cv(cfg, dataset, run_dir)
        else:
            result = run_gnn_nested_cv(cfg, dataset, run_dir)

        audit_report = audit_run_directory(run_dir)
        (run_dir / "audit.json").write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        primary = result["primary_candidate"]
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "primary_candidate": primary,
                    "overall_oof": result["summary"][primary]["overall_oof"],
                    "audit_passed": audit_report["passed"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if audit_report["passed"] else 2

    if args.command == "predict":
        out_df, eval_metrics = predict_from_run(
            run_or_model_path=args.run,
            input_path=args.input,
            graph_dir=args.graph_dir,
            smiles_col=args.smiles_col,
            id_col=args.id_col,
            target_col=args.target_col,
            output_csv=args.output,
            device=args.device,
            batch_size=args.batch_size,
            strict_graph_match=args.strict_graph_match,
        )
        print(
            json.dumps(
                {
                    "n_predictions": len(out_df),
                    "output_csv": str(args.output),
                    "evaluation_metrics": eval_metrics,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "explain":
        summary = explain_run_directory(
            run_dir=args.run,
            dataset_path=args.dataset,
            model_name=args.model_name,
            max_samples=args.max_samples,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "audit":
        report = audit_run_directory(args.run)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["passed"] else 2

    if args.command == "extract-stddft":
        summary = extract_stddft_for_dataset(
            dataset_path=args.dataset,
            qc_dir=args.qc_dir,
            output_dataset=args.output_dataset,
            work_dir=args.work_dir,
            id_col=args.id_col,
            smiles_col=args.smiles_col,
            id_offset=args.id_offset,
            qc_index_csv=args.qc_index_csv,
            qc_index_smiles_col=args.qc_index_smiles_col,
            qc_index_start=args.qc_index_start,
            target_col=args.target,
            method=args.method,
            functional=args.functional,
            ax=args.ax,
            energy_cutoff_ev=args.energy_cutoff,
            min_nm=args.min_nm,
            max_nm=args.max_nm,
            bright_f_threshold=args.bright_f,
            sigma_ev=args.sigma_ev,
            stda_exe=args.stda_exe,
            multiwfn_exe=args.multiwfn_exe,
            xtb4stda_exe=args.xtb4stda_exe,
            molden_menu_option=args.molden_menu_option,
            extra_stda_args=args.extra_stda_args,
            filename_pattern=args.filename_pattern,
            workers=args.workers,
            skip_existing=not args.no_skip_existing,
            timeout_sec=args.timeout,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "extract-multiwfn":
        summary = extract_multiwfn_for_dataset(
            dataset_path=args.dataset,
            qc_dir=args.qc_dir,
            output_dataset=args.output_dataset,
            graph_dir=args.graph_dir,
            output_graph_dir=args.output_graph_dir,
            work_dir=args.work_dir,
            id_col=args.id_col,
            smiles_col=args.smiles_col,
            id_offset=args.id_offset,
            qc_index_csv=args.qc_index_csv,
            qc_index_smiles_col=args.qc_index_smiles_col,
            qc_index_start=args.qc_index_start,
            verify_formula=not args.no_verify_formula,
            skip_formula_mismatch=args.skip_formula_mismatch,
            verify_charge=not args.no_verify_charge,
            skip_charge_mismatch=args.skip_charge_mismatch,
            required_method=args.required_method,
            required_basis=args.required_basis,
            tasks=args.tasks,
            charge_method=args.charge_method,
            multiwfn_exe=args.multiwfn_exe,
            include_unmapped_e=args.include_unmapped_e,
            filename_pattern=args.filename_pattern,
            coord_tol_ang=args.coord_tol,
            workers=args.workers,
            skip_existing=not args.no_skip_existing,
            timeout_sec=args.timeout,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
