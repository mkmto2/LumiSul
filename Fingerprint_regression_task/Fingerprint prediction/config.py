"""
config.py
---------
Global configuration: file paths, Optuna search settings, cross-validation parameters.
Modify this file to adjust the entire pipeline; no need to change other modules.
"""

# ── Data ──────────────────────────────────────────────────────────────────────
CSV_FILE_PATH = "Documents/Ti.csv"   # Input CSV (contains 'p' column for SMILES and 'a' column for target values)
OUTPUT_DIR    = "combine"           # Root directory for all outputs

# ── Molecular Fingerprints ──────────────────────────────────────────────────────────────────
ECFP4_RADIUS = 2
ECFP4_NBITS  = 2048
TT_NBITS     = 2048   # Topological torsion fingerprint bits
# MACCS fixed at 167 bits, no configuration needed

# ── Hyperparameter Optimization ────────────────────────────────────────────────────────────────
N_TRIALS         = 120   # Number of Optuna trials per model
OPTUNA_CV_FOLDS  = 5     # Optuna inner-loop fast validation folds
RANDOM_STATE     = 42

# ── 10-Fold Cross-Validation ──────────────────────────────────────────────────────────────
EVAL_CV_FOLDS    = 10

# ── Ensemble Models ──────────────────────────────────────────────────────────────────
TOP_N_MODELS     = 4     # Select top N base models for ensembling

# ── SHAP Analysis ─────────────────────────────────────────────────────────────────
SHAP_SAMPLE_SIZE = 500   # Max sample size for SHAP analysis
