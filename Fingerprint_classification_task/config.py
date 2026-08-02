config.py

# ── Data ──────────────────────────────────────────────────────────────────────
CSV_FILE_PATH = "'your mapping_csv"   # Input CSV 
OUTPUT_DIR    = "combine_cls"       # Root directory for all outputs

# ── Label Mode ────────────────────────────────────────────────────────────────
# 'auto'   : Read continuous target column (TARGET_COL), automatically quantile-binned into NUM_CLASSES classes (0-based)
# 'manual' : Read integer label column (LABEL_COL) directly, must be 0-based consecutive integers
LABEL_MODE  = 'manual'    # 'auto' | 'manual'
TARGET_COL  = 'a'         # auto mode: continuous value column name
LABEL_COL   = 'a'         # manual mode: existing integer label column name

# ── Classification Parameters ──────────────────────────────────────────────────
NUM_CLASSES = 2          # Bin count for auto mode; inferred from data in manual mode

# ── Molecular Fingerprints ─────────────────────────────────────────────────────
ECFP4_RADIUS = 2
ECFP4_NBITS  = 2048
TT_NBITS     = 2048      # Topological torsion fingerprint bit count
# MACCS keys fixed at 167 bits, no config needed

# ── Hyperparameter Optimization (Optuna) ──────────────────────────────────────
N_TRIALS        = 120    # Number of Optuna trials per model
OPTUNA_CV_FOLDS = 5      # Inner fast CV folds for Optuna (StratifiedKFold)
OPTUNA_SCORING  = 'f1_macro'   # Optuna optimization metric: 'f1_macro' | 'accuracy' | 'balanced_accuracy'
RANDOM_STATE    = 42

# ── 10-Fold Cross Validation ──────────────────────────────────────────────────
EVAL_CV_FOLDS   = 10     # Number of folds using StratifiedKFold to maintain class proportions

# ── Ensemble Models ────────────────────────────────────────────────────────────
TOP_N_MODELS    = 4      # Select top N base models for ensemble (sorted by F1 macro)

# ── SHAP Analysis ─────────────────────────────────────────────────────────────
SHAP_SAMPLE_SIZE = 500   # Upper limit on sample size used for SHAP analysis

# ── Prediction ────────────────────────────────────────────────────────────────
# SMILES column name in input CSV
SMILES_COL           = 'p'
# Predicted class column name in output CSV
PRED_CLASS_COL       = 'predicted_class'
# Probability column prefix in output CSV (e.g., prob_class_0, prob_class_1, ...)
PROB_COL_PREFIX      = 'prob_class_'