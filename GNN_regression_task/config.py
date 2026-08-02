import torch


class Config:
    def __init__(self):
        # ── Data Paths ────────────────────────────────────────────
        self.data_dir    = 'your data_dir'   # Directory for feature files
        self.mapping_csv = 'your mapping_csv'  # Path to target values CSV file

        # ── Running Device ────────────────────────────────────────
        self.device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.random_state = 42

        # ── Cross Validation ──────────────────────────────────────
        self.n_folds         = 10
        self.cv_random_state = 42

        # ── Optuna Hyperparameter Search ──────────────────────────
        self.n_trials       = 100
        self.study_name     = "enhanced_gnn_cv_only_with_coords_optimization"
        self.optuna_timeout = 3600 * 6  

        # ── Training Control ──────────────────────────────────────
        self.patience   = 30
        self.max_epochs = 200

        # ── Data Preprocessing ────────────────────────────────────
        # [New] Master switch for outlier removal
        self.remove_outliers    = False    # True=Remove, False=Keep all original data
        self.outlier_method     = 'iqr'   # 'iqr' | 'zscore' | 'quantile'
        self.outlier_threshold  = 1.5
        self.scaler_type        = 'robust'  # 'standard' | 'robust' | 'quantile'

        # ── Loss Function ─────────────────────────────────────────
        self.loss_type   = 'huber'   # 'mse' | 'huber' | 'smooth_l1'
        self.huber_delta = 1.0

        # ── Spatial Coordinates ───────────────────────────────────
        self.use_spatial_coords = True
        self.normalize_coords   = True


config = Config()