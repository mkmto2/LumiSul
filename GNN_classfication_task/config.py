import torch

class Config:
    def __init__(self):
        # ---------- Paths ----------
        self.data_dir    = 'your data_dir'   # Directory for feature files
        self.mapping_csv = 'your mapping_csv'  # Path to target values CSV file
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # ---------- Reproducibility / CV ----------
        self.random_state    = 42
        self.n_folds         = 10
        self.cv_random_state = 42

        # ---------- Optuna ----------
        self.n_trials       = 100
        self.study_name     = "enhanced_gnn_cls_cv_with_coords_optimization"
        self.optuna_timeout = 3600 * 6          # 6 hours timeout

        # ---------- Training ----------
        self.patience   = 30
        self.max_epochs = 200

        # ---------- Classification Specific ----------
        self.n_classes         = 2       # Determined by the number of bins if use_label_bins=True
        self.use_label_bins    = False   # True: Bin continuous CSV values into equal frequencies; False: Read integer class labels directly
        self.use_class_weights = False   # Whether to use class weights for imbalanced datasets

        # Loss Function
        self.loss_type       = 'cross_entropy'  # 'cross_entropy' | 'label_smooth'
        self.label_smoothing = 0.1              # Smoothing coefficient for label_smooth

        # ---------- Feature Preprocessing ----------
        self.remove_outliers   = False  # Outliers are typically not removed in classification tasks
        self.outlier_method    = 'iqr'
        self.outlier_threshold = 1.5
        self.scaler_type       = 'robust'  # Used only for node/edge feature normalization

        # ---------- Spatial Coordinates ----------
        self.use_spatial_coords = True
        self.normalize_coords   = True


# Singleton configuration instance shared across modules
config = Config()