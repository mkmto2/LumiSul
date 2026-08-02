# LumiSul
A machine learning framework for prediction and design of sulfite-responsive fluorescent probes.
This repository provides the framework developed in the paper 'Interpretable Machine Learning Decodes Structure-Performance Rules to Rational Design of Fluorescent Probes for Sulfite Detection in Food Matrices'. The paper is currently under submission.
This repository contains the machine learning framework developed for the rapid prediction and design of sulfite-responsive fluorescent probes.
The framework integrates molecular fingerprints, graph neural networks methods to predict probe optical properties and response behaviors.

## Project Structure

```
LumiSul/
├── Pre-treatment/                    # Molecular preprocessing pipeline
│   ├── config.py                     # Global configuration
│   ├── main.py                       # Pipeline entry point
│   ├── generate_xyz.py               # Step 1: 3D conformer generation
│   ├── extract_features.py           # Step 2: Feature extraction
│   ├── predict_cm5.py                # Step 3: CM5 atomic charge prediction
│   └── molecular generator.py        # Molecular structure generator
│
├── Fingerprint regression task/      # Fingerprint-based regression
│   ├── config.py                     # Global configuration
│   ├── main.py                       # Full pipeline entry point
│   ├── dataset.py                    # Data loading & fingerprint generation
│   ├── optimization.py               # Optuna hyperparameter optimization
│   ├── evaluation.py                 # 10-fold CV & ensemble models
│   ├── shap_analysis.py              # SHAP feature importance analysis
│   ├── plotting.py                   # Visualization suite
│   ├── saving.py                     # Results export
│   ├── predict.py                    # Prediction on new data
│   └── Fingerprint prediction/       # Standalone prediction module
│       ├── config.py
│       ├── main.py
│       ├── dataset.py
│       ├── optimization.py
│       ├── evaluation.py
│       ├── shap_analysis.py
│       ├── plotting.py
│       ├── saving.py
│       └── predict.py
│
├── Fingerprint classfication task/   # Fingerprint-based classification
│   ├── config.py
│   ├── main.py
│   ├── dataset.py
│   ├── optimization.py
│   ├── evaluation.py
│   ├── shap_analysis.py
│   ├── plotting.py
│   ├── saving.py
│   └── predict.py
│
├── GNN regression task/              # GNN-based regression (PyTorch Geometric)
│   ├── config.py                     # Global configuration
│   ├── main.py                       # Full pipeline entry point
│   ├── dataset.py                    # Molecular graph dataset loader
│   ├── model.py                      # EnhancedMolecularGNN architecture
│   ├── training.py                   # Training & evaluation utilities
│   ├── cross_validation.py           # 10-fold CV + Optuna optimization
│   ├── plotting.py                   # Visualization
│   ├── saving.py                     # Results export
│   └── predict.py                    # Inference on new molecules
│
├── GNN classfication task/           # GNN-based classification
│   ├── config.py
│   ├── main.py
│   ├── dataset.py
│   ├── models.py                     # GNN model architectures
│   ├── train_utils.py                # Training utilities
│   ├── optimization.py               # Optuna HPO
│   ├── visualization.py              # Visualization
│   ├── predict_classification.py     # Inference
│   └── GNN class predict/            # Standalone prediction module
│       ├── config.py
│       ├── main.py
│       ├── loader.py
│       ├── predictor.py
│       └── evaluate.py
│
└── molecular data/                   # Sample molecular data
```

## Features

- **Molecular Fingerprints**: ECFP4 (Morgan), MACCS keys, and Topological Torsion fingerprints
- **10 ML Models**: GBDT, RandomForest, XGBoost, LightGBM, KNN, SVR/SVC, DecisionTree, Ridge, Lasso, ElasticNet
- **Graph Neural Networks**: GCN, GAT, and MLP-based message passing with 3D spatial coordinates
- **Automated HPO**: Optuna-driven hyperparameter optimization for all models
- **10-Fold Cross-Validation**: Rigorous evaluation with stratified splits for classification
- **Ensemble Methods**: Voting and Stacking ensembles built from top-performing base models
- **Molecular Pre-treatment**: 3D conformer generation (xTB/MMFF), molecular feature extraction, CM5 charge prediction
- **Rich Visualization**: Box plots, ranking bar charts, scatter plots, ensemble vs. base model comparisons

## Module Details

### 1. Pre-treatment

A three-step molecular processing pipeline:

| Step | Module | Description |
|------|--------|-------------|
| 1 | `generate_xyz.py` | Generates 3D conformers from SMILES, optimizes with xTB (GFN2-xTB) or MMFF |
| 2 | `extract_features.py` | Extracts molecular descriptors and features from optimized structures |
| 3 | `predict_cm5.py` | Predicts CM5 atomic charges using a trained MLP model |

### 2. Fingerprint Regression Task

Full pipeline for molecular property regression:

1. **Data Loading** — Reads SMILES and target values from CSV
2. **Fingerprint Generation** — ECFP4 (2048-bit), MACCS (167-bit), Topological Torsion (2048-bit)
3. **Hyperparameter Optimization** — Optuna with 120 trials per model, 5-fold inner CV
4. **Base Model Evaluation** — 10-fold CV for all 10 models
5. **Ensemble Construction** — Voting & Stacking from top-N models
6. **SHAP Analysis** — Global & per-sample feature importance
7. **Visualization** — Box plots, ranking charts, scatter plots, ensemble comparisons

**Models**: GBDT, RandomForest, XGBoost, LightGBM, KNN, SVR, DecisionTree, Ridge, Lasso, ElasticNet

**Metrics**: R², MAE, MSE, RMSE

### 3. Fingerprint Classification Task

Similar to regression but adapted for classification:

- **Label Modes**: `auto` (quantile binning of continuous values) or `manual` (pre-labeled integer classes)
- **Evaluation**: StratifiedKFold with F1-macro, accuracy, and balanced accuracy
- **SHAP Analysis**: Class-specific feature importance

### 4. GNN Regression Task

Enhanced graph neural network for molecular property regression:

- **Model Architecture**: `EnhancedMolecularGNN` with configurable GNN layers (GCN/GAT/MLP message passing)
- **Spatial Coordinates**: Optional 3D (x, y, z) coordinates as node features with normalization
- **Custom Message Passing**: MLP-based message function with edge features
- **Global Pooling**: Configurable combination of mean/max/add pooling
- **Training**: Early stopping, configurable loss functions (MSE/Huber/SmoothL1)
- **Cross-Validation**: 10-fold CV with fold-independent scalers to prevent data leakage
- **HPO**: Optuna search over architecture, learning rate, dropout, weight decay, etc.
- **Outlier Removal**: Optional IQR/Z-score/quantile-based outlier filtering

### 5. GNN Classification Task

GNN pipeline for molecular classification:

- Same enhanced GNN backbone with classification head
- Loss functions: Cross-entropy or label smoothing
- Class weights for imbalanced datasets
- Stratified K-fold cross-validation
- Optional label binning from continuous values

## Configuration

Each task module has its own `config.py` with key parameters:

| Parameter | Description |
|-----------|-------------|
| `CSV_FILE_PATH` / `data_dir` | Input data path |
| `OUTPUT_DIR` | Results output directory |
| `N_TRIALS` / `n_trials` | Optuna optimization trials (100-120) |
| `EVAL_CV_FOLDS` / `n_folds` | Cross-validation folds (10) |
| `TOP_N_MODELS` | Top models for ensembling (regression only) |
| `RANDOM_STATE` | Random seed for reproducibility (42) |
| `SHAP_SAMPLE_SIZE` | Max samples for SHAP analysis (500) |

## Output

Each task generates organized outputs in the configured output directory:

- **CV Results**: Per-fold and summary metrics (CSV)
- **Hyperparameters**: Best parameters from Optuna (JSON)
- **Trained Models**: Serialized model files (`.pkl` for sklearn, `.pth` for PyTorch)
- **Predictions**: Per-sample predictions across all folds
- **SHAP Values**: Feature importance data
- **Visualizations**: Box plots, ranking charts, scatter plots, ensemble comparisons (PNG)



## MIT License

This project is released under the MIT License.
See LICENSE for details.
