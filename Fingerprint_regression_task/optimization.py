"""
optimization.py
---------------
Optuna hyperparameter optimization: one independent objective function per model.

[Note] Evaluation metric changed to maximize R² (original code minimized -R²):
   - All objective_* functions directly return cv_scores.mean() (positive R²)
   - optimize_hyperparameters uses direction='maximize'
"""

import numpy as np
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb
import optuna

import config

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── Common Helpers ─────────────────────────────────────────────────────────────────

def _cv_r2(model, X, y) -> float:
    """5-fold cross-validation, returns mean R² (positive value, higher is better)."""
    kf = KFold(n_splits=config.OPTUNA_CV_FOLDS, shuffle=True,
               random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=kf, scoring='r2', n_jobs=-1)
    return float(scores.mean())   # <- directly returns R², no negation


# ── Model Objective Functions ────────────────────────────────────────────────────────────

def objective_gbdt(trial, X, y) -> float:
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':         trial.suggest_int('max_depth', 3, 10),
        'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
        'max_features':      trial.suggest_float('max_features', 0.6, 1.0),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'random_state':      config.RANDOM_STATE,
    }
    return _cv_r2(GradientBoostingRegressor(**params), X, y)


def objective_rf(trial, X, y) -> float:
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':         trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'random_state':      config.RANDOM_STATE,
        'n_jobs':            -1,
    }
    return _cv_r2(RandomForestRegressor(**params), X, y)


def objective_xgboost(trial, X, y) -> float:
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':         trial.suggest_int('max_depth', 3, 10),
        'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight':  trial.suggest_int('min_child_weight', 1, 10),
        'gamma':             trial.suggest_float('gamma', 0, 5),
        'reg_alpha':         trial.suggest_float('reg_alpha', 0, 1),
        'reg_lambda':        trial.suggest_float('reg_lambda', 0, 1),
        'random_state':      config.RANDOM_STATE,
        'n_jobs':            -1,
    }
    return _cv_r2(xgb.XGBRegressor(**params), X, y)


def objective_lightgbm(trial, X, y) -> float:
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':         trial.suggest_int('max_depth', 3, 10),
        'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.3),
        'num_leaves':        trial.suggest_int('num_leaves', 20, 150),
        'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'reg_alpha':         trial.suggest_float('reg_alpha', 0, 1),
        'reg_lambda':        trial.suggest_float('reg_lambda', 0, 1),
        'random_state':      config.RANDOM_STATE,
        'n_jobs':            -1,
        'verbose':           -1,
    }
    return _cv_r2(lgb.LGBMRegressor(**params), X, y)


def objective_knn(trial, X, y) -> float:
    params = {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, 50),
        'weights':     trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric':      trial.suggest_categorical('metric',
                           ['euclidean', 'manhattan', 'minkowski']),
        'algorithm':   trial.suggest_categorical('algorithm',
                           ['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size':   trial.suggest_int('leaf_size', 20, 50),
        'n_jobs':      -1,
    }
    if params['metric'] == 'minkowski':
        params['p'] = trial.suggest_int('p', 1, 5)
    return _cv_r2(KNeighborsRegressor(**params), X, y)


def objective_svr(trial, X, y) -> float:
    kernel = trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid'])
    params = {
        'C':        trial.suggest_float('C', 0.1, 100, log=True),
        'kernel':   kernel,
        'gamma':    trial.suggest_categorical('gamma', ['scale', 'auto']),
        'epsilon':  trial.suggest_float('epsilon', 0.01, 1.0),
        'max_iter': 1000,
    }
    if kernel == 'poly':
        params['degree'] = trial.suggest_int('degree', 2, 5)
    return _cv_r2(SVR(**params), X, y)


def objective_dt(trial, X, y) -> float:
    params = {
        'max_depth':         trial.suggest_int('max_depth', 3, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'random_state':      config.RANDOM_STATE,
    }
    return _cv_r2(DecisionTreeRegressor(**params), X, y)


def objective_ridge(trial, X, y) -> float:
    params = {
        'alpha':         trial.suggest_float('alpha', 0.01, 100, log=True),
        'solver':        trial.suggest_categorical('solver',
                             ['auto', 'svd', 'cholesky', 'lsqr', 'sag', 'saga']),
        'random_state':  config.RANDOM_STATE,
    }
    return _cv_r2(Ridge(**params), X, y)


def objective_lasso(trial, X, y) -> float:
    params = {
        'alpha':        trial.suggest_float('alpha', 0.01, 100, log=True),
        'selection':    trial.suggest_categorical('selection', ['cyclic', 'random']),
        'random_state': config.RANDOM_STATE,
        'max_iter':     2000,
    }
    return _cv_r2(Lasso(**params), X, y)


def objective_elasticnet(trial, X, y) -> float:
    params = {
        'alpha':        trial.suggest_float('alpha', 0.01, 100, log=True),
        'l1_ratio':     trial.suggest_float('l1_ratio', 0.0, 1.0),
        'selection':    trial.suggest_categorical('selection', ['cyclic', 'random']),
        'random_state': config.RANDOM_STATE,
        'max_iter':     2000,
    }
    return _cv_r2(ElasticNet(**params), X, y)


# ── Unified Optimization Entry Point ──────────────────────────────────────────────────────────────

def optimize_hyperparameters(X: np.ndarray, y: np.ndarray,
                              n_trials: int = None) -> dict:
    """
    Run Optuna hyperparameter search for each model one by one.
    [Note] direction='maximize', directly optimizes R² (non-negative R²).

    Returns:
        best_params (dict): {model_name: best_param_dict}
    """
    n_trials = n_trials or config.N_TRIALS

    # Objective function registry
    objectives = {
        'GBDT':         objective_gbdt,
        'RandomForest': objective_rf,
        'XGBoost':      objective_xgboost,
        'LightGBM':     objective_lightgbm,
        'KNN':          objective_knn,
        'SVR':          objective_svr,
        'DecisionTree': objective_dt,
        'Ridge':        objective_ridge,
        'Lasso':        objective_lasso,
        'ElasticNet':   objective_elasticnet,
    }

    best_params = {}
    for model_name, obj_fn in objectives.items():
        print(f"\nStarting hyperparameter optimization for {model_name} ...")
        study = optuna.create_study(direction='maximize')   # <- maximize R²
        study.optimize(
            lambda trial, fn=obj_fn: fn(trial, X, y),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params[model_name] = study.best_params
        print(f"{model_name} Best R²: {study.best_value:.4f}")   # <- directly print R²
        print(f"{model_name} Best parameters: {study.best_params}")

    return best_params
