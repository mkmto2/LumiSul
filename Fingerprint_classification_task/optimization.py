"""
optimization.py
---------------
Optuna 超参数优化（分类版本）：
  - 优化指标: macro F1（可在 config.OPTUNA_SCORING 改为 accuracy 等）
  - 所有模型使用 StratifiedKFold，保持类别比例
  - direction='maximize'，直接最大化分类指标
  - Ridge / Lasso / ElasticNet 替换为对应分类器版本
    （LogisticRegression 含 L1/L2/ElasticNet 正则）
"""

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier,
                               RandomForestClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb
import optuna

import config

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── 公共辅助 ─────────────────────────────────────────────────────────────────

def _cv_score(model, X: np.ndarray, y: np.ndarray) -> float:
    """StratifiedKFold 交叉验证，返回 config.OPTUNA_SCORING 的均值。"""
    skf = StratifiedKFold(n_splits=config.OPTUNA_CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf,
                             scoring=config.OPTUNA_SCORING, n_jobs=-1)
    return float(scores.mean())


# ── 各模型目标函数 ────────────────────────────────────────────────────────────

def objective_gbdt(trial, X: np.ndarray, y: np.ndarray) -> float:
    """GradientBoostingClassifier 目标函数。"""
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
    return _cv_score(GradientBoostingClassifier(**params), X, y)


def objective_rf(trial, X: np.ndarray, y: np.ndarray) -> float:
    """RandomForestClassifier 目标函数。"""
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':         trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_categorical('max_features',
                                 ['sqrt', 'log2', None]),
        'random_state':      config.RANDOM_STATE,
        'n_jobs':            -1,
    }
    return _cv_score(RandomForestClassifier(**params), X, y)


def objective_xgboost(trial, X: np.ndarray, y: np.ndarray) -> float:
    """XGBClassifier 目标函数。"""
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 100, 1000),
        'max_depth':        trial.suggest_int('max_depth', 3, 10),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma':            trial.suggest_float('gamma', 0, 5),
        'reg_alpha':        trial.suggest_float('reg_alpha', 0, 1),
        'reg_lambda':       trial.suggest_float('reg_lambda', 0, 1),
        'use_label_encoder': False,
        'eval_metric':      'mlogloss',
        'random_state':     config.RANDOM_STATE,
        'n_jobs':           -1,
    }
    return _cv_score(xgb.XGBClassifier(**params), X, y)


def objective_lightgbm(trial, X: np.ndarray, y: np.ndarray) -> float:
    """LGBMClassifier 目标函数。"""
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
    return _cv_score(lgb.LGBMClassifier(**params), X, y)


def objective_knn(trial, X: np.ndarray, y: np.ndarray) -> float:
    """KNeighborsClassifier 目标函数。"""
    params = {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, 50),
        'weights':     trial.suggest_categorical('weights',
                           ['uniform', 'distance']),
        'metric':      trial.suggest_categorical('metric',
                           ['euclidean', 'manhattan', 'minkowski']),
        'algorithm':   trial.suggest_categorical('algorithm',
                           ['auto', 'ball_tree', 'kd_tree', 'brute']),
        'leaf_size':   trial.suggest_int('leaf_size', 20, 50),
        'n_jobs':      -1,
    }
    if params['metric'] == 'minkowski':
        params['p'] = trial.suggest_int('p', 1, 5)
    return _cv_score(KNeighborsClassifier(**params), X, y)


def objective_svc(trial, X: np.ndarray, y: np.ndarray) -> float:
    """SVC 目标函数（probability=True 以支持 predict_proba）。"""
    kernel = trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid'])
    params = {
        'C':           trial.suggest_float('C', 0.1, 100, log=True),
        'kernel':      kernel,
        'gamma':       trial.suggest_categorical('gamma', ['scale', 'auto']),
        'max_iter':    2000,
        'probability': True,    # 分类版需要开启概率输出
        'random_state': config.RANDOM_STATE,
    }
    if kernel == 'poly':
        params['degree'] = trial.suggest_int('degree', 2, 5)
    return _cv_score(SVC(**params), X, y)


def objective_dt(trial, X: np.ndarray, y: np.ndarray) -> float:
    """DecisionTreeClassifier 目标函数。"""
    params = {
        'max_depth':         trial.suggest_int('max_depth', 3, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_categorical('max_features',
                                 ['sqrt', 'log2', None]),
        'random_state':      config.RANDOM_STATE,
    }
    return _cv_score(DecisionTreeClassifier(**params), X, y)


def objective_lr_l2(trial, X: np.ndarray, y: np.ndarray) -> float:
    """LogisticRegression (L2 / Ridge) 目标函数。"""
    params = {
        'C':            trial.suggest_float('C', 0.01, 100, log=True),
        'solver':       trial.suggest_categorical('solver',
                            ['lbfgs', 'saga', 'newton-cg']),
        'penalty':      'l2',
        'max_iter':     2000,
        'random_state': config.RANDOM_STATE,
        'n_jobs':       -1,
    }
    return _cv_score(LogisticRegression(**params), X, y)


def objective_lr_l1(trial, X: np.ndarray, y: np.ndarray) -> float:
    """LogisticRegression (L1 / Lasso) 目标函数。"""
    params = {
        'C':            trial.suggest_float('C', 0.01, 100, log=True),
        'solver':       'saga',    # saga 支持 L1 多分类
        'penalty':      'l1',
        'max_iter':     2000,
        'random_state': config.RANDOM_STATE,
        'n_jobs':       -1,
    }
    return _cv_score(LogisticRegression(**params), X, y)


def objective_lr_en(trial, X: np.ndarray, y: np.ndarray) -> float:
    """LogisticRegression (ElasticNet) 目标函数。"""
    params = {
        'C':            trial.suggest_float('C', 0.01, 100, log=True),
        'l1_ratio':     trial.suggest_float('l1_ratio', 0.0, 1.0),
        'solver':       'saga',
        'penalty':      'elasticnet',
        'max_iter':     2000,
        'random_state': config.RANDOM_STATE,
        'n_jobs':       -1,
    }
    return _cv_score(LogisticRegression(**params), X, y)


# ── 统一优化入口 ──────────────────────────────────────────────────────────────

def optimize_hyperparameters(X: np.ndarray, y: np.ndarray,
                              n_trials: int = None) -> dict:
    """
    对所有分类模型逐一运行 Optuna 超参数搜索。
    direction='maximize'，优化 config.OPTUNA_SCORING（默认 f1_macro）。

    Returns:
        best_params (dict): {model_name: best_param_dict}
    """
    n_trials = n_trials or config.N_TRIALS

    objectives = {
        'GBDT':         objective_gbdt,
        'RandomForest': objective_rf,
        'XGBoost':      objective_xgboost,
        'LightGBM':     objective_lightgbm,
        'KNN':          objective_knn,
        'SVC':          objective_svc,
        'DecisionTree': objective_dt,
        'LR_L2':        objective_lr_l2,
        'LR_L1':        objective_lr_l1,
        'LR_ElasticNet': objective_lr_en,
    }

    best_params = {}
    for model_name, obj_fn in objectives.items():
        print(f"\n开始优化 {model_name} 超参数（优化目标: {config.OPTUNA_SCORING}）...")
        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda trial, fn=obj_fn: fn(trial, X, y),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params[model_name] = study.best_params
        print(f"{model_name} 最佳 {config.OPTUNA_SCORING}: {study.best_value:.4f}")
        print(f"{model_name} 最佳参数: {study.best_params}")

    return best_params
