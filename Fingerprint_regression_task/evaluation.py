"""
evaluation.py
-------------
10-fold cross-validation evaluation:
  - final_evaluation        — base model evaluation
  - build_ensemble_models   — build ensemble models (Voting / Stacking)
  - evaluate_ensemble_models — ensemble model evaluation
"""

import numpy as np
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                               VotingRegressor, StackingRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import lightgbm as lgb

import config


# ── Model Factory ─────────────────────────────────────────────────────────────────

def _make_models(best_params: dict) -> dict:
    """Build dict of all base model factory functions from best hyperparameters."""
    return {
        'GBDT':         lambda: GradientBoostingRegressor(**best_params['GBDT']),
        'RandomForest': lambda: RandomForestRegressor(**best_params['RandomForest']),
        'XGBoost':      lambda: xgb.XGBRegressor(**best_params['XGBoost']),
        'LightGBM':     lambda: lgb.LGBMRegressor(**best_params['LightGBM']),
        'KNN':          lambda: KNeighborsRegressor(**best_params['KNN']),
        'SVR':          lambda: SVR(**best_params['SVR']),
        'DecisionTree': lambda: DecisionTreeRegressor(**best_params['DecisionTree']),
        'Ridge':        lambda: Ridge(**best_params['Ridge']),
        'Lasso':        lambda: Lasso(**best_params['Lasso']),
        'ElasticNet':   lambda: ElasticNet(**best_params['ElasticNet']),
    }


# ── Base Model Evaluation ──────────────────────────────────────────────────────────────

def final_evaluation(X: np.ndarray, y: np.ndarray, best_params: dict):
    """
    10-fold cross-validation evaluation for all base models.

    Returns:
        results        (dict): {model_name: {'r2':[], 'mae':[], 'mse':[], 'rmse':[]}}
        detailed_results (dict): {model_name: {'fold':[], 'y_true':[], 'y_pred':[]}}
        trained_models  (dict): {model_name: model}  <- model trained on the last fold
    """
    print("\nStarting 10-fold cross-validation for all models...")
    kf            = KFold(n_splits=config.EVAL_CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    models_config = _make_models(best_params)

    results          = {n: {'r2': [], 'mae': [], 'mse': [], 'rmse': []}
                        for n in models_config}
    detailed_results = {n: {'fold': [], 'y_true': [], 'y_pred': []}
                        for n in models_config}
    trained_models   = {}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\nProcessing Fold {fold+1}/{config.EVAL_CV_FOLDS}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        for model_name, model_func in models_config.items():
            model  = model_func()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            r2   = r2_score(y_val, y_pred)
            mae  = mean_absolute_error(y_val, y_pred)
            mse  = mean_squared_error(y_val, y_pred)
            rmse = np.sqrt(mse)

            results[model_name]['r2'].append(r2)
            results[model_name]['mae'].append(mae)
            results[model_name]['mse'].append(mse)
            results[model_name]['rmse'].append(rmse)

            detailed_results[model_name]['fold'].extend([fold + 1] * len(y_val))
            detailed_results[model_name]['y_true'].extend(y_val.tolist())
            detailed_results[model_name]['y_pred'].extend(y_pred.tolist())

            if fold == config.EVAL_CV_FOLDS - 1:
                trained_models[model_name] = model

    return results, detailed_results, trained_models


# ── Ensemble Model Construction ──────────────────────────────────────────────────────────────

def build_ensemble_models(best_params: dict, results: dict):
    """
    Select top TOP_N base models by R² to build four ensemble models.

    Returns:
        ensemble_models (dict): {ensemble_name: sklearn_model}
        top_models      (list): top TOP_N base model names
    """
    print("\n" + "=" * 80)
    print("Starting ensemble model construction...")
    print("=" * 80)

    sorted_models = sorted(results, key=lambda x: np.mean(results[x]['r2']),
                           reverse=True)
    top_models = sorted_models[:config.TOP_N_MODELS]

    print(f"\nSelecting top {config.TOP_N_MODELS}  models for ensembling:")
    for i, name in enumerate(top_models, 1):
        print(f"  {i}. {name} (R²={np.mean(results[name]['r2']):.4f})")

    models_factory = _make_models(best_params)
    estimators     = [(name, models_factory[name]()) for name in top_models]

    # Weights (based on R², normalized)
    weights = np.array([np.mean(results[m]['r2']) for m in top_models])
    weights = weights / weights.sum()

    ensemble_models = {
        'Voting_Mean': VotingRegressor(estimators=estimators, n_jobs=-1),
        'Voting_Weighted': VotingRegressor(estimators=estimators,
                                           weights=weights, n_jobs=-1),
        'Stacking_Ridge': StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0),
            cv=5, n_jobs=-1,
        ),
        'Stacking_XGB': StackingRegressor(
            estimators=estimators,
            final_estimator=xgb.XGBRegressor(n_estimators=100, max_depth=3,
                                              learning_rate=0.1,
                                              random_state=config.RANDOM_STATE),
            cv=5, n_jobs=-1,
        ),
    }

    print(f"\nSuccessfully built {len(ensemble_models)}  ensemble models")
    return ensemble_models, top_models


# ── Ensemble Model Evaluation ──────────────────────────────────────────────────────────────

def evaluate_ensemble_models(X: np.ndarray, y: np.ndarray,
                              ensemble_models: dict,
                              detailed_results: dict,
                              trained_models: dict):
    """
    10-fold CV evaluation for ensemble models; results written to detailed_results and trained_models.

    Returns:
        ensemble_results (dict): {ensemble_name: {'r2':[], 'mae':[], 'mse':[], 'rmse':[]}}
    """
    print("\n" + "=" * 80)
    print("Starting ensemble model evaluation...")
    print("=" * 80)

    kf = KFold(n_splits=config.EVAL_CV_FOLDS, shuffle=True,
               random_state=config.RANDOM_STATE)

    ensemble_results = {name: {'r2': [], 'mae': [], 'mse': [], 'rmse': []}
                        for name in ensemble_models}
    for name in ensemble_models:
        detailed_results[name] = {'fold': [], 'y_true': [], 'y_pred': []}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\nProcessing Fold {fold+1}/{config.EVAL_CV_FOLDS}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        for name, model in ensemble_models.items():
            print(f"  Evaluating {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)

            r2   = r2_score(y_val, y_pred)
            mae  = mean_absolute_error(y_val, y_pred)
            mse  = mean_squared_error(y_val, y_pred)
            rmse = np.sqrt(mse)

            ensemble_results[name]['r2'].append(r2)
            ensemble_results[name]['mae'].append(mae)
            ensemble_results[name]['mse'].append(mse)
            ensemble_results[name]['rmse'].append(rmse)

            detailed_results[name]['fold'].extend([fold + 1] * len(y_val))
            detailed_results[name]['y_true'].extend(y_val.tolist())
            detailed_results[name]['y_pred'].extend(y_pred.tolist())

            if fold == config.EVAL_CV_FOLDS - 1:
                trained_models[name] = model

    return ensemble_results
