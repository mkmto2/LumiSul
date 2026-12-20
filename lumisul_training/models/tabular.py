"""Leak-free scikit-learn / XGBoost / LightGBM / Tanimoto-Kernel model factories and Optuna spaces."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from lumisul_training.features.fingerprints import SafeMedianImputer, build_feature_preprocessor
from lumisul_training.metrics import forward_target_transform, inverse_target_transform
from lumisul_training.runtime import resolve_xgboost_device

SCALE_SENSITIVE_MODELS = frozenset(
    {
        "ridge",
        "lasso",
        "elasticnet",
        "svr",
        "knn",
        "mlp",
        "lr_l2",
        "lr_l1",
        "lr_elasticnet",
        "svc",
    }
)

TARGET_SCALED_REGRESSORS = frozenset(
    {
        "ridge",
        "lasso",
        "elasticnet",
        "krr_tanimoto",
        "svr_tanimoto",
        "svr",
        "mlp",
    }
)

TREE_MODEL_NAMES = frozenset({"dt", "rf", "et", "gbdt", "xgboost", "lightgbm", "catboost"})


def is_scale_sensitive(model_name: str) -> bool:
    return model_name in SCALE_SENSITIVE_MODELS


class PhysicsTargetTransformer(TransformerMixin, BaseEstimator):
    """Pickle- and clone-safe physical target transform (ev/log1p/sqrt) with optional StandardScaler."""

    def __init__(self, target_transform: str = "none", standardize: bool = False):
        self.target_transform = target_transform
        self.standardize = standardize

    def fit(self, y: np.ndarray, _unused=None):
        arr = np.asarray(y, dtype=np.float64)
        self._was_1d = arr.ndim == 1
        y_t = forward_target_transform(arr.reshape(-1), self.target_transform)
        if self.standardize:
            self._scaler = StandardScaler()
            self._scaler.fit(y_t.reshape(-1, 1))
        else:
            self._scaler = None
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        was_1d = arr.ndim == 1
        y_t = forward_target_transform(arr.reshape(-1), self.target_transform)
        if self._scaler is not None:
            y_t = self._scaler.transform(y_t.reshape(-1, 1)).reshape(-1)
        return y_t if was_1d else y_t.reshape(-1, 1)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        was_1d = arr.ndim == 1
        z_flat = arr.reshape(-1)
        if self._scaler is not None:
            z_flat = self._scaler.inverse_transform(z_flat.reshape(-1, 1)).reshape(-1)
        out = inverse_target_transform(z_flat, self.target_transform)
        return out if was_1d else out.reshape(-1, 1)


class _CompositeTanimotoKernelMixin:
    """Fold-local Mercer PSD composite kernel: Tanimoto on non-negative fingerprints + RBF on continuous descriptors."""

    def _fit_kernel_state(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        n_feat = arr.shape[1]
        cont_set = set(int(i) for i in (self.continuous_indices or []) if 0 <= int(i) < n_feat)
        cnt_set = set(int(i) for i in (self.count_indices or []) if 0 <= int(i) < n_feat) - cont_set
        self._cont_idx = sorted(cont_set)
        self._cnt_idx = sorted(cnt_set)
        self._bin_idx = [i for i in range(n_feat) if i not in cont_set and i not in cnt_set]

        self._fp_train = self._extract_fp_block(arr)
        self._fp_train_norm = np.sum(self._fp_train * self._fp_train, axis=1, keepdims=True)

        if self._cont_idx:
            self._cont_imputer = SafeMedianImputer(fill_value=0.0)
            cont_tr = self._cont_imputer.fit_transform(arr[:, self._cont_idx])
            self._cont_scaler = StandardScaler()
            self._cont_train = self._cont_scaler.fit_transform(cont_tr)
            self._cont_train = np.nan_to_num(self._cont_train, nan=0.0, posinf=0.0, neginf=0.0)
            self._cont_train_norm = np.sum(self._cont_train * self._cont_train, axis=1, keepdims=True)
        else:
            self._cont_imputer = None
            self._cont_scaler = None
            self._cont_train = None
            self._cont_train_norm = None

        return self._compute_kernel_against_train(arr)

    def _extract_fp_block(self, arr: np.ndarray) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self._cnt_idx:
            cnt = np.nan_to_num(arr[:, self._cnt_idx], nan=0.0, posinf=0.0, neginf=0.0)
            parts.append(np.log1p(np.maximum(cnt, 0.0)))
        if self._bin_idx:
            b = np.nan_to_num(arr[:, self._bin_idx], nan=0.0, posinf=0.0, neginf=0.0)
            parts.append(np.maximum(b, 0.0))
        if not parts:
            return np.zeros((arr.shape[0], 0), dtype=np.float64)
        return np.hstack(parts)

    def _compute_kernel_against_train(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        fp_q = self._extract_fp_block(arr)
        has_fp = fp_q.shape[1] > 0

        if has_fp:
            dot = fp_q @ self._fp_train.T
            q_norm = np.sum(fp_q * fp_q, axis=1, keepdims=True)
            denom = q_norm + self._fp_train_norm.T - dot
            k_tan = np.where(denom > 1e-12, dot / np.maximum(denom, 1e-12), 0.0)
            k_tan = np.clip(k_tan, 0.0, 1.0)
        else:
            k_tan = None

        if self._cont_scaler is not None and self._cont_train is not None:
            raw_c = arr[:, self._cont_idx]
            cont_imp = getattr(self, "_cont_imputer", None)
            if cont_imp is not None:
                raw_c = cont_imp.transform(raw_c)
            else:
                raw_c = np.nan_to_num(raw_c, nan=0.0, posinf=0.0, neginf=0.0)
            q_c = self._cont_scaler.transform(raw_c)
            q_c = np.nan_to_num(q_c, nan=0.0, posinf=0.0, neginf=0.0)
            q_c_norm = np.sum(q_c * q_c, axis=1, keepdims=True)
            sq_dist = np.maximum(q_c_norm + self._cont_train_norm.T - 2.0 * (q_c @ self._cont_train.T), 0.0)
            gamma = (
                1.0 / float(max(1, q_c.shape[1]))
                if self.rbf_gamma is None
                else float(self.rbf_gamma)
            )
            k_rbf = np.exp(-gamma * sq_dist)
        else:
            k_rbf = None

        if k_tan is not None and k_rbf is not None:
            w = float(np.clip(self.cont_weight, 0.0, 1.0))
            return (1.0 - w) * k_tan + w * k_rbf
        if k_tan is not None:
            return k_tan
        if k_rbf is not None:
            return k_rbf
        return np.zeros((arr.shape[0], self._fp_train.shape[0]), dtype=np.float64)


class TanimotoKernelRidge(_CompositeTanimotoKernelMixin, RegressorMixin, BaseEstimator):
    """Classic QSAR Tanimoto (+ optional continuous RBF) Kernel Ridge Regressor."""

    def __init__(
        self,
        alpha: float = 0.1,
        cont_weight: float = 0.25,
        rbf_gamma: float | None = None,
        continuous_indices: tuple[int, ...] | list[int] | None = None,
        count_indices: tuple[int, ...] | list[int] | None = None,
    ):
        self.alpha = alpha
        self.cont_weight = cont_weight
        self.rbf_gamma = rbf_gamma
        self.continuous_indices = continuous_indices
        self.count_indices = count_indices

    def fit(self, X: np.ndarray, y: np.ndarray):
        K_train = self._fit_kernel_state(X)
        self.estimator_ = KernelRidge(alpha=float(self.alpha), kernel="precomputed")
        self.estimator_.fit(K_train, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_kernel_against_train(X)
        return np.asarray(self.estimator_.predict(K_test), dtype=np.float64)


class TanimotoSVR(_CompositeTanimotoKernelMixin, RegressorMixin, BaseEstimator):
    """Classic QSAR Tanimoto (+ optional continuous RBF) Support Vector Regressor."""

    def __init__(
        self,
        C: float = 5.0,
        epsilon: float = 0.05,
        cont_weight: float = 0.25,
        rbf_gamma: float | None = None,
        max_iter: int = 20000,
        continuous_indices: tuple[int, ...] | list[int] | None = None,
        count_indices: tuple[int, ...] | list[int] | None = None,
    ):
        self.C = C
        self.epsilon = epsilon
        self.cont_weight = cont_weight
        self.rbf_gamma = rbf_gamma
        self.max_iter = max_iter
        self.continuous_indices = continuous_indices
        self.count_indices = count_indices

    def fit(self, X: np.ndarray, y: np.ndarray):
        K_train = self._fit_kernel_state(X)
        self.estimator_ = SVR(
            C=float(self.C),
            epsilon=float(self.epsilon),
            kernel="precomputed",
            max_iter=int(self.max_iter),
        )
        self.estimator_.fit(K_train, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_kernel_against_train(X)
        return np.asarray(self.estimator_.predict(K_test), dtype=np.float64)


class TanimotoSVC(_CompositeTanimotoKernelMixin, ClassifierMixin, BaseEstimator):
    """Classic QSAR Tanimoto (+ optional continuous RBF) Support Vector Classifier."""

    def __init__(
        self,
        C: float = 5.0,
        class_weight: str | None = None,
        cont_weight: float = 0.25,
        rbf_gamma: float | None = None,
        max_iter: int = 20000,
        random_state: int = 42,
        continuous_indices: tuple[int, ...] | list[int] | None = None,
        count_indices: tuple[int, ...] | list[int] | None = None,
    ):
        self.C = C
        self.class_weight = class_weight
        self.cont_weight = cont_weight
        self.rbf_gamma = rbf_gamma
        self.max_iter = max_iter
        self.random_state = random_state
        self.continuous_indices = continuous_indices
        self.count_indices = count_indices

    def fit(self, X: np.ndarray, y: np.ndarray):
        K_train = self._fit_kernel_state(X)
        self.estimator_ = SVC(
            C=float(self.C),
            class_weight=self.class_weight,
            kernel="precomputed",
            probability=True,
            max_iter=int(self.max_iter),
            random_state=int(self.random_state),
        )
        self.estimator_.fit(K_train, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_kernel_against_train(X)
        return np.asarray(self.estimator_.predict(K_test), dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_kernel_against_train(X)
        return np.asarray(self.estimator_.predict_proba(K_test), dtype=np.float64)


def _make_logistic_regression(
    C: float,
    reg_type: str,
    l1_ratio: float,
    solver: str,
    seed: int,
    max_iter: int = 2000,
    class_weight: str | None = None,
) -> LogisticRegression:
    """Create LogisticRegression compatible with scikit-learn 1.8+ (penalty deprecated) and 1.5-1.7."""
    sig = inspect.signature(LogisticRegression.__init__)
    default_penalty = sig.parameters["penalty"].default if "penalty" in sig.parameters else None

    if default_penalty == "deprecated" or "penalty" not in sig.parameters:
        eff_l1_ratio = 0.0 if reg_type == "l2" else (1.0 if reg_type == "l1" else float(l1_ratio))
        eff_solver = "saga" if reg_type in ("l1", "elasticnet") else solver
        return LogisticRegression(
            C=float(C),
            l1_ratio=eff_l1_ratio,
            solver=eff_solver,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=seed,
        )

    kwargs: dict[str, Any] = {
        "C": float(C),
        "penalty": reg_type,
        "solver": "saga" if reg_type in ("l1", "elasticnet") else solver,
        "class_weight": class_weight,
        "max_iter": max_iter,
        "random_state": seed,
    }
    if reg_type == "elasticnet":
        kwargs["l1_ratio"] = float(l1_ratio)
    return LogisticRegression(**kwargs)


def suggest_tabular_params(
    trial,
    model_name: str,
    task: str,
    n_train: int,
    use_early_stopping: bool = False,
    has_continuous: bool = False,
) -> dict[str, Any]:
    """Sample hyperparameters for a given tabular/QSAR model family with sample-size safe bounds."""
    max_k = max(3, min(25, max(3, n_train // 3)))
    max_min_child = max(5, min(40, max(5, n_train // 4)))

    if task == "regression":
        if model_name == "ridge":
            return {
                "alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True),
            }
        if model_name == "lasso":
            return {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e1, log=True),
            }
        if model_name == "elasticnet":
            return {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e1, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
            }
        if model_name == "krr_tanimoto":
            p_krr: dict[str, Any] = {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e1, log=True),
            }
            if has_continuous:
                p_krr["cont_weight"] = trial.suggest_float("cont_weight", 0.05, 0.65)
                p_krr["rbf_gamma"] = trial.suggest_float("rbf_gamma", 1e-3, 1.0, log=True)
            return p_krr
        if model_name == "svr_tanimoto":
            p_tsvr: dict[str, Any] = {
                "C": trial.suggest_float("C", 1e-1, 2e2, log=True),
                "epsilon": trial.suggest_float("epsilon", 5e-3, 0.4, log=True),
            }
            if has_continuous:
                p_tsvr["cont_weight"] = trial.suggest_float("cont_weight", 0.05, 0.65)
                p_tsvr["rbf_gamma"] = trial.suggest_float("rbf_gamma", 1e-3, 1.0, log=True)
            return p_tsvr
        if model_name == "svr":
            kernel = trial.suggest_categorical("kernel", ["rbf", "poly"])
            params: dict[str, Any] = {
                "C": trial.suggest_float("C", 1e-1, 1e2, log=True),
                "kernel": kernel,
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
                "epsilon": trial.suggest_float("epsilon", 1e-2, 0.5, log=True),
            }
            if kernel == "poly":
                params["degree"] = trial.suggest_int("degree", 2, 4)
            return params
        if model_name == "knn":
            return {
                "n_neighbors": trial.suggest_int("n_neighbors", 2, max_k),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "metric": trial.suggest_categorical("metric", ["cosine", "manhattan", "euclidean"]),
            }
        if model_name == "dt":
            return {
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            }
        if model_name in ("rf", "et"):
            return {
                "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 28),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
            }
        if model_name == "gbdt":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 500, step=40),
                "max_depth": trial.suggest_int("max_depth", 2, 7),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            }
        if model_name == "xgboost":
            return {
                "n_estimators": (
                    1500
                    if use_early_stopping
                    else trial.suggest_int("n_estimators", 80, 600, step=40)
                ),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        if model_name == "lightgbm":
            return {
                "n_estimators": (
                    1500
                    if use_early_stopping
                    else trial.suggest_int("n_estimators", 80, 600, step=40)
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "num_leaves": trial.suggest_int("num_leaves", 7, 63),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 3, max_min_child),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        if model_name == "mlp":
            arch = trial.suggest_categorical("hidden_arch", ["128", "256_128", "128_64", "256_64"])
            return {
                "hidden_arch": arch,
                "alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 1e-2, log=True),
            }
        if model_name == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 150, 800, step=50),
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-1, 10.0, log=True),
            }
    else:
        if model_name == "lr_l2":
            return {
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "solver": trial.suggest_categorical("solver", ["lbfgs", "saga"]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "lr_l1":
            return {
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "lr_elasticnet":
            return {
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "svc_tanimoto":
            p_tsvc: dict[str, Any] = {
                "C": trial.suggest_float("C", 1e-1, 2e2, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
            if has_continuous:
                p_tsvc["cont_weight"] = trial.suggest_float("cont_weight", 0.05, 0.65)
                p_tsvc["rbf_gamma"] = trial.suggest_float("rbf_gamma", 1e-3, 1.0, log=True)
            return p_tsvc
        if model_name == "svc":
            kernel = trial.suggest_categorical("kernel", ["rbf", "poly"])
            params = {
                "C": trial.suggest_float("C", 1e-1, 1e2, log=True),
                "kernel": kernel,
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
            if kernel == "poly":
                params["degree"] = trial.suggest_int("degree", 2, 4)
            return params
        if model_name == "knn":
            return {
                "n_neighbors": trial.suggest_int("n_neighbors", 2, max_k),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "metric": trial.suggest_categorical("metric", ["cosine", "manhattan", "euclidean"]),
            }
        if model_name == "dt":
            return {
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name in ("rf", "et"):
            return {
                "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 28),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "gbdt":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 80, 500, step=40),
                "max_depth": trial.suggest_int("max_depth", 2, 7),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            }
        if model_name == "xgboost":
            return {
                "n_estimators": (
                    1500
                    if use_early_stopping
                    else trial.suggest_int("n_estimators", 80, 600, step=40)
                ),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        if model_name == "lightgbm":
            return {
                "n_estimators": (
                    1500
                    if use_early_stopping
                    else trial.suggest_int("n_estimators", 80, 600, step=40)
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "num_leaves": trial.suggest_int("num_leaves", 7, 63),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.25, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 3, max_min_child),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "mlp":
            arch = trial.suggest_categorical("hidden_arch", ["128", "256_128", "128_64", "256_64"])
            return {
                "hidden_arch": arch,
                "alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 1e-2, log=True),
            }
        if model_name == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 150, 800, step=50),
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-1, 10.0, log=True),
                "auto_class_weights": trial.suggest_categorical("auto_class_weights", ["None", "Balanced"]),
            }

    raise ValueError(f"Unsupported model '{model_name}' for task '{task}'.")


def _parse_hidden_arch(arch: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(arch).split("_") if x)


def _build_raw_estimator(
    model_name: str,
    task: str,
    params: dict[str, Any],
    seed: int,
    n_classes: int = 2,
    n_jobs: int = 1,
    device: str = "cuda",
    continuous_indices: list[int] | None = None,
    count_indices: list[int] | None = None,
    early_stopping_rounds: int | None = None,
    selection_metric: str | None = None,
    match_loss_to_metric: bool = True,
):
    p = dict(params)
    cont_tuple = tuple(continuous_indices) if continuous_indices else ()
    cnt_tuple = tuple(count_indices) if count_indices else ()
    use_mae_loss = bool(match_loss_to_metric and selection_metric == "mae")

    if task == "regression":
        if model_name == "ridge":
            return Ridge(**p, random_state=seed)
        if model_name == "lasso":
            return Lasso(**p, max_iter=5000, random_state=seed)
        if model_name == "elasticnet":
            return ElasticNet(**p, max_iter=5000, random_state=seed)
        if model_name == "krr_tanimoto":
            return TanimotoKernelRidge(
                **p,
                continuous_indices=cont_tuple,
                count_indices=cnt_tuple,
            )
        if model_name == "svr_tanimoto":
            return TanimotoSVR(
                **p,
                continuous_indices=cont_tuple,
                count_indices=cnt_tuple,
            )
        if model_name == "svr":
            return SVR(**p, max_iter=20000)
        if model_name == "knn":
            return KNeighborsRegressor(**p, n_jobs=n_jobs)
        if model_name == "dt":
            return DecisionTreeRegressor(**p, random_state=seed)
        if model_name == "rf":
            return RandomForestRegressor(**p, random_state=seed, n_jobs=n_jobs)
        if model_name == "et":
            return ExtraTreesRegressor(**p, random_state=seed, n_jobs=n_jobs)
        if model_name == "gbdt":
            gbdt_loss = "huber" if use_mae_loss else "squared_error"
            return GradientBoostingRegressor(**p, loss=gbdt_loss, random_state=seed)
        if model_name == "xgboost":
            import xgboost as xgb

            xgb_dev = resolve_xgboost_device(device)
            xgb_kwargs: dict[str, Any] = {
                **p,
                "device": xgb_dev,
                "tree_method": "hist",
                "objective": "reg:absoluteerror" if use_mae_loss else "reg:squarederror",
                "eval_metric": "mae" if use_mae_loss else "rmse",
                "random_state": seed,
                "n_jobs": n_jobs,
                "verbosity": 0,
            }
            if early_stopping_rounds and early_stopping_rounds > 0:
                xgb_kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
            return xgb.XGBRegressor(**xgb_kwargs)
        if model_name == "lightgbm":
            import lightgbm as lgb

            return lgb.LGBMRegressor(
                **p,
                objective="regression_l1" if use_mae_loss else "regression",
                metric="mae" if use_mae_loss else "rmse",
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=-1,
                force_col_wise=True,
                subsample_freq=1,
            )
        if model_name == "mlp":
            hidden = _parse_hidden_arch(p.pop("hidden_arch", "128_64"))
            return MLPRegressor(
                hidden_layer_sizes=hidden,
                **p,
                early_stopping=True,
                n_iter_no_change=20,
                max_iter=500,
                random_state=seed,
            )
        if model_name == "catboost":
            try:
                from catboost import CatBoostRegressor
            except ImportError as exc:
                raise ImportError(
                    "Model 'catboost' requires installing `catboost` (`pip install catboost`)."
                ) from exc
            return CatBoostRegressor(
                **p,
                loss_function="MAE" if use_mae_loss else "RMSE",
                random_seed=seed,
                thread_count=max(1, n_jobs) if n_jobs > 0 else -1,
                verbose=False,
            )
    else:
        if model_name == "lr_l2":
            return _make_logistic_regression(
                C=p["C"],
                reg_type="l2",
                l1_ratio=0.0,
                solver=p.get("solver", "lbfgs"),
                seed=seed,
                class_weight=p.get("class_weight"),
            )
        if model_name == "lr_l1":
            return _make_logistic_regression(
                C=p["C"],
                reg_type="l1",
                l1_ratio=1.0,
                solver="saga",
                seed=seed,
                class_weight=p.get("class_weight"),
            )
        if model_name == "lr_elasticnet":
            return _make_logistic_regression(
                C=p["C"],
                reg_type="elasticnet",
                l1_ratio=p["l1_ratio"],
                solver="saga",
                seed=seed,
                class_weight=p.get("class_weight"),
            )
        if model_name == "svc_tanimoto":
            return TanimotoSVC(
                **p,
                random_state=seed,
                continuous_indices=cont_tuple,
                count_indices=cnt_tuple,
            )
        if model_name == "svc":
            return SVC(**p, probability=True, max_iter=20000, random_state=seed)
        if model_name == "knn":
            return KNeighborsClassifier(**p, n_jobs=n_jobs)
        if model_name == "dt":
            return DecisionTreeClassifier(**p, random_state=seed)
        if model_name == "rf":
            return RandomForestClassifier(**p, random_state=seed, n_jobs=n_jobs)
        if model_name == "et":
            return ExtraTreesClassifier(**p, random_state=seed, n_jobs=n_jobs)
        if model_name == "gbdt":
            return GradientBoostingClassifier(**p, random_state=seed)
        if model_name == "xgboost":
            import xgboost as xgb

            eval_metric = "logloss" if n_classes <= 2 else "mlogloss"
            xgb_dev = resolve_xgboost_device(device)
            xgb_kwargs = {
                **p,
                "device": xgb_dev,
                "tree_method": "hist",
                "eval_metric": eval_metric,
                "random_state": seed,
                "n_jobs": n_jobs,
                "verbosity": 0,
            }
            if early_stopping_rounds and early_stopping_rounds > 0:
                xgb_kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
            return xgb.XGBClassifier(**xgb_kwargs)
        if model_name == "lightgbm":
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                **p,
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=-1,
                force_col_wise=True,
                subsample_freq=1,
            )
        if model_name == "mlp":
            hidden = _parse_hidden_arch(p.pop("hidden_arch", "128_64"))
            return MLPClassifier(
                hidden_layer_sizes=hidden,
                **p,
                early_stopping=True,
                n_iter_no_change=20,
                max_iter=500,
                random_state=seed,
            )
        if model_name == "catboost":
            try:
                from catboost import CatBoostClassifier
            except ImportError as exc:
                raise ImportError(
                    "Model 'catboost' requires installing `catboost` (`pip install catboost`)."
                ) from exc
            return CatBoostClassifier(
                **p,
                random_seed=seed,
                thread_count=max(1, n_jobs) if n_jobs > 0 else -1,
                verbose=False,
            )

    raise ValueError(f"Unsupported model '{model_name}' for task '{task}'.")


def build_tabular_pipeline(
    model_name: str,
    task: str,
    params: dict[str, Any],
    n_features: int,
    continuous_indices: list[int],
    seed: int,
    n_classes: int = 2,
    scale_target_for_linear: bool = True,
    n_jobs: int = 1,
    device: str = "cuda",
    count_indices: list[int] | None = None,
    early_stopping_rounds: int | None = None,
    target_transform: str = "none",
    selection_metric: str | None = None,
    match_loss_to_metric: bool = True,
):
    """Construct a fully self-contained, leak-free Pipeline (with optional physical target transform & scaler)."""
    preprocessor = build_feature_preprocessor(
        n_features=n_features,
        continuous_indices=continuous_indices,
        needs_scaling=is_scale_sensitive(model_name),
        count_indices=count_indices,
    )
    estimator = _build_raw_estimator(
        model_name=model_name,
        task=task,
        params=params,
        seed=seed,
        n_classes=n_classes,
        n_jobs=n_jobs,
        device=device,
        continuous_indices=continuous_indices,
        count_indices=count_indices,
        early_stopping_rounds=early_stopping_rounds,
        selection_metric=selection_metric,
        match_loss_to_metric=match_loss_to_metric,
    )
    pipe = Pipeline([("preprocess", preprocessor), ("estimator", estimator)])

    if task == "regression":
        std_target = bool(scale_target_for_linear and model_name in TARGET_SCALED_REGRESSORS)
        t_key = (target_transform or "none").lower()
        if std_target or t_key != "none":
            return TransformedTargetRegressor(
                regressor=pipe,
                transformer=PhysicsTargetTransformer(
                    target_transform=t_key,
                    standardize=std_target,
                ),
            )
    return pipe
