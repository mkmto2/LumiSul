"""
evaluation.py
-------------
十折分层交叉验证评估（分类版本）：
  - final_evaluation_cls        — 基础分类模型评估
  - build_ensemble_models_cls   — 构建集成分类模型（VotingClassifier / StackingClassifier）
  - evaluate_ensemble_models_cls — 集成模型评估

评估指标：Accuracy、F1 macro、Precision macro、Recall macro、混淆矩阵
排序基准：F1 macro（替换回归版的 R²）
"""

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier,
                               RandomForestClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score, confusion_matrix)
import xgboost as xgb
import lightgbm as lgb

import config


# ── 模型工厂 ─────────────────────────────────────────────────────────────────

def _make_models(best_params: dict) -> dict:
    """根据最佳超参数构建所有基础分类模型工厂函数字典。"""
    def _lr_params(raw: dict, penalty: str) -> dict:
        """从 Optuna 结果中提取 LogisticRegression 所需参数，过滤无关键。"""
        keep = {'C', 'l1_ratio', 'solver', 'penalty', 'max_iter',
                'random_state', 'n_jobs'}
        p = {k: v for k, v in raw.items() if k in keep}
        p['penalty']      = penalty
        p['max_iter']     = p.get('max_iter', 2000)
        p['random_state'] = config.RANDOM_STATE
        p['n_jobs']       = -1
        return p

    return {
        'GBDT':         lambda: GradientBoostingClassifier(**best_params['GBDT']),
        'RandomForest': lambda: RandomForestClassifier(**best_params['RandomForest']),
        'XGBoost':      lambda: xgb.XGBClassifier(
                            **{k: v for k, v in best_params['XGBoost'].items()
                               if k not in ('use_label_encoder', 'eval_metric')},
                            use_label_encoder=False, eval_metric='mlogloss',
                            random_state=config.RANDOM_STATE, n_jobs=-1),
        'LightGBM':     lambda: lgb.LGBMClassifier(**best_params['LightGBM']),
        'KNN':          lambda: KNeighborsClassifier(**best_params['KNN']),
        'SVC':          lambda: SVC(**best_params['SVC'],
                                    probability=True,
                                    random_state=config.RANDOM_STATE),
        'DecisionTree': lambda: DecisionTreeClassifier(**best_params['DecisionTree']),
        'LR_L2':        lambda: LogisticRegression(
                            **_lr_params(best_params['LR_L2'], 'l2')),
        'LR_L1':        lambda: LogisticRegression(
                            **_lr_params(best_params['LR_L1'], 'l1'), solver='saga'),
        'LR_ElasticNet': lambda: LogisticRegression(
                             **_lr_params(best_params['LR_ElasticNet'], 'elasticnet'),
                             solver='saga'),
    }


def _cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算分类评估指标，返回字典。"""
    return {
        'accuracy':  accuracy_score(y_true, y_pred),
        'f1':        f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall':    recall_score(y_true, y_pred, average='macro', zero_division=0),
    }


# ── 基础模型评估 ──────────────────────────────────────────────────────────────

def final_evaluation_cls(X: np.ndarray, y: np.ndarray,
                          best_params: dict, num_classes: int):
    """
    所有基础分类模型十折分层交叉验证评估。

    Returns:
        results          (dict): {model_name: {'accuracy':[], 'f1':[], 'precision':[], 'recall':[]}}
        detailed_results (dict): {model_name: {'fold':[], 'y_true':[], 'y_pred':[]}}
        trained_models   (dict): {model_name: model}  ← 最后一折训练的模型
    """
    print("\n开始所有分类模型的十折分层交叉验证...")
    skf           = StratifiedKFold(n_splits=config.EVAL_CV_FOLDS, shuffle=True,
                                    random_state=config.RANDOM_STATE)
    models_config = _make_models(best_params)

    results = {n: {'accuracy': [], 'f1': [], 'precision': [], 'recall': []}
               for n in models_config}
    detailed_results = {n: {'fold': [], 'y_true': [], 'y_pred': []}
                        for n in models_config}
    trained_models = {}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n处理 Fold {fold+1}/{config.EVAL_CV_FOLDS}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        for model_name, model_func in models_config.items():
            try:
                model  = model_func()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                m = _cls_metrics(y_val, y_pred)
                for k, v in m.items():
                    results[model_name][k].append(v)

                detailed_results[model_name]['fold'].extend([fold + 1] * len(y_val))
                detailed_results[model_name]['y_true'].extend(y_val.tolist())
                detailed_results[model_name]['y_pred'].extend(y_pred.tolist())

                if fold == config.EVAL_CV_FOLDS - 1:
                    trained_models[model_name] = model

            except Exception as e:
                print(f"  [{model_name}] Fold {fold+1} 出错: {e}")

    # 打印汇总
    print("\n=== 基础模型评估结果汇总 ===")
    sorted_mdls = sorted(results, key=lambda x: np.mean(results[x]['f1']),
                         reverse=True)
    for name in sorted_mdls:
        print(f"  {name:<15} "
              f"Acc={np.mean(results[name]['accuracy']):.4f}  "
              f"F1={np.mean(results[name]['f1']):.4f}  "
              f"Pre={np.mean(results[name]['precision']):.4f}  "
              f"Rec={np.mean(results[name]['recall']):.4f}")

    return results, detailed_results, trained_models


# ── 集成模型构建 ──────────────────────────────────────────────────────────────

def build_ensemble_models_cls(best_params: dict, results: dict,
                               num_classes: int):
    """
    选取 F1 macro 前 TOP_N 基础模型，构建四种集成分类器。

    Returns:
        ensemble_models (dict): {ensemble_name: sklearn_model}
        top_models      (list): 前 TOP_N 个基础模型名称
    """
    print("\n" + "=" * 80)
    print("开始构建集成分类模型...")
    print("=" * 80)

    sorted_models = sorted(results, key=lambda x: np.mean(results[x]['f1']),
                           reverse=True)
    top_models = sorted_models[:config.TOP_N_MODELS]

    print(f"\n选择 F1 macro 前 {config.TOP_N_MODELS} 个模型构建集成:")
    for i, name in enumerate(top_models, 1):
        print(f"  {i}. {name} (F1={np.mean(results[name]['f1']):.4f})")

    models_factory = _make_models(best_params)
    estimators     = [(name, models_factory[name]()) for name in top_models]

    # 权重（基于 F1 macro，归一化）
    f1_scores = np.array([np.mean(results[m]['f1']) for m in top_models])
    weights   = f1_scores / f1_scores.sum()

    # 元学习器
    meta_lr  = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE,
                                  n_jobs=-1)
    meta_xgb = xgb.XGBClassifier(n_estimators=100, max_depth=3,
                                   learning_rate=0.1,
                                   use_label_encoder=False,
                                   eval_metric='mlogloss',
                                   random_state=config.RANDOM_STATE,
                                   n_jobs=-1)

    ensemble_models = {
        # VotingClassifier: soft 投票（需要所有基学习器支持 predict_proba）
        'Voting_Soft':     VotingClassifier(estimators=estimators,
                                            voting='soft', n_jobs=-1),
        # VotingClassifier: hard 投票（多数票）
        'Voting_Hard':     VotingClassifier(estimators=estimators,
                                            voting='hard', n_jobs=-1),
        # StackingClassifier: LogisticRegression 元学习器
        'Stacking_LR':     StackingClassifier(estimators=estimators,
                                               final_estimator=meta_lr,
                                               cv=5, n_jobs=-1),
        # StackingClassifier: XGBoost 元学习器
        'Stacking_XGB':    StackingClassifier(estimators=estimators,
                                               final_estimator=meta_xgb,
                                               cv=5, n_jobs=-1),
    }

    print(f"\n成功构建 {len(ensemble_models)} 个集成分类模型")
    return ensemble_models, top_models


# ── 集成模型评估 ──────────────────────────────────────────────────────────────

def evaluate_ensemble_models_cls(X: np.ndarray, y: np.ndarray,
                                  ensemble_models: dict,
                                  detailed_results: dict,
                                  trained_models: dict):
    """
    十折分层交叉验证评估集成分类模型。
    结果同步写入 detailed_results 和 trained_models（就地修改）。

    Returns:
        ensemble_results (dict): {ensemble_name: {'accuracy':[], 'f1':[], ...}}
    """
    print("\n" + "=" * 80)
    print("开始评估集成分类模型...")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=config.EVAL_CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)

    ensemble_results = {name: {'accuracy': [], 'f1': [], 'precision': [], 'recall': []}
                        for name in ensemble_models}
    for name in ensemble_models:
        detailed_results[name] = {'fold': [], 'y_true': [], 'y_pred': []}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n处理 Fold {fold+1}/{config.EVAL_CV_FOLDS}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        for name, model in ensemble_models.items():
            print(f"  评估 {name}...")
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                m = _cls_metrics(y_val, y_pred)
                for k, v in m.items():
                    ensemble_results[name][k].append(v)

                detailed_results[name]['fold'].extend([fold + 1] * len(y_val))
                detailed_results[name]['y_true'].extend(y_val.tolist())
                detailed_results[name]['y_pred'].extend(y_pred.tolist())

                if fold == config.EVAL_CV_FOLDS - 1:
                    trained_models[name] = model

            except Exception as e:
                print(f"  [{name}] Fold {fold+1} 出错: {e}")

    # 打印汇总
    print("\n=== 集成模型评估结果汇总 ===")
    for name in ensemble_results:
        print(f"  {name:<20} "
              f"Acc={np.mean(ensemble_results[name]['accuracy']):.4f}  "
              f"F1={np.mean(ensemble_results[name]['f1']):.4f}  "
              f"Pre={np.mean(ensemble_results[name]['precision']):.4f}  "
              f"Rec={np.mean(ensemble_results[name]['recall']):.4f}")

    return ensemble_results
