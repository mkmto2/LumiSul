"""
saving.py
---------
模型与结果持久化（分类版本）：
  - save_trained_models      — 保存 scaler + 所有模型 .pkl
  - export_results_to_folder — 导出 CSV / JSON / TXT 报告
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix

import config


# ── 模型持久化 ────────────────────────────────────────────────────────────────

def save_trained_models(trained_models: dict,
                         ensemble_models: dict,
                         top_models: list,
                         scaler,
                         num_classes: int,
                         X_combined_shape: tuple,
                         X_scaled_shape: tuple,
                         output_dir: str = None):
    """保存 StandardScaler 和所有训练好的分类模型（基础 + 集成）。"""
    out_root   = output_dir or config.OUTPUT_DIR
    models_dir = os.path.join(out_root, "trained_models")
    os.makedirs(models_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("开始保存训练好的分类模型...")
    print("=" * 80)

    # 保存预处理器
    joblib.dump({'scaler': scaler},
                os.path.join(models_dir, 'preprocessors.pkl'))
    print("已保存: preprocessors.pkl（含 scaler）")

    # 保存各模型
    for model_name, model in trained_models.items():
        try:
            model_type = "ensemble" if model_name in ensemble_models else "base"
            filename   = f"{model_name}_{model_type}_model.pkl"
            joblib.dump(model, os.path.join(models_dir, filename))
            print(f"已保存: {filename}")
        except Exception as e:
            print(f"保存 {model_name} 失败: {e}")

    # 元数据 JSON
    base_names     = [n for n in trained_models if n not in ensemble_models]
    ensemble_names = list(ensemble_models.keys())
    model_info = {
        "task":                   "classification",
        "label_mode":             config.LABEL_MODE,
        "num_classes":            num_classes,
        "optuna_scoring":         config.OPTUNA_SCORING,
        "description":            "训练好的分类模型库（无 PCA 降维，无 MLP）",
        "creation_date":          datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "preprocessors":          {"scaler": "StandardScaler — 用于特征标准化"},
        "base_models":            base_names,
        "ensemble_models":        ensemble_names,
        "top_performing_models":  top_models,
        "usage": {
            "1_load_preprocessors": "preprocessors = joblib.load('preprocessors.pkl')",
            "2_load_model":         "model = joblib.load('model_name.pkl')",
            "3_preprocess_data":    "X_scaled = preprocessors['scaler'].transform(X)",
            "4_predict":            "y_pred = model.predict(X_processed)",
            "5_predict_proba":      "proba = model.predict_proba(X_processed)  # 部分模型支持",
        },
        "input_features": {
            "ecfp4_bits":                   config.ECFP4_NBITS,
            "topological_torsion_bits":     config.TT_NBITS,
            "maccs_bits":                   167,
            "total_features_after_scaling": X_scaled_shape[1],
            "final_features":               X_combined_shape[1],
        },
    }
    with open(os.path.join(models_dir, 'models_info.json'), 'w',
              encoding='utf-8') as f:
        json.dump(model_info, f, indent=4, ensure_ascii=False)
    print("已保存: models_info.json")

    # 使用示例脚本
    example_script = '''\
# 分类模型加载和使用示例（无 PCA 版本，无 MLP）
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect, GetMACCSKeysFingerprint
from rdkit.Chem.AtomPairs import Torsions

preprocessors = joblib.load('trained_models/preprocessors.pkl')
scaler = preprocessors['scaler']
model  = joblib.load('trained_models/XGBoost_base_model.pkl')

def process_new_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    ecfp4 = np.array(GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
    tt    = np.zeros(2048)
    for i, val in enumerate(
            Torsions.GetTopologicalTorsionFingerprintAsIntVect(mol)
            .GetNonzeroElements().items()):
        if i < 2048:
            tt[i] = val[1]
    maccs = np.array(GetMACCSKeysFingerprint(mol))
    return np.hstack([ecfp4, tt]), maccs

def predict_molecule(smiles):
    fp, maccs = process_new_molecule(smiles)
    if fp is None:
        return None, None
    X      = np.hstack([scaler.transform(fp.reshape(1, -1)), maccs.reshape(1, -1)])
    label  = model.predict(X)[0]
    # 部分模型支持概率输出
    try:
        proba = model.predict_proba(X)[0]
    except AttributeError:
        proba = None
    return label, proba

if __name__ == "__main__":
    label, proba = predict_molecule("CCO")
    if label is not None:
        print(f"预测类别: {label}")
        if proba is not None:
            print(f"各类别概率: {proba}")
    else:
        print("分子处理失败")
'''
    with open(os.path.join(models_dir, 'model_usage_example.py'), 'w',
              encoding='utf-8') as f:
        f.write(example_script)
    print("已保存: model_usage_example.py")

    print(f"\n模型保存完成 → {models_dir}")
    print(f"  基础模型: {len(base_names)} 个 | "
          f"集成模型: {len(ensemble_names)} 个 | "
          f"合计: {len(base_names)+len(ensemble_names)} 个")


# ── 结果导出 ──────────────────────────────────────────────────────────────────

def export_results_to_folder(results: dict,
                              detailed_results: dict,
                              best_params: dict,
                              ensemble_models: dict,
                              ensemble_results: dict,
                              top_models: list,
                              y: np.ndarray,
                              num_classes: int,
                              X_maccs_shape: tuple,
                              X_combined_shape: tuple,
                              output_dir: str = None):
    """将所有分类结果导出到 output_dir。"""
    out_dir = output_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    all_results = {**results, **(ensemble_results or {})}

    # 1. 汇总统计 CSV（按 F1 macro 排序）
    summary_rows = []
    for model in all_results:
        summary_rows.append({
            'Model':          model,
            'Type':           'Ensemble' if model in ensemble_models else 'Base',
            'Mean_Accuracy':  np.mean(all_results[model]['accuracy']),
            'Std_Accuracy':   np.std(all_results[model]['accuracy']),
            'Mean_F1':        np.mean(all_results[model]['f1']),
            'Std_F1':         np.std(all_results[model]['f1']),
            'Mean_Precision': np.mean(all_results[model]['precision']),
            'Std_Precision':  np.std(all_results[model]['precision']),
            'Mean_Recall':    np.mean(all_results[model]['recall']),
            'Std_Recall':     np.std(all_results[model]['recall']),
        })
    (pd.DataFrame(summary_rows)
       .sort_values('Mean_F1', ascending=False)
       .to_csv(os.path.join(out_dir, 'all_models_performance_summary.csv'),
               index=False))
    print("已导出: all_models_performance_summary.csv")

    # 2. 每个模型的逐折结果 CSV
    for model in all_results:
        fold_rows = [
            {'Fold':      f + 1,
             'Accuracy':  all_results[model]['accuracy'][f],
             'F1':        all_results[model]['f1'][f],
             'Precision': all_results[model]['precision'][f],
             'Recall':    all_results[model]['recall'][f]}
            for f in range(len(all_results[model]['accuracy']))
        ]
        pd.DataFrame(fold_rows).to_csv(
            os.path.join(out_dir, f'{model}_10fold_results.csv'), index=False)
        print(f"已导出: {model}_10fold_results.csv")

    # 3. 详细预测结果 CSV（含混淆矩阵）
    for model in detailed_results:
        detail = detailed_results[model]
        if not detail['y_true']:
            continue
        y_true = np.array(detail['y_true'])
        y_pred = np.array(detail['y_pred'])

        pd.DataFrame({
            'Fold':       detail['fold'],
            'True_Label': y_true,
            'Pred_Label': y_pred,
            'Correct':    (y_true == y_pred).astype(int),
        }).to_csv(os.path.join(out_dir, f'{model}_detailed_predictions.csv'),
                  index=False)

        # 混淆矩阵 CSV
        cm = confusion_matrix(y_true, y_pred)
        class_labels = [f'Class_{i}' for i in range(num_classes)]
        pd.DataFrame(cm, index=class_labels, columns=class_labels).to_csv(
            os.path.join(out_dir, f'{model}_confusion_matrix.csv'))

        print(f"已导出: {model}_detailed_predictions.csv + confusion_matrix.csv")

    # 4. 最佳超参数 JSON
    with open(os.path.join(out_dir, 'all_models_best_hyperparameters.json'), 'w') as f:
        json.dump(best_params, f, indent=4)
    print("已导出: all_models_best_hyperparameters.json")

    # 5. 集成模型配置 JSON
    if ensemble_results:
        ensemble_info = {
            'top_models':              top_models,
            'ensemble_types':          list(ensemble_models.keys()),
            'base_model_f1_scores':    {m: float(np.mean(results[m]['f1']))
                                        for m in top_models},
            'ensemble_model_f1_scores': {m: float(np.mean(ensemble_results[m]['f1']))
                                         for m in ensemble_results},
        }
        with open(os.path.join(out_dir, 'ensemble_models_info.json'), 'w') as f:
            json.dump(ensemble_info, f, indent=4)
        print("已导出: ensemble_models_info.json")

    # 6. 数据集信息 JSON
    unique, counts = np.unique(y, return_counts=True)
    dataset_info = {
        'task':                         'classification',
        'label_mode':                   config.LABEL_MODE,
        'num_classes':                  num_classes,
        'total_samples':                int(len(y)),
        'class_distribution':           {int(cls): int(cnt)
                                         for cls, cnt in zip(unique, counts)},
        'ecfp4_dimensions':             config.ECFP4_NBITS,
        'topological_torsion_dimensions': config.TT_NBITS,
        'maccs_dimensions':             int(X_maccs_shape[1]),
        'total_feature_dimensions':     int(X_combined_shape[1]),
        'preprocessing':                'StandardScaler only (no PCA)',
        'models_excluded':              'MLP (Multi-Layer Perceptron)',
        'optuna_scoring':               config.OPTUNA_SCORING,
    }
    with open(os.path.join(out_dir, 'dataset_info.json'), 'w') as f:
        json.dump(dataset_info, f, indent=4)
    print("已导出: dataset_info.json")

    # 7. 综合报告 TXT
    sorted_models = sorted(all_results,
                           key=lambda x: np.mean(all_results[x]['f1']),
                           reverse=True)
    lines = [
        "=" * 80 + "\n",
        "分子指纹多模型分类比较报告（无 PCA 降维，无 MLP）\n",
        "=" * 80 + "\n\n",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n",
        "=" * 80 + "\n数据集信息\n" + "=" * 80 + "\n",
        f"任务类型: 分类（{num_classes} 类）\n",
        f"标签模式: {config.LABEL_MODE}\n",
        f"样本总数: {len(y)}\n",
        f"类别分布: {dict(zip(unique.tolist(), counts.tolist()))}\n",
        f"ECFP4 维度: {config.ECFP4_NBITS}\n",
        f"拓扑扭转指纹维度: {config.TT_NBITS}\n",
        f"MACCS 码维度: {X_maccs_shape[1]}\n",
        f"总特征维度: {X_combined_shape[1]}\n",
        f"Optuna 优化指标: {config.OPTUNA_SCORING}\n\n",
    ]

    if ensemble_results:
        lines += ["=" * 80 + "\n集成模型信息\n" + "=" * 80 + "\n",
                  f"基于 F1 macro 最优的前 {config.TOP_N_MODELS} 个模型构建集成:\n"]
        for i, m in enumerate(top_models, 1):
            lines.append(f"  {i}. {m} (F1={np.mean(results[m]['f1']):.4f})\n")
        lines.append("\n")

    lines += ["=" * 80 + "\n模型性能对比（按 F1 macro 排序）\n" + "=" * 80 + "\n\n"]
    for rank, model in enumerate(sorted_models, 1):
        mtype = "【集成模型】" if model in ensemble_models else "【基础模型】"
        lines += [
            f"[第 {rank} 名] {model} {mtype}\n",
            "-" * 80 + "\n",
            f"Accuracy : {np.mean(all_results[model]['accuracy']):.4f}"
            f" ± {np.std(all_results[model]['accuracy']):.4f}\n",
            f"F1 macro : {np.mean(all_results[model]['f1']):.4f}"
            f" ± {np.std(all_results[model]['f1']):.4f}\n",
            f"Precision: {np.mean(all_results[model]['precision']):.4f}"
            f" ± {np.std(all_results[model]['precision']):.4f}\n",
            f"Recall   : {np.mean(all_results[model]['recall']):.4f}"
            f" ± {np.std(all_results[model]['recall']):.4f}\n\n",
        ]

        # 追加整体分类报告（使用 detailed_results 的全部预测）
        if model in detailed_results and detailed_results[model]['y_true']:
            yt = np.array(detailed_results[model]['y_true'])
            yp = np.array(detailed_results[model]['y_pred'])
            try:
                report = classification_report(yt, yp, zero_division=0)
                lines += ["分类报告（全部折汇总）:\n", report, "\n"]
            except Exception:
                pass

    with open(os.path.join(out_dir, 'comprehensive_model_report.txt'), 'w',
              encoding='utf-8') as f:
        f.writelines(lines)
    print("已导出: comprehensive_model_report.txt")

    print(f"\n所有结果已成功导出到 '{out_dir}' 文件夹!")
