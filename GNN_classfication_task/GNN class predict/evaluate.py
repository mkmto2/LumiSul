"""
evaluate.py
-----------
结果整理、性能指标计算与输出保存。

公开函数：
  - build_result_df(prefixes, pred_cls, mean_probs, pred_agreement,
                    num_classes, mode)
      将预测结果整理为 DataFrame（Title / Predicted_Class / Confidence /
      Prob_Class_* / Fold_Agreement）。

  - compute_metrics(result_df, molecule_list, pred_cls,
                    num_classes, has_targets)
      当有真实标签时，计算并打印 Accuracy / F1-macro / F1-weighted /
      Precision / Recall / 混淆矩阵 / 分类报告，并将混淆矩阵写入 CSV。
      同时在 result_df 中追加 True_Class / Correct 列。

  - save_results(result_df, output_csv)
      保存预测 CSV 并打印前 10 行预览。
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score,
                              confusion_matrix, classification_report)


def build_result_df(prefixes: list,
                    pred_cls: np.ndarray,
                    mean_probs: np.ndarray,
                    pred_agreement: np.ndarray,
                    num_classes: int,
                    mode: str) -> pd.DataFrame:
    """
    将推理结果整理为 DataFrame。

    Columns
    -------
    Title             : 分子前缀（与节点文件名对应）
    Predicted_Class   : 预测类别（0-based 整型）
    Confidence        : 最高类别概率（置信度）
    Prob_Class_{c}    : 每类别的 softmax 概率
    Fold_Agreement    : 折间预测一致率（仅 ensemble 模式）
    """
    df = pd.DataFrame({'Title': prefixes})
    df['Predicted_Class'] = pred_cls
    df['Confidence']      = mean_probs.max(axis=1).round(4)

    for c in range(num_classes):
        df[f'Prob_Class_{c}'] = mean_probs[:, c].round(4)

    if mode == 'ensemble':
        df['Fold_Agreement'] = pred_agreement.round(4)

    return df


def compute_metrics(result_df: pd.DataFrame,
                    molecule_list: list,
                    pred_cls: np.ndarray,
                    num_classes: int,
                    has_targets: bool,
                    output_csv: str) -> pd.DataFrame:
    """
    若有真实标签，计算并打印分类评估指标，同时：
      - 在 result_df 中追加 True_Class / Correct 列
      - 保存混淆矩阵 CSV（output_csv 同名，后缀替换为 _confusion_matrix.csv）

    若无真实标签，跳过计算并提示。

    Returns
    -------
    result_df : 追加了 True_Class / Correct 列后的 DataFrame（无标签时原样返回）
    """
    if not has_targets:
        return result_df

    true_labels = np.array([m['target'] for m in molecule_list], dtype=int)
    result_df   = result_df.copy()
    result_df['True_Class'] = true_labels
    result_df['Correct']    = (pred_cls == true_labels).astype(int)

    acc    = accuracy_score(true_labels, pred_cls)
    f1_mac = f1_score(true_labels, pred_cls, average='macro',    zero_division=0)
    f1_wtd = f1_score(true_labels, pred_cls, average='weighted', zero_division=0)
    prec   = precision_score(true_labels, pred_cls, average='weighted', zero_division=0)
    rec    = recall_score(true_labels, pred_cls,    average='weighted', zero_division=0)
    cm     = confusion_matrix(true_labels, pred_cls)
    report = classification_report(true_labels, pred_cls, zero_division=0)

    print("\n=== 预测性能指标 ===")
    print(f"Accuracy       : {acc:.4f}")
    print(f"F1-macro       : {f1_mac:.4f}")
    print(f"F1-weighted    : {f1_wtd:.4f}")
    print(f"Precision-wtd  : {prec:.4f}")
    print(f"Recall-wtd     : {rec:.4f}")
    print(f"\n混淆矩阵:\n{cm}")
    print(f"\n分类报告:\n{report}")

    # 保存混淆矩阵 CSV
    cm_path = output_csv.replace('.csv', '_confusion_matrix.csv')
    pd.DataFrame(
        cm,
        index   = [f'True_{i}'  for i in range(num_classes)],
        columns = [f'Pred_{i}'  for i in range(num_classes)],
    ).to_csv(cm_path)
    print(f"混淆矩阵已保存: {cm_path}")

    return result_df


def save_results(result_df: pd.DataFrame, output_csv: str):
    """保存预测结果 CSV 并打印前 10 行预览。"""
    result_df.to_csv(output_csv, index=False)
    print(f"\n预测结果已保存: {output_csv}")
    print(result_df.head(10).to_string(index=False))
