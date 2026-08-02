"""
predict.py
----------
独立预测脚本：加载已训练模型，对新分子（SMILES）进行预测。

用法：
    python predict.py                          # 交互式输入 SMILES
    python predict.py --smiles CCO             # 单分子预测
    python predict.py --csv input.csv          # 批量预测（CSV 需含 'p' 列存放 SMILES）
    python predict.py --model XGBoost          # 指定模型（默认 XGBoost）

前提：需先运行 main.py 生成 trained_models/ 目录下的模型文件。
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect, GetMACCSKeysFingerprint
from rdkit.Chem.AtomPairs import Torsions

# ── 配置（与 config.py 保持一致） ──────────────────────────────────────────────
ECFP4_RADIUS = 2
ECFP4_NBITS  = 2048
TT_NBITS     = 2048
MODELS_DIR   = "combine/trained_models"


# ── 分子指纹生成 ───────────────────────────────────────────────────────────────

def smiles_to_mol(smiles: str):
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def get_ecfp4_fingerprint(mol) -> np.ndarray:
    if mol is None:
        return np.zeros(ECFP4_NBITS)
    return np.array(GetMorganFingerprintAsBitVect(mol, ECFP4_RADIUS, nBits=ECFP4_NBITS))


def get_topological_torsion_fingerprint(mol) -> np.ndarray:
    if mol is None:
        return np.zeros(TT_NBITS)
    try:
        tt_fp = Torsions.GetTopologicalTorsionFingerprintAsIntVect(mol)
        fp_array = np.zeros(TT_NBITS)
        for i, val in enumerate(tt_fp.GetNonzeroElements().items()):
            if i < TT_NBITS:
                fp_array[i] = val[1]
        return fp_array
    except Exception:
        return np.zeros(TT_NBITS)


def get_maccs_fingerprint(mol) -> np.ndarray:
    if mol is None:
        return np.zeros(167)
    try:
        return np.array(GetMACCSKeysFingerprint(mol))
    except Exception:
        return np.zeros(167)


def process_smiles(smiles: str):
    """
    将单个 SMILES 字符串转换为模型输入的特征向量。

    返回:
        X  (np.ndarray): shape (1, 4263) 的特征向量
        若分子无效则返回 None
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None

    ecfp4 = get_ecfp4_fingerprint(mol)
    tt    = get_topological_torsion_fingerprint(mol)
    maccs = get_maccs_fingerprint(mol)

    combined = np.hstack([ecfp4, tt])          # (4096,)
    return combined.reshape(1, -1), maccs.reshape(1, -1)


# ── 模型加载 ──────────────────────────────────────────────────────────────────

def load_model_and_scaler(model_name: str = "XGBoost"):
    """
    加载预处理器（scaler）和指定模型。

    返回:
        model, scaler
    """
    # 加载预处理器
    preproc_path = os.path.join(MODELS_DIR, "preprocessors.pkl")
    if not os.path.exists(preproc_path):
        raise FileNotFoundError(
            f"预处理器文件未找到: {preproc_path}\n"
            f"请先运行 main.py 训练模型。"
        )
    preprocessors = joblib.load(preproc_path)
    scaler = preprocessors["scaler"]

    # 加载模型（尝试多种命名方式）
    candidates = [
        os.path.join(MODELS_DIR, f"{model_name}_base_model.pkl"),
        os.path.join(MODELS_DIR, f"{model_name}_ensemble_model.pkl"),
        os.path.join(MODELS_DIR, f"{model_name}.pkl"),
    ]
    model_path = None
    for path in candidates:
        if os.path.exists(path):
            model_path = path
            break

    if model_path is None:
        # 列出可用模型
        available = []
        if os.path.isdir(MODELS_DIR):
            for f in os.listdir(MODELS_DIR):
                if f.endswith(".pkl") and f != "preprocessors.pkl":
                    available.append(f)
        raise FileNotFoundError(
            f"模型 '{model_name}' 未找到。\n"
            f"trained_models/ 中可用模型: {available}"
        )

    model = joblib.load(model_path)
    print(f"已加载模型: {os.path.basename(model_path)}")
    return model, scaler


# ── 预测 ──────────────────────────────────────────────────────────────────────

def predict_single(smiles: str, model, scaler) -> float | None:
    """预测单个分子"""
    result = process_smiles(smiles)
    if result is None:
        print(f"警告: 无法解析 SMILES '{smiles}'，已跳过。")
        return None

    fp, maccs = result
    fp_scaled = scaler.transform(fp)
    X = np.hstack([fp_scaled, maccs])
    return float(model.predict(X)[0])


def predict_batch(smiles_list: list, model, scaler) -> list:
    """批量预测，返回 [(smiles, prediction), ...]"""
    results = []
    for smi in smiles_list:
        pred = predict_single(smi, model, scaler)
        results.append((smi, pred))
    return results


# ── 列出可用模型 ──────────────────────────────────────────────────────────────

def list_available_models():
    if not os.path.isdir(MODELS_DIR):
        print(f"模型目录 {MODELS_DIR} 不存在，请先运行 main.py 训练模型。")
        return []

    models = []
    for f in sorted(os.listdir(MODELS_DIR)):
        if f.endswith(".pkl") and f != "preprocessors.pkl":
            # 去掉后缀，显示友好名称
            name = f.replace("_base_model.pkl", "").replace("_ensemble_model.pkl", "")
            models.append(name)
    return models


# ── 主入口 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="分子指纹回归模型预测工具"
    )
    parser.add_argument(
        "--smiles", "-s", type=str, default=None,
        help="单个 SMILES 字符串进行预测"
    )
    parser.add_argument(
        "--csv", "-c", type=str, default=None,
        help="批量预测：CSV 文件路径（需含 'p' 列存放 SMILES）"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="XGBoost",
        help="使用的模型名称（默认: XGBoost）"
    )
    parser.add_argument(
        "--list", "-l", action="store_true",
        help="列出所有可用模型"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="批量预测结果输出 CSV 路径"
    )
    args = parser.parse_args()

    # 列出可用模型
    if args.list:
        models = list_available_models()
        if models:
            print("可用模型:")
            for m in models:
                print(f"  - {m}")
        return

    # 加载模型
    try:
        model, scaler = load_model_and_scaler(args.model)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    # 单分子预测
    if args.smiles:
        pred = predict_single(args.smiles, model, scaler)
        if pred is not None:
            print(f"SMILES: {args.smiles}")
            print(f"预测值: {pred:.4f}")
        return

    # 批量预测
    if args.csv:
        df = pd.read_csv(args.csv)
        if "p" not in df.columns:
            print("错误: CSV 文件缺少 'p' 列（SMILES）。")
            return

        print(f"正在预测 {len(df)} 个分子...")
        predictions = []
        for idx, row in df.iterrows():
            smiles = str(row["p"])
            pred = predict_single(smiles, model, scaler)
            predictions.append(pred)
            if (idx + 1) % 100 == 0:
                print(f"  已处理 {idx + 1}/{len(df)}...")

        df["predicted_value"] = predictions

        output_path = args.output or args.csv.replace(".csv", "_predicted.csv")
        df.to_csv(output_path, index=False)
        valid_count = sum(1 for p in predictions if p is not None)
        print(f"预测完成: {valid_count}/{len(df)} 个分子成功预测")
        print(f"结果已保存至: {output_path}")
        return

    # 交互模式
    print("=" * 60)
    print("分子指纹回归预测工具")
    print(f"当前模型: {args.model}")
    print("输入 SMILES 进行预测，输入 'q' 退出，输入 'list' 查看可用模型")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nSMILES > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break

        if not user_input:
            continue
        if user_input.lower() == "q":
            print("退出。")
            break
        if user_input.lower() == "list":
            models = list_available_models()
            if models:
                print("可用模型:")
                for m in models:
                    print(f"  - {m}")
            continue

        pred = predict_single(user_input, model, scaler)
        if pred is not None:
            print(f"预测值: {pred:.4f}")


if __name__ == "__main__":
    main()