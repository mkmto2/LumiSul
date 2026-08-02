"""
predict.py
----------
Standalone prediction script (classification): loads trained models and predicts
class labels for new molecules from SMILES strings.

Usage:
    python predict.py                               # interactive mode
    python predict.py --smiles CCO                  # single molecule
    python predict.py --csv input.csv               # batch prediction (CSV must contain SMILES column)
    python predict.py --model XGBoost --proba       # also output class probabilities
    python predict.py --list                        # list all available models

Prerequisite: run main.py first to generate model files under combine_cls/trained_models/.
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

import config

# ── Configuration (consistent with config.py) ─────────────────────────────────
ECFP4_RADIUS = config.ECFP4_RADIUS
ECFP4_NBITS  = config.ECFP4_NBITS
TT_NBITS     = config.TT_NBITS
MODELS_DIR   = os.path.join(config.OUTPUT_DIR, "trained_models")
SMILES_COL   = config.SMILES_COL
PRED_CLASS_COL = config.PRED_CLASS_COL
PROB_COL_PREFIX = config.PROB_COL_PREFIX


# ── Molecular fingerprint generation ──────────────────────────────────────────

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
    Convert a single SMILES string into feature vectors for model input.

    Returns:
        fp     (np.ndarray): concatenated ECFP4 + TT fingerprint, shape (1, 4096)
        maccs  (np.ndarray): MACCS fingerprint, shape (1, 167)
        None if the molecule is invalid.
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None

    ecfp4 = get_ecfp4_fingerprint(mol)
    tt    = get_topological_torsion_fingerprint(mol)
    maccs = get_maccs_fingerprint(mol)

    combined = np.hstack([ecfp4, tt])          # (4096,)
    return combined.reshape(1, -1), maccs.reshape(1, -1)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_scaler(model_name: str = "XGBoost"):
    """
    Load the preprocessor (scaler) and the specified classification model.

    Returns:
        model, scaler
    """
    # Load preprocessor
    preproc_path = os.path.join(MODELS_DIR, "preprocessors.pkl")
    if not os.path.exists(preproc_path):
        raise FileNotFoundError(
            f"Preprocessor file not found: {preproc_path}\n"
            f"Please run main.py to train models first."
        )
    preprocessors = joblib.load(preproc_path)
    scaler = preprocessors["scaler"]

    # Load model (try multiple naming conventions)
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
        # List available models
        available = []
        if os.path.isdir(MODELS_DIR):
            for f in os.listdir(MODELS_DIR):
                if f.endswith(".pkl") and f != "preprocessors.pkl":
                    available.append(f)
        raise FileNotFoundError(
            f"Model '{model_name}' not found.\n"
            f"Available models in trained_models/: {available}"
        )

    model = joblib.load(model_path)
    print(f"Loaded model: {os.path.basename(model_path)}")
    return model, scaler


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_single(smiles: str, model, scaler, proba: bool = False):
    """Predict class label for a single molecule; optionally return class probabilities."""
    result = process_smiles(smiles)
    if result is None:
        print(f"Warning: cannot parse SMILES '{smiles}', skipped.")
        return None

    fp, maccs = result
    fp_scaled = scaler.transform(fp)
    X = np.hstack([fp_scaled, maccs])

    pred_label = int(model.predict(X)[0])

    if proba:
        try:
            pred_proba = model.predict_proba(X)[0]
            return pred_label, pred_proba
        except AttributeError:
            return pred_label, None
    return pred_label, None


def predict_batch(smiles_list: list, model, scaler, proba: bool = False) -> list:
    """Batch prediction, returns [(smiles, prediction, proba), ...]"""
    results = []
    for smi in smiles_list:
        out = predict_single(smi, model, scaler, proba=proba)
        if out is None:
            results.append((smi, None, None))
        else:
            label, p = out
            results.append((smi, label, p))
    return results


# ── List available models ─────────────────────────────────────────────────────

def list_available_models():
    if not os.path.isdir(MODELS_DIR):
        print(f"Model directory {MODELS_DIR} does not exist. "
              f"Please run main.py to train models first.")
        return []

    models = set()
    for f in sorted(os.listdir(MODELS_DIR)):
        if f.endswith(".pkl") and f != "preprocessors.pkl":
            # Strip suffix to get a friendly name
            name = f.replace("_base_model.pkl", "").replace("_ensemble_model.pkl", "")
            models.add(name)
    return sorted(models)


# ── Main entry ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Molecular fingerprint classification prediction tool"
    )
    parser.add_argument(
        "--smiles", "-s", type=str, default=None,
        help="Predict a single SMILES string"
    )
    parser.add_argument(
        "--csv", "-c", type=str, default=None,
        help=f"Batch prediction: CSV file path (must contain '{SMILES_COL}' column for SMILES)"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="XGBoost",
        help="Model name to use (default: XGBoost)"
    )
    parser.add_argument(
        "--proba", "-p", action="store_true",
        help="Also output class probabilities"
    )
    parser.add_argument(
        "--list", "-l", action="store_true",
        help="List all available models"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output CSV path for batch prediction results"
    )
    args = parser.parse_args()

    # List available models
    if args.list:
        models = list_available_models()
        if models:
            print("Available models:")
            for m in models:
                print(f"  - {m}")
        else:
            print("No available models found. Please run main.py to train models first.")
        return

    # Load model
    try:
        model, scaler = load_model_and_scaler(args.model)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Single molecule prediction
    if args.smiles:
        out = predict_single(args.smiles, model, scaler, proba=args.proba)
        if out is not None:
            label, proba = out
            print(f"SMILES: {args.smiles}")
            print(f"Predicted class: {label}")
            if proba is not None:
                print(f"Class probabilities: {dict(enumerate(np.round(proba, 4)))}")
        return

    # Batch prediction
    if args.csv:
        df = pd.read_csv(args.csv)
        if SMILES_COL not in df.columns:
            print(f"Error: CSV file missing '{SMILES_COL}' column (SMILES).")
            return

        print(f"Predicting {len(df)} molecules...")
        predictions = []
        proba_columns = []
        for idx, row in df.iterrows():
            smiles = str(row[SMILES_COL])
            out = predict_single(smiles, model, scaler, proba=args.proba)
            if out is None:
                predictions.append(None)
                proba_columns.append(None)
            else:
                label, proba = out
                predictions.append(label)
                if args.proba and proba is not None:
                    proba_columns.append(proba)
                else:
                    proba_columns.append(None)
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(df)}...")

        df[PRED_CLASS_COL] = predictions

        if args.proba and any(p is not None for p in proba_columns):
            n_classes = len(proba_columns[0]) if proba_columns[0] is not None else 0
            for i in range(n_classes):
                df[f"{PROB_COL_PREFIX}{i}"] = [
                    p[i] if p is not None else None for p in proba_columns
                ]

        output_path = args.output or args.csv.replace(".csv", "_predicted.csv")
        df.to_csv(output_path, index=False)
        valid_count = sum(1 for p in predictions if p is not None)
        print(f"Prediction complete: {valid_count}/{len(df)} molecules successfully predicted")
        print(f"Results saved to: {output_path}")
        return

    # Interactive mode
    print("=" * 60)
    print("Molecular Fingerprint Classification Prediction Tool")
    print(f"Current model: {args.model}")
    print("Enter SMILES to predict, 'q' to quit, 'list' to show available models")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nSMILES > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() == "q":
            print("Exiting.")
            break
        if user_input.lower() == "list":
            models = list_available_models()
            if models:
                print("Available models:")
                for m in models:
                    print(f"  - {m}")
            continue

        out = predict_single(user_input, model, scaler, proba=args.proba)
        if out is not None:
            label, proba = out
            print(f"Predicted class: {label}")
            if proba is not None:
                print(f"Class probabilities: {dict(enumerate(np.round(proba, 4)))}")


if __name__ == "__main__":
    main()