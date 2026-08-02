"""
dataset.py
----------
Data loading and molecular fingerprint generation:
  - load_data            — read CSV
  - smiles_to_mol        — SMILES → RDKit Mol
  - get_ecfp4_fingerprint
  - get_topological_torsion_fingerprint
  - get_maccs_fingerprint
  - process_fingerprints — batch processing, returns normalized feature matrix and target values
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import (GetMorganFingerprintAsBitVect,
                                          GetMACCSKeysFingerprint)
from rdkit.Chem.AtomPairs import Torsions
from sklearn.preprocessing import StandardScaler

import config


def load_data(csv_path: str) -> pd.DataFrame | None:
    """Read CSV file, return DataFrame; return None on failure."""
    try:
        df = pd.read_csv(csv_path)
        print(f"Data loaded successfully: {len(df)}  records")
        return df
    except Exception as e:
        print(f"Data loading failed: {e}")
        return None


def smiles_to_mol(smiles: str):
    """Convert SMILES string to RDKit Mol object; return None on failure."""
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def get_ecfp4_fingerprint(mol, radius: int = None, n_bits: int = None) -> np.ndarray:
    """Generate ECFP4 fingerprint (Morgan circular fingerprint, radius defaults to config value)."""
    radius = radius or config.ECFP4_RADIUS
    n_bits = n_bits or config.ECFP4_NBITS
    if mol is None:
        return np.zeros(n_bits)
    fp = GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp)


def get_topological_torsion_fingerprint(mol, n_bits: int = None) -> np.ndarray:
    """Generate topological torsion fingerprint, fixed length n_bits (defaults to config value)."""
    n_bits = n_bits or config.TT_NBITS
    if mol is None:
        return np.zeros(n_bits)
    try:
        tt_fp    = Torsions.GetTopologicalTorsionFingerprintAsIntVect(mol)
        fp_array = np.zeros(n_bits)
        for i, val in enumerate(tt_fp.GetNonzeroElements().items()):
            if i < n_bits:
                fp_array[i] = val[1]
        return fp_array
    except Exception:
        return np.zeros(n_bits)


def get_maccs_fingerprint(mol) -> np.ndarray:
    """Generate MACCS keys fingerprint (fixed 167 bits)."""
    if mol is None:
        return np.zeros(167)
    try:
        return np.array(GetMACCSKeysFingerprint(mol))
    except Exception:
        return np.zeros(167)


def process_fingerprints(df: pd.DataFrame):
    """
    Batch process all molecule fingerprints, normalize and return all required data.

    Returns:
        X_combined   (np.ndarray): Final feature matrix: scaled ECFP4+TT concatenated with MACCS
        X_scaled     (np.ndarray): Scaled ECFP4+TT features only (for SHAP dimension slicing)
        X_maccs      (np.ndarray): Raw MACCS keys matrix
        y            (np.ndarray): Target values
        scaler       (StandardScaler): Fitted scaler
        feature_names (list[str]): List of feature names corresponding to X_combined columns
        Returns the above 6 items on success; returns 6 None on failure.
    """
    print("Starting molecular fingerprint processing...")

    if 'p' not in df.columns or 'a' not in df.columns:
        print("Error: CSV file missing 'p' column (SMILES) or 'a' column (target values)")
        return None, None, None, None, None, None

    ecfp4_fps, tt_fps, maccs_fps, valid_targets = [], [], [], []

    for idx, smiles in enumerate(df['p']):
        if pd.isna(smiles) or pd.isna(df.loc[idx, 'a']):
            continue
        mol = smiles_to_mol(str(smiles))
        if mol is None:
            continue
        ecfp4_fps.append(get_ecfp4_fingerprint(mol))
        tt_fps.append(get_topological_torsion_fingerprint(mol))
        maccs_fps.append(get_maccs_fingerprint(mol))
        valid_targets.append(float(df.loc[idx, 'a']))

    if not ecfp4_fps:
        print("Error: no valid molecular fingerprints generated")
        return None, None, None, None, None, None

    ecfp4_arr  = np.array(ecfp4_fps)
    tt_arr     = np.array(tt_fps)
    maccs_arr  = np.array(maccs_fps)
    combined   = np.hstack([ecfp4_arr, tt_arr])
    y          = np.array(valid_targets)

    print(f"Successfully processed {len(y)}  molecules")
    print(f"ECFP4+topological torsion fingerprint dimensions: {combined.shape}")
    print(f"MACCS keys dimensions: {maccs_arr.shape}")
    print(f"Target value range: [{y.min():.4f}, {y.max():.4f}]")
    print(f"Target value mean: {y.mean():.4f},  std: {y.std():.4f}")

    # Standardize ECFP4+TT; MACCS not standardized
    print("Starting feature standardization...")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(combined)

    X_combined = np.hstack([X_scaled, maccs_arr])

    # Feature names
    ecfp4_names  = [f'ECFP4_{i+1}' for i in range(config.ECFP4_NBITS)]
    tt_names     = [f'TT_{i+1}'    for i in range(config.TT_NBITS)]
    maccs_names  = [f'MACCS_{i+1}' for i in range(maccs_arr.shape[1])]
    feature_names = ecfp4_names + tt_names + maccs_names

    print(f"Scaled feature dimensions: {X_scaled.shape}")
    print(f"Final merged feature dimensions: {X_combined.shape}")

    return X_combined, X_scaled, maccs_arr, y, scaler, feature_names
