"""Exact-efficiency SHAP, D-MPNN Integrated Gradients, and RDKit substructure extraction
for the final response-time ranking models (fixed_mix, nested_mix, and gated D-MPNN).

All attributions are computed on the 125 unique canonical pre-binding probes without
any coordinate leakage (strictly SE(3)-invariant) and follow a unified sign convention:
positive attribution (+SHAP / +IG) pushes the model toward faster response (higher rank).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import factorial
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import fisher_exact, spearmanr
import torch

from analysis.response_hybrid.model import FOLDER, read_kernel
from analysis.response_kinetics.data import WIDTH, inputs
from analysis.response_spatial.data import QC, SMI, SOURCE
from analysis.response_spatial.short_time import RAW, can, partitions, plans, scenarios
from lumisul_training.models.response_fusion import kernel, make_batch, network
from lumisul_training.models.response_hybrid import (
    FIXED,
    PRIOR_MULTIPLIER,
    fit_kernel,
    molecules,
    predict_kernel,
    qc_kernel,
    standardize,
)
from lumisul_training.models.response_rank import graph_correction, relevance

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "explain"

QC_LABELS: dict[str, str] = {
    "orca_qc_homo_ev": "HOMO Energy (eV)",
    "orca_qc_lumo_ev": "LUMO Energy (eV)",
    "orca_qc_gap_ev": "HOMO-LUMO Gap (eV)",
    "orca_qc_cdft_mu_ev": "Chem. Potential μ (eV)",
    "orca_qc_cdft_eta_ev": "Chem. Hardness η (eV)",
    "orca_qc_cdft_omega_ev": "Electrophilicity ω (eV)",
    "orca_qc_dipole_debye": "Dipole Moment (D)",
    "mol_formal_charge": "Formal Charge (q)",
    "mol_has_aroh": "Phenolic Ar-OH",
    "mol_has_cooh": "Carboxylic Acid (-COOH)",
}

GNN_FEATURE_LABELS: dict[str, str] = {
    "cm5_charge": "CM5 Partial Charge",
    "bond_length": "Covalent Bond Length",
    "mwfn_lumo_contrib": "Local LUMO Contrib.",
    "mwfn_charge": "Multiwfn Atomic Charge",
    "ring6": "6-Membered Ring",
    "sp2": "sp² Hybridization",
    "charge": "Atom Formal Charge",
    "Z6": "Carbon Atom (C)",
    "Z7": "Nitrogen Atom (N)",
    "Z8": "Oxygen Atom (O)",
    "Z16": "Sulfur Atom (S)",
    "mwfn_hl_ct_delta": "Local LUMO-HOMO Δ",
    "conjugated": "Conjugated Bond",
    "mwfn_homo_contrib": "Local HOMO Contrib.",
    "ring": "Ring Membership",
    "aromatic": "Aromaticity",
    "mwfn_mayer_valency": "Mayer Atomic Valency",
    "orca_qc_cdft_omega_ev": "CDFT Electrophilicity ω",
    "degree": "Atom Degree (Sterics)",
    "orca_qc_dipole_debye": "Dipole Moment (D)",
    "Hs": "Attached Hydrogens",
    "mol_formal_charge": "Mol. Formal Charge",
    "site_open_spread": "Site Openness Spread",
    "orca_qc_gap_ev": "HOMO-LUMO Gap (eV)",
    "sp3": "sp³ Hybridization",
    "single": "Single Bond",
    "double": "Double Bond",
    "site_nonbonded_crowding": "Site Steric Crowding",
    "mwfn_mayer_bo": "Mayer Bond Order",
    "orca_qc_lumo_ev": "LUMO Energy (eV)",
    "orca_qc_cdft_eta_ev": "Chem. Hardness η (eV)",
    "orca_qc_cdft_mu_ev": "Chem. Potential μ (eV)",
    "mol_has_cooh": "Carboxylic Acid (-COOH)",
    "mol_has_aroh": "Phenolic Ar-OH",
}

# Chemically curated RDKit SMARTS for SO2 / HSO3- / SO3(2-) fluorescent probes
FUNCTIONAL_GROUPS: list[tuple[str, str]] = [
    ("Aromatic N-Heterocycle", "[n;r5,r6]"),
    ("Cationic Pyridinium / Quinolinium", "[n+;r6]1ccccc1"),
    ("3,3-Dimethylindolium", "[#7+X3;r5]1=[#6;r5][#6;r5]([CH3])([CH3])c2ccccc12"),
    ("Pyrylium / Xanthenium ([O+])", "[#8+;r6]"),
    ("Coumarin (2H-Chromen-2-one)", "O=c1ccc2ccccc2o1"),
    ("Benzothiazole / Benzothiazolium", "c1ccc2scnc2c1"),
    ("Aryl Dialkylamine (Ar-NR2)", "[NX3;H0;!$([N+](=O)[O-]);!$(NC=O)]([c])([CX4])[CX4]"),
    ("Cyano / Malononitrile (-C#N)", "[CX2]#[NX1]"),
    ("Carboxylic Acid (-COOH)", "[CX3](=O)[OX2H1]"),
    ("Phenolic Hydroxyl (Ar-OH)", "[OX2H1][c]"),
    ("Sulfonate / Zwitterion (-SO3-)", "[SX4](=O)(=O)[O-,OH]"),
    ("Ether Linkage (Ar-O-R / R-O-R)", "[OD2]([#6])[#6]"),
    ("Ester / Lactone (-COO-)", "[#6][CX3](=O)[OX2H0][#6]"),
    ("Amide (-CONR2)", "[CX3](=O)[NX3]"),
    ("Aliphatic N-Ring (5/6-Mem.)", "[NX3;r5,r6;!a]"),
    ("Naphthalene / Fused Arene", "c1ccc2ccccc2c1"),
    ("Halogen (-F, -Cl, -Br)", "[F,Cl,Br,I]"),
    ("Nitro Group (-NO2)", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
]

# Verified human-readable chemical labels for top fingerprint bits
BIT_LABELS: dict[str, str] = {
    "ECFP4_2033": "Fused Ar-C Junction",
    "ECFP4_650": "Terminal =O (C=O / SO3-)",
    "ECFP4_807": "sp² Tertiary C (=C<)",
    "ECFP4_203": "Fused Biphenyl / Naphthyl",
    "ECFP4_835": "Aryl Vinyl C=C-Ar",
    "ECFP4_1087": "Fused Arene Bridge",
    "ECFP4_1604": "Neutral Arom. o(c)c",
    "ECFP4_162": "Indolium C(Me)2-Ar",
    "ECFP4_656": "Ring/Ether Oxygen -O-",
    "ECFP4_584": "trans-Vinyl Arene C=C-Ar",
    "ECFP4_1897": "N-Alkyl Pyridinium+",
    "ECFP4_1052": "gem-Me2 Iminium C=[N+]",
    "ECFP4_1687": "Aryl Tertiary Amine",
    "ECFP4_2047": "N,N-Diethylaniline",
    "ECFP4_1923": "Iminium [N+](=C)Ar",
    "ECFP4_1268": "Substituted Vinyl Arene",
    "FCFP4_1155": "Neutral Heteroaryl o/n/s",
    "FCFP4_1720": "Subst. Fused Ar / [O+]",
    "FCFP4_546": "Aryl Dialkylamine (NR2)",
    "FCFP4_792": "Alkyl Chain -CH2-CH2-",
    "FCFP4_1018": "Aryl Trisubst. Alkene",
    "FCFP4_1778": "para-NR2 Aryl Donor",
    "FCFP4_1731": "Trisubst. Alkene C(=C)C",
    "FCFP4_1747": "gem-Me2 Iminium C=[N+]",
    "FCFP4_1792": "Conj. Vinyl-Arene Bridge",
    "FCFP4_1023": "N-Ethyl Aniline Motif",
    "FCFP4_1045": "3,3-Me2-Indolium Core",
    "FCFP4_495": "Quaternary gem-Me2 C",
    "FCFP4_1243": "Indolium C3-Quat Center",
    "FCFP4_675": "Conjugated Nitrile -C#N",
    "FCFP4_534": "Coumarin Ring Junction",
    "FCFP4_1863": "Heteroaryl Ring Junction",
    "AP_632": "Ar-C —[13]— N (Long Span)",
    "AP_1380": "Alkyl CH3 —[9]— Ar-C",
    "AP_1381": "Alkyl CH3 —[9]— Ar-C (2)",
    "AP_262": "Alkyl CH2 —[5]— Ar-C",
    "AP_1341": "Alkyl CH2 —[9]— Fused Ar",
    "AP_1888": "Alkyl CH3 —[15]— Ar-C",
    "AP_365": "Alkyl CH3 —[13]— Fused Ar",
    "AP_724": "Ar-C —[12]— Fused Ar",
    "AP_1276": "Ar-C —[3]— Ring Oxygen",
}


def load_unique_dataset():
    """Load the 125 unique canonical probes exactly matching analysis/response_hybrid."""
    df = pd.read_csv(SOURCE)
    if "graph_id" not in df.columns:
        df.insert(0, "graph_id", np.arange(1, len(df) + 1).astype(str))
    else:
        df["graph_id"] = df["graph_id"].astype(str)
    K = kernel(df[SMI].tolist())
    split, _, fold = next(s for s in plans() if s[0] == "scaffold")
    _, groups = partitions(split, fold, False)
    data, first, pool = molecules(K, df[QC].to_numpy(float), can, groups, scenarios()[RAW])
    smiles = df[SMI].iloc[first].tolist()
    graph_ids = df["graph_id"].iloc[first].tolist()
    canon = can[first].tolist()
    fold_unique = fold[first]
    return df, data, first, pool, smiles, graph_ids, canon, fold_unique


def build_fingerprints(smiles_list: list[str]):
    """Generate binary 2048-bit ECFP4, FCFP4, AtomPair matrices and exact RDKit bitInfo maps."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    if any(m is None for m in mols):
        raise ValueError("Invalid SMILES in dataset")
    gens = {
        "ECFP4": rfg.GetMorganGenerator(radius=2, fpSize=2048),
        "FCFP4": rfg.GetMorganGenerator(
            radius=2,
            fpSize=2048,
            atomInvariantsGenerator=rfg.GetMorganFeatureAtomInvGen(),
        ),
        "AP": rfg.GetAtomPairGenerator(fpSize=2048),
    }
    mats: dict[str, np.ndarray] = {}
    bitinfos: dict[str, list[dict]] = {}
    for name, gen in gens.items():
        mat = np.zeros((len(mols), 2048), dtype=np.float64)
        infos: list[dict] = []
        for i, m in enumerate(mols):
            ao = rfg.AdditionalOutput()
            ao.CollectBitInfoMap()
            bv = gen.GetFingerprint(m, additionalOutput=ao)
            mat[i, list(bv.GetOnBits())] = 1.0
            infos.append(ao.GetBitInfoMap())
        mats[name] = mat
        bitinfos[name] = infos
    return mols, mats, bitinfos


def exact_linear_qc_shap(fit: dict, x_unique: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Closed-form exact Interventional Shapley values for the linear QC10 kernel block."""
    kind, a, _ = fit["params"]
    if kind != "linear":
        raise ValueError(f"Expected linear QC kernel, got {kind!r}")
    z = standardize(x_unique, fit["mean"], fit["std"])
    weights = PRIOR_MULTIPLIER * a / z.shape[1] * (fit["reference"].T @ fit["alpha"])
    shap_vals = (z - z.mean(axis=0, keepdims=True)) * weights[None, :]
    f_vals = PRIOR_MULTIPLIER * a * (qc_kernel(z, fit["reference"], "linear") @ fit["alpha"])
    err = float(np.max(np.abs(shap_vals.sum(axis=1) + f_vals.mean() - f_vals)))
    return shap_vals, f_vals, err, weights


def exact_rbf_qc_shap(fit: dict, x_unique: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact 2^10 = 1024 coalition Shapley enumeration for the RBF QC10 kernel block."""
    kind, a, _ = fit["params"]
    if kind != "rbf":
        raise ValueError(f"Expected rbf QC kernel, got {kind!r}")
    z = standardize(x_unique, fit["mean"], fit["std"])
    ref = fit["reference"]
    alpha = fit["alpha"]
    n_mol, d = z.shape
    scale = PRIOR_MULTIPLIER * a

    # RBF kernel factorizes across coordinates: exp(-sum_k d_k) = prod_k exp(-d_k)
    e_mat = np.exp(-((z[:, None, :] - ref[None, :, :]) ** 2) / (2.0 * d))
    n_masks = 1 << d
    masks = np.arange(n_masks, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(d)) & 1).astype(bool)
    popcount = bits.sum(axis=1)

    fact = [factorial(k) for k in range(d + 1)]
    shap_w = np.array(
        [fact[s] * fact[d - s - 1] / fact[d] if s < d else 0.0 for s in range(d + 1)],
        dtype=np.float64,
    )

    prod_e = np.ones((n_masks, n_mol, n_mol), dtype=np.float64)
    for m in range(1, n_masks):
        lsb = m & -m
        k = int(lsb).bit_length() - 1
        prod_e[m] = prod_e[m ^ lsb] * e_mat[:, :, k]

    avg_bg = prod_e.mean(axis=1)  # (1024, N)
    full = n_masks - 1
    w_bg = avg_bg[full ^ masks] * alpha[None, :] * scale
    v = np.einsum("mij,mj->mi", prod_e, w_bg)

    shap_vals = np.zeros((n_mol, d), dtype=np.float64)
    for k in range(d):
        bit = 1 << k
        no_k = masks[(masks & bit) == 0]
        with_k = no_k | bit
        shap_vals[:, k] = shap_w[popcount[no_k]] @ (v[with_k] - v[no_k])

    f_vals = scale * (qc_kernel(z, ref, "rbf") @ alpha)
    err = float(np.max(np.abs(shap_vals.sum(axis=1) + f_vals.mean() - f_vals)))
    return shap_vals, f_vals, err


def oof_linear_qc_shap(data, fold_unique: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """5-fold scaffold-CV out-of-fold exact linear QC10 SHAP to verify scaffold generalization."""
    y_rel = relevance(data.times)
    oof_shap = np.zeros_like(data.x, dtype=np.float64)
    fold_weights = []
    for fid in np.unique(fold_unique):
        va = np.flatnonzero(fold_unique == fid)
        tr = np.flatnonzero(fold_unique != fid)
        fit_f = fit_kernel(data.K[np.ix_(tr, tr)], data.x[tr], y_rel[tr], FIXED)
        w_f = PRIOR_MULTIPLIER * 0.25 / data.x.shape[1] * (fit_f["reference"].T @ fit_f["alpha"])
        fold_weights.append(w_f)
        z_tr = standardize(data.x[tr], fit_f["mean"], fit_f["std"])
        z_va = standardize(data.x[va], fit_f["mean"], fit_f["std"])
        oof_shap[va] = (z_va - z_tr.mean(axis=0, keepdims=True)) * w_f[None, :]
    return oof_shap, np.asarray(fold_weights, dtype=np.float64)


def tanimoto_block_shap(
    B: np.ndarray,
    alpha: np.ndarray,
    scale: float,
    n_antithetic_pairs: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact-efficiency Interventional Permutation Shapley on a binary Tanimoto kernel block.

    Stratifies across all N background molecules with antithetic (forward + reverse)
    permutations of the differing bits Delta(x_i, x_r). Satisfies exact efficiency:
        sum_m phi[i, m] + mean_r g(x_r) == g(x_i)   (to machine precision < 1e-13).
    """
    rng = np.random.default_rng(seed)
    B = np.asarray(B, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    n_mol, dim = B.shape
    norms = B.sum(axis=1)
    dots = B @ B.T
    denom = norms[:, None] + norms[None, :] - dots
    k_mat = np.where(denom > 0, dots / denom, 0.0)
    g_vals = scale * (k_mat @ alpha)

    b_t = B.T
    shap_vals = np.zeros((n_mol, dim), dtype=np.float64)
    n_paths = float(n_mol * (2 * n_antithetic_pairs))

    for i in range(n_mol):
        xi = B[i]
        acc = np.zeros(dim, dtype=np.float64)
        for r in range(n_mol):
            if i == r:
                continue
            xr = B[r]
            diff = np.flatnonzero(xi != xr)
            length = len(diff)
            if length == 0:
                continue
            signs_all = np.where(xi[diff] > 0.5, 1.0, -1.0)
            dot0 = dots[r]
            norm0 = norms[r]
            g0 = g_vals[r]

            for _ in range(n_antithetic_pairs):
                perm = rng.permutation(length)
                for p in (perm, perm[::-1]):
                    bits_ord = diff[p]
                    sgn_ord = signs_all[p]
                    d_dots = sgn_ord[:, None] * b_t[bits_ord]
                    cur_dots = dot0[None, :] + np.cumsum(d_dots, axis=0)
                    cur_norms = norm0 + np.cumsum(sgn_ord)
                    cur_denom = cur_norms[:, None] + norms[None, :] - cur_dots
                    cur_k = np.where(cur_denom > 0, cur_dots / cur_denom, 0.0)
                    cur_g = scale * (cur_k @ alpha)
                    marg = np.empty(length, dtype=np.float64)
                    marg[0] = cur_g[0] - g0
                    if length > 1:
                        marg[1:] = np.diff(cur_g)
                    acc[bits_ord] += marg
        shap_vals[i] = acc / n_paths

    err = float(np.max(np.abs(shap_vals.sum(axis=1) + g_vals.mean() - g_vals)))
    return shap_vals, g_vals, err


def describe_bit(
    fp_name: str,
    bit_id: int,
    mols: list,
    bitinfos: list[dict],
    smiles_list: list[str],
    graph_ids: list[str],
    times: np.ndarray,
    fp_col: np.ndarray,
    fix_shap_col: np.ndarray,
    nes_shap_col: np.ndarray,
) -> dict:
    """Extract verified RDKit chemical fragment environment and Fast/Slow statistics for a bit."""
    y_fast = times <= 60.0
    on = fp_col > 0.5
    n_on = int(on.sum())
    n_fast = int((on & y_fast).sum())
    n_slow = int((on & (~y_fast)).sum())
    _, pval = fisher_exact(
        [[n_fast, n_slow], [int(((~on) & y_fast).sum()), int(((~on) & (~y_fast)).sum())]]
    )
    fix_delta = (
        float(fix_shap_col[on].mean() - fix_shap_col[~on].mean())
        if 0 < n_on < len(on)
        else 0.0
    )
    nes_delta = (
        float(nes_shap_col[on].mean() - nes_shap_col[~on].mean())
        if 0 < n_on < len(on)
        else 0.0
    )

    frags: Counter = Counter()
    frag_to_mol: dict[str, int] = {}
    for i in np.flatnonzero(on):
        m = mols[i]
        bi = bitinfos[i]
        if bit_id not in bi:
            continue
        if fp_name == "AP":
            dm = Chem.GetDistanceMatrix(m)
            for a1, a2 in bi[bit_id]:
                at1, at2 = m.GetAtomWithIdx(a1), m.GetAtomWithIdx(a2)
                dist = int(dm[a1, a2])
                s1 = f"{at1.GetSymbol()}{'a' if at1.GetIsAromatic() else ''}(d{at1.GetDegree()})"
                s2 = f"{at2.GetSymbol()}{'a' if at2.GetIsAromatic() else ''}(d{at2.GetDegree()})"
                lbl = f"{min(s1, s2)}-[{dist}]-{max(s1, s2)}"
                frags[lbl] += 1
                frag_to_mol.setdefault(lbl, int(i))
        else:
            for atom_idx, rad in bi[bit_id]:
                if rad == 0:
                    a = m.GetAtomWithIdx(atom_idx)
                    lbl = f"{a.GetSymbol()}(d{a.GetDegree()},ar{int(a.GetIsAromatic())},q{a.GetFormalCharge()})"
                else:
                    env = Chem.FindAtomEnvironmentOfRadiusN(m, rad, atom_idx)
                    amap: dict[int, int] = {}
                    submol = Chem.PathToSubmol(m, env, atomMap=amap)
                    try:
                        lbl = Chem.MolToSmiles(submol, rootedAtAtom=amap[atom_idx], canonical=True)
                    except Exception:
                        lbl = Chem.MolToSmiles(submol, canonical=True)
                frags[lbl] += 1
                frag_to_mol.setdefault(lbl, int(i))

    top_frag = frags.most_common(1)[0][0] if frags else ""
    rep_i = frag_to_mol.get(top_frag, int(np.flatnonzero(on)[0]) if n_on > 0 else 0)
    feat_key = f"{fp_name}_{bit_id}"
    return dict(
        fp_type=fp_name,
        bit_id=int(bit_id),
        feature=feat_key,
        motif_label=BIT_LABELS.get(feat_key, top_frag[:24]),
        fixed_mean_abs_shap=float(np.abs(fix_shap_col).mean()),
        fixed_delta_on_off=fix_delta,
        nested_mean_abs_shap=float(np.abs(nes_shap_col).mean()),
        nested_delta_on_off=nes_delta,
        direction="Fast (+)" if fix_delta >= 0 else "Slow (-)",
        n_on=n_on,
        n_fast=n_fast,
        n_slow=n_slow,
        fast_pct=100.0 * n_fast / max(1, n_on),
        median_time_on_s=float(np.median(times[on])) if n_on > 0 else np.nan,
        median_time_off_s=float(np.median(times[~on])) if n_on < len(on) else np.nan,
        fisher_p=float(pval),
        canonical_fragment=top_frag,
        n_unique_fragments=len(frags),
        representative_graph_id=graph_ids[rep_i],
        representative_smiles=smiles_list[rep_i],
    )


def compute_dmpnn_ig(first: np.ndarray, mols: list, n_steps: int = 128):
    """Compute SE(3)-invariant Integrated Gradients across all 9 snapshots in original_gated.pt."""
    blob = torch.load(FOLDER / "original_gated.pt", map_location="cpu", weights_only=False)
    _, _, _, graphs_all = inputs()
    graphs = [graphs_all[int(i)] for i in first]
    batch = make_batch(blob["scale"], graphs, "cpu")
    net = network(blob["scale"], WIDTH).eval()
    w_gate = float(blob["w"])
    cap = float(blob["cap"])

    x0 = batch.x.detach()
    e0 = batch.edge_attr.detach()
    u0 = batch.u.detach()
    ig_x = torch.zeros_like(x0)
    ig_e = torch.zeros_like(e0)
    ig_u = torch.zeros_like(u0)
    f_actual = torch.zeros(len(graphs))
    f_base = torch.zeros(len(graphs))

    alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps)
    for state in blob["states"]:
        net.load_state_dict(state)
        with torch.no_grad():
            f_actual += w_gate * graph_correction(net(batch)[:, 0], cap)
            bz = batch.clone()
            bz.x = torch.zeros_like(x0)
            bz.edge_attr = torch.zeros_like(e0)
            bz.u = torch.zeros_like(u0)
            f_base += w_gate * graph_correction(net(bz)[:, 0], cap)
        gx = torch.zeros_like(x0)
        ge = torch.zeros_like(e0)
        gu = torch.zeros_like(u0)
        for al in alphas:
            xs = (al * x0).detach().requires_grad_(True)
            es = (al * e0).detach().requires_grad_(True)
            us = (al * u0).detach().requires_grad_(True)
            pooled = net.encode_graph(batch, x=xs, edge_attr=es)
            pooled = torch.cat([pooled, net.global_encoder(us)], dim=-1)
            out = w_gate * graph_correction(net.head(pooled)[:, 0], cap)
            out.sum().backward()
            gx += xs.grad.detach()
            ge += es.grad.detach()
            gu += us.grad.detach()
        ig_x += x0 * gx / n_steps
        ig_e += e0 * ge / n_steps
        ig_u += u0 * gu / n_steps

    n_st = float(len(blob["states"]))
    ig_x_np = (ig_x / n_st).numpy()
    ig_e_np = (ig_e / n_st).numpy()
    ig_u_np = (ig_u / n_st).numpy()
    f_actual_np = (f_actual / n_st).numpy()
    f_base_np = (f_base / n_st).numpy()

    g_idx = batch.batch.numpy()
    e_g_idx = g_idx[batch.edge_index[0].numpy()]
    ig_tot = np.array(
        [
            ig_x_np[g_idx == i].sum() + ig_e_np[e_g_idx == i].sum() + ig_u_np[i].sum()
            for i in range(len(graphs))
        ]
    )
    comp_err = float(np.max(np.abs(ig_tot - (f_actual_np - f_base_np))))

    # 1. Feature-level IG (net signed attribution per molecule -> mean |net_IG|)
    feat_rows = []
    for c, nm in enumerate(blob["node"]):
        if nm.startswith("has_"):
            continue
        net_mol = np.array([ig_x_np[g_idx == i, c].sum() for i in range(len(graphs))])
        sum_abs = np.array([np.abs(ig_x_np[g_idx == i, c]).sum() for i in range(len(graphs))])
        feat_rows.append(
            dict(
                feature=nm,
                label=GNN_FEATURE_LABELS.get(nm, nm),
                category="Node",
                mean_abs_net_ig=float(np.abs(net_mol).mean()),
                mean_signed_net_ig=float(net_mol.mean()),
                mean_sum_abs_ig=float(sum_abs.mean()),
            )
        )
    for c, nm in enumerate(blob["edge"]):
        if nm.startswith("has_"):
            continue
        net_mol = np.array([ig_e_np[e_g_idx == i, c].sum() for i in range(len(graphs))])
        sum_abs = np.array([np.abs(ig_e_np[e_g_idx == i, c]).sum() for i in range(len(graphs))])
        feat_rows.append(
            dict(
                feature=nm,
                label=GNN_FEATURE_LABELS.get(nm, nm),
                category="Edge",
                mean_abs_net_ig=float(np.abs(net_mol).mean()),
                mean_signed_net_ig=float(net_mol.mean()),
                mean_sum_abs_ig=float(sum_abs.mean()),
            )
        )
    for c, nm in enumerate(blob["columns"]):
        net_mol = ig_u_np[:, c]
        feat_rows.append(
            dict(
                feature=nm,
                label=GNN_FEATURE_LABELS.get(nm, nm),
                category="Global",
                mean_abs_net_ig=float(np.abs(net_mol).mean()),
                mean_signed_net_ig=float(net_mol.mean()),
                mean_sum_abs_ig=float(np.abs(net_mol).mean()),
            )
        )
    feat_df = pd.DataFrame(feat_rows).sort_values("mean_abs_net_ig", ascending=False).reset_index(drop=True)

    # 2. Per-atom IG & Element Importance
    atom_abs_ig = np.abs(ig_x_np).sum(axis=1)
    atom_signed_ig = ig_x_np.sum(axis=1)
    offsets = np.cumsum([0] + [m.GetNumAtoms() for m in mols])
    elem_abs: dict[str, list[float]] = {}
    elem_sgn: dict[str, list[float]] = {}
    for i, m in enumerate(mols):
        for a_idx in range(m.GetNumAtoms()):
            sym = m.GetAtomWithIdx(a_idx).GetSymbol()
            elem_abs.setdefault(sym, []).append(float(atom_abs_ig[offsets[i] + a_idx]))
            elem_sgn.setdefault(sym, []).append(float(atom_signed_ig[offsets[i] + a_idx]))
    elem_rows = [
        dict(
            element=sym,
            n_atoms=len(vals),
            mean_abs_ig=float(np.mean(vals)),
            median_abs_ig=float(np.median(vals)),
            mean_signed_ig=float(np.mean(elem_sgn[sym])),
        )
        for sym, vals in elem_abs.items()
    ]
    elem_df = pd.DataFrame(elem_rows).sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)

    return dict(
        feat_df=feat_df,
        elem_df=elem_df,
        atom_abs_ig=atom_abs_ig,
        atom_signed_ig=atom_signed_ig,
        offsets=offsets,
        f_actual=f_actual_np,
        completeness_err=comp_err,
        w_gate=w_gate,
    )


def compute_functional_group_stats(
    mols: list,
    times: np.ndarray,
    atom_abs_ig: np.ndarray,
    atom_signed_ig: np.ndarray,
    offsets: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute functional-group D-MPNN IG contributions and Fast-vs-Slow occurrence frequencies."""
    y_fast = times <= 60.0
    n_fast_tot = int(y_fast.sum())
    n_slow_tot = int((~y_fast).sum())

    freq_rows = []
    ig_rows = []
    for name, smarts in FUNCTIONAL_GROUPS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            raise ValueError(f"Invalid SMARTS pattern for {name}: {smarts}")
        hits = np.zeros(len(mols), dtype=bool)
        per_mol_sum_abs = []
        per_mol_per_atom = []
        per_mol_signed = []
        for i, m in enumerate(mols):
            matches = m.GetSubstructMatches(patt)
            if not matches:
                continue
            hits[i] = True
            aset = sorted({a for tup in matches for a in tup})
            idxs = [int(offsets[i]) + a for a in aset]
            per_mol_sum_abs.append(float(atom_abs_ig[idxs].sum()))
            per_mol_per_atom.append(float(atom_abs_ig[idxs].mean()))
            per_mol_signed.append(float(atom_signed_ig[idxs].sum()))

        n_tot = int(hits.sum())
        nf = int((hits & y_fast).sum())
        ns = int((hits & (~y_fast)).sum())
        pf = 100.0 * nf / n_fast_tot
        ps = 100.0 * ns / n_slow_tot
        odds, pval = fisher_exact(
            [[nf, ns], [int((~hits & y_fast).sum()), int((~hits & (~y_fast)).sum())]]
        )
        freq_rows.append(
            dict(
                functional_group=name,
                smarts=smarts,
                n_total=n_tot,
                n_fast=nf,
                n_slow=ns,
                fast_freq_pct=pf,
                slow_freq_pct=ps,
                diff_pct=pf - ps,
                odds_ratio=float(odds),
                fisher_p=float(pval),
                median_time_s=float(np.median(times[hits])) if n_tot > 0 else np.nan,
            )
        )
        if n_tot >= 3:
            ig_rows.append(
                dict(
                    functional_group=name,
                    smarts=smarts,
                    n_molecules=n_tot,
                    mean_sum_abs_ig=float(np.mean(per_mol_sum_abs)),
                    mean_per_atom_ig=float(np.mean(per_mol_per_atom)),
                    mean_signed_ig=float(np.mean(per_mol_signed)),
                    fast_freq_pct=pf,
                    slow_freq_pct=ps,
                )
            )

    freq_df = (
        pd.DataFrame(freq_rows)
        .sort_values(["n_total", "fast_freq_pct"], ascending=[False, False])
        .reset_index(drop=True)
    )
    ig_df = (
        pd.DataFrame(ig_rows)
        .sort_values("mean_sum_abs_ig", ascending=False)
        .reset_index(drop=True)
    )
    return freq_df, ig_df


# ---------------------------------------------------------------------------
# RDKit Chemically Verified Substructure Extraction & Clean 2D Rendering
# ---------------------------------------------------------------------------


def _expand_to_complete_rings(mol: Chem.Mol, seed_atoms: set[int], extra_hops: int = 0) -> set[int]:
    """Expand an atom subset so all intersected rings & heteroatom substituents stay intact."""
    atoms = set(seed_atoms)
    for _ in range(extra_hops):
        nxt = set(atoms)
        for idx in atoms:
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                nxt.add(nb.GetIdx())
        atoms = nxt
    ring_info = mol.GetRingInfo().AtomRings()
    changed = True
    while changed:
        changed = False
        for ring in ring_info:
            rset = set(ring)
            if atoms & rset and not rset.issubset(atoms):
                atoms |= rset
                changed = True
    # Retain exocyclic double/triple-bonded partners (C=O, C#N, C=[N+]) & small alkyl arms on kept N/O/S
    for idx in list(atoms):
        a = mol.GetAtomWithIdx(idx)
        for nb in a.GetNeighbors():
            b = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
            if b is not None and b.GetBondTypeAsDouble() >= 2.0 and nb.GetDegree() <= 2:
                atoms.add(nb.GetIdx())
            # Keep short acyclic alkyl branches (e.g., both Et arms of -NEt2 or Me on [N+])
            if a.GetAtomicNum() in (7, 8, 16) and not nb.IsInRing() and nb.GetAtomicNum() == 6:
                if nb.GetDegree() <= 2:
                    atoms.add(nb.GetIdx())
                    for nb2 in nb.GetNeighbors():
                        if nb2.GetIdx() != idx and not nb2.IsInRing() and nb2.GetDegree() == 1:
                            atoms.add(nb2.GetIdx())
    # Re-close any newly touched rings
    changed = True
    while changed:
        changed = False
        for ring in ring_info:
            rset = set(ring)
            if atoms & rset and not rset.issubset(atoms):
                atoms |= rset
                changed = True
    return atoms


def _extract_clean_submol(
    mol: Chem.Mol,
    highlight_atoms: set[int],
    center_atoms: set[int],
    extra_hops: int = 0,
):
    """Build a ring-complete, valid RDKit submolecule preserving exact highlight atom/bond maps."""
    keep = _expand_to_complete_rings(mol, highlight_atoms, extra_hops=extra_hops)
    bond_ids = [
        b.GetIdx()
        for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in keep and b.GetEndAtomIdx() in keep
    ]
    if not bond_ids:
        # Fallback: include 1-hop neighbors so single-atom hits render with context
        keep = _expand_to_complete_rings(mol, highlight_atoms, extra_hops=1)
        bond_ids = [
            b.GetIdx()
            for b in mol.GetBonds()
            if b.GetBeginAtomIdx() in keep and b.GetEndAtomIdx() in keep
        ]
    amap: dict[int, int] = {}
    sub = Chem.PathToSubmol(mol, bond_ids, atomMap=amap)
    try:
        Chem.SanitizeMol(sub)
    except Exception:
        try:
            sub = Chem.RWMol(sub)
            for a in sub.GetAtoms():
                if a.GetIsAromatic():
                    a.SetNoImplicit(False)
            Chem.SanitizeMol(sub, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass

    hi_a = [amap[a] for a in highlight_atoms if a in amap]
    ctr_a = [amap[a] for a in center_atoms if a in amap]
    hi_b = [
        b.GetIdx()
        for b in sub.GetBonds()
        if b.GetBeginAtomIdx() in hi_a and b.GetEndAtomIdx() in hi_a
    ]
    return sub, hi_a, ctr_a, hi_b


def _render_submol_png(
    submol: Chem.Mol,
    hi_atoms: list[int],
    ctr_atoms: list[int],
    hi_bonds: list[int],
    is_fast: bool,
    width: int = 460,
    height: int = 270,
) -> Image.Image:
    """Render a crisp 2D chemical substructure with soft pastel Fast/Slow highlights."""
    m = Chem.Mol(submol)
    rdDepictor.Compute2DCoords(m)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.highlightBondWidthMultiplier = 10
    opts.padding = 0.14
    opts.addStereoAnnotation = False
    opts.clearBackground = True
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))

    # Soft pastel highlight tint keeps black single/double/triple bonds crisp without double-line artifacts
    soft_col = (0.78, 0.92, 0.98) if is_fast else (0.99, 0.82, 0.80)
    strong_col = (0.44, 0.78, 0.93) if is_fast else (0.95, 0.56, 0.52)
    bond_col = (0.76, 0.91, 0.97) if is_fast else (0.99, 0.80, 0.78)

    atom_cols = {a: soft_col for a in hi_atoms}
    for a in ctr_atoms:
        atom_cols[a] = strong_col
    bond_cols = {b: bond_col for b in hi_bonds}
    atom_rads = {a: 0.34 if a in ctr_atoms else 0.27 for a in hi_atoms}

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        m,
        highlightAtoms=hi_atoms,
        highlightBonds=hi_bonds,
        highlightAtomColors=atom_cols,
        highlightBondColors=bond_cols,
        highlightAtomRadii=atom_rads,
    )
    drawer.FinishDrawing()
    import io

    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def _ap_pair_label(mol: Chem.Mol, dm: np.ndarray, a1: int, a2: int) -> str:
    at1, at2 = mol.GetAtomWithIdx(a1), mol.GetAtomWithIdx(a2)
    dist = int(dm[a1, a2])
    s1 = f"{at1.GetSymbol()}{'a' if at1.GetIsAromatic() else ''}(d{at1.GetDegree()})"
    s2 = f"{at2.GetSymbol()}{'a' if at2.GetIsAromatic() else ''}(d{at2.GetDegree()})"
    return f"{min(s1, s2)}-[{dist}]-{max(s1, s2)}"


def _select_bit_example(
    fp_name: str,
    bit_id: int,
    mols: list,
    bitinfos: list[dict],
    times: np.ndarray,
    prefer_fast: bool,
    dominant_frag: str = "",
):
    """Pick the cleanest representative molecule matching the bit's dominant chemical motif."""
    if fp_name == "AP":
        cands = []
        for i, (m, bi) in enumerate(zip(mols, bitinfos)):
            if bit_id not in bi:
                continue
            dm = Chem.GetDistanceMatrix(m)
            aligned = (times[i] <= 60.0) if prefer_fast else (times[i] > 60.0)
            for a1, a2 in bi[bit_id]:
                lbl = _ap_pair_label(m, dm, a1, a2)
                if dominant_frag and lbl != dominant_frag:
                    continue
                cands.append((0 if aligned else 1, m.GetNumAtoms(), i, a1, a2))
        if not cands:
            for i, (m, bi) in enumerate(zip(mols, bitinfos)):
                if bit_id in bi:
                    a1, a2 = bi[bit_id][0]
                    cands.append((0, m.GetNumAtoms(), i, a1, a2))
        cands.sort()
        _, _, rep_i, a1, a2 = cands[0]
        m = mols[rep_i]
        path = set(Chem.GetShortestPath(m, a1, a2))
        return rep_i, path, {a1, a2}, 0

    # Morgan (ECFP4 / FCFP4): match dominant fragment & avoid charged [O+] when illustrating neutral o(c)c
    cands = []
    avoid_oxonium = "o" in dominant_frag and "[o+]" not in dominant_frag
    for i, (m, bi) in enumerate(zip(mols, bitinfos)):
        if bit_id not in bi:
            continue
        aligned = (times[i] <= 60.0) if prefer_fast else (times[i] > 60.0)
        has_oxonium = any(a.GetAtomicNum() == 8 and a.GetFormalCharge() > 0 for a in m.GetAtoms())
        for atom_idx, rad in bi[bit_id]:
            if rad == 0:
                a = m.GetAtomWithIdx(atom_idx)
                lbl = f"{a.GetSymbol()}(d{a.GetDegree()},ar{int(a.GetIsAromatic())},q{a.GetFormalCharge()})"
            else:
                env = Chem.FindAtomEnvironmentOfRadiusN(m, rad, atom_idx)
                amap: dict[int, int] = {}
                submol = Chem.PathToSubmol(m, env, atomMap=amap)
                try:
                    lbl = Chem.MolToSmiles(submol, rootedAtAtom=amap[atom_idx], canonical=True)
                except Exception:
                    lbl = Chem.MolToSmiles(submol, canonical=True)
            frag_match = (not dominant_frag) or (lbl == dominant_frag)
            ox_pen = 1 if (avoid_oxonium and has_oxonium) else 0
            cands.append((0 if frag_match else 1, ox_pen, 0 if aligned else 1, -rad, m.GetNumAtoms(), i, atom_idx, rad))
    cands.sort()
    _, _, _, _, _, rep_i, atom_idx, rad = cands[0]
    m = mols[rep_i]
    if rad == 0:
        env_atoms = {atom_idx} | {nb.GetIdx() for nb in m.GetAtomWithIdx(atom_idx).GetNeighbors()}
    else:
        env = Chem.FindAtomEnvironmentOfRadiusN(m, rad, atom_idx)
        env_atoms = {atom_idx}
        for b_idx in env:
            b = m.GetBondWithIdx(b_idx)
            env_atoms.add(b.GetBeginAtomIdx())
            env_atoms.add(b.GetEndAtomIdx())
    # Give radius-1 bits 1 extra context hop so gem-Me2 / conjugated nitrile scaffolds are clearly visible
    extra_hops = 1 if rad <= 1 else 0
    return rep_i, env_atoms, {atom_idx}, extra_hops


def build_panel_f_catalog(
    mols: list,
    bitinfos: dict[str, list[dict]],
    fp_df: pd.DataFrame,
    qc_df: pd.DataFrame,
    fg_freq_df: pd.DataFrame,
    smiles_list: list[str],
    graph_ids: list[str],
    times: np.ndarray,
) -> tuple[list[dict], pd.DataFrame]:
    """Build the 16 chemically verified substructure cards (4 ECFP4 + 4 FCFP4 + 4 AP + 4 QC/GNN)."""
    fp_lookup = fp_df.set_index("feature")
    cards: list[dict] = []

    # 1. ECFP4 (2 Fast + 2 Slow high-SHAP chemically distinct bits)
    ecfp_specs = [
        ("ECFP4", 1897, "N-Alkyl Pyridinium+", "c(c(c)C)[n+](c)C"),
        ("ECFP4", 2047, "N,N-Diethylaniline Donor", "Ar-N(Et)2"),
        ("ECFP4", 1052, "gem-Me2 Iminium Core", "C(C)(C)=[N+]"),
        ("ECFP4", 1604, "Neutral Heteroaryl Ether", "o(c)c (Coumarin/Furan)"),
    ]
    # 2. FCFP4 (2 Fast + 2 Slow high-SHAP pharmacophore bits)
    fcfp_specs = [
        ("FCFP4", 1018, "Aryl Trisubst. Alkene", "C(=C)(C)Ar"),
        ("FCFP4", 675, "Conjugated Nitrile", "C=C-C#N / Malononitrile"),
        ("FCFP4", 1045, "3,3-Me2-Indolium Motif", "C(C=C)(=[N+])C(Me)2Ar"),
        ("FCFP4", 534, "Benzopyranone Junction", "Coumarin c(cc)(oc)cc"),
    ]
    # 3. AtomPair (2 Fast + 2 Slow top 2D topological distance pairs)
    ap_specs = [
        ("AP", 1380, "Alkyl CH3 —[9]— Ar-C", "9-bond donor-to-core span"),
        ("AP", 1341, "Alkyl CH2 —[9]— Fused Ar", "9-bond chain-to-ring span"),
        ("AP", 632, "Ar-C —[13]— N (Long Span)", "13-bond extended scaffold"),
        ("AP", 1276, "Ar-C —[3]— Ring Oxygen", "3-bond heteroaryl O motif"),
    ]

    for group_name, specs in [("ECFP4", ecfp_specs), ("FCFP4", fcfp_specs), ("AtomPair", ap_specs)]:
        for fp_name, bid, title, chem_note in specs:
            key = f"{fp_name}_{bid}"
            row = fp_lookup.loc[key]
            is_fast = bool(row["fixed_delta_on_off"] >= 0)
            dom_frag = str(row["canonical_fragment"])
            rep_i, hi_set, ctr_set, extra_hops = _select_bit_example(
                fp_name, bid, mols, bitinfos[fp_name], times, prefer_fast=is_fast, dominant_frag=dom_frag
            )
            sub, hi_a, ctr_a, hi_b = _extract_clean_submol(
                mols[rep_i], hi_set, ctr_set, extra_hops=extra_hops
            )
            img = _render_submol_png(sub, hi_a, ctr_a, hi_b, is_fast=is_fast)
            subtitle = (
                f"{key} | ΔSHAP={row['fixed_delta_on_off']:+.3f} | "
                f"F:{int(row['n_fast'])}/S:{int(row['n_slow'])} (med {row['median_time_on_s']:.0f}s)"
            )
            cards.append(
                dict(
                    group=group_name,
                    feature=key,
                    title=title,
                    chem_note=chem_note,
                    subtitle=subtitle,
                    direction="Fast (+)" if is_fast else "Slow (-)",
                    is_fast=is_fast,
                    metric_value=float(row["fixed_delta_on_off"]),
                    n_on=int(row["n_on"]),
                    n_fast=int(row["n_fast"]),
                    n_slow=int(row["n_slow"]),
                    median_time_s=float(row["median_time_on_s"]),
                    representative_graph_id=graph_ids[rep_i],
                    representative_smiles=smiles_list[rep_i],
                    image=img,
                )
            )

    # 4. QC10 & D-MPNN IG Key Functional Motifs (2 Fast + 2 Slow verified SMARTS)
    fg_lookup = fg_freq_df.set_index("functional_group")
    qc_lookup = qc_df.set_index("feature")
    gnn_specs = [
        (
            "Carboxylic Acid (-COOH)",
            "[CX3](=O)[OX2H1]",
            "Carboxylic Acid (-COOH)",
            True,
            f"QC10 w={qc_lookup.loc['mol_has_cooh', 'fixed_weight']:+.2f} | "
            f"F:{int(fg_lookup.loc['Carboxylic Acid (-COOH)', 'n_fast'])}/"
            f"S:{int(fg_lookup.loc['Carboxylic Acid (-COOH)', 'n_slow'])} "
            f"(med {fg_lookup.loc['Carboxylic Acid (-COOH)', 'median_time_s']:.0f}s)",
        ),
        (
            "Cationic Pyridinium / Quinolinium",
            "[n+;r6]1ccccc1",
            "Cationic Quinolinium+",
            True,
            f"Charge w={qc_lookup.loc['mol_formal_charge', 'fixed_weight']:+.2f} | "
            f"F:{int(fg_lookup.loc['Cationic Pyridinium / Quinolinium', 'n_fast'])}/"
            f"S:{int(fg_lookup.loc['Cationic Pyridinium / Quinolinium', 'n_slow'])} "
            f"(med {fg_lookup.loc['Cationic Pyridinium / Quinolinium', 'median_time_s']:.0f}s)",
        ),
        (
            "Phenolic Hydroxyl (Ar-OH)",
            "[OX2H1][c]",
            "Phenolic Hydroxyl (Ar-OH)",
            False,
            f"QC10 w={qc_lookup.loc['mol_has_aroh', 'fixed_weight']:+.2f} | "
            f"F:{int(fg_lookup.loc['Phenolic Hydroxyl (Ar-OH)', 'n_fast'])}/"
            f"S:{int(fg_lookup.loc['Phenolic Hydroxyl (Ar-OH)', 'n_slow'])} "
            f"(med {fg_lookup.loc['Phenolic Hydroxyl (Ar-OH)', 'median_time_s']:.0f}s)",
        ),
        (
            "Sulfonate / Zwitterion (-SO3-)",
            "[SX4](=O)(=O)[O-,OH]",
            "Sulfonate Tail (-SO3-)",
            False,
            f"IG-Top Motif | "
            f"F:{int(fg_lookup.loc['Sulfonate / Zwitterion (-SO3-)', 'n_fast'])}/"
            f"S:{int(fg_lookup.loc['Sulfonate / Zwitterion (-SO3-)', 'n_slow'])} "
            f"(med {fg_lookup.loc['Sulfonate / Zwitterion (-SO3-)', 'median_time_s']:.0f}s)",
        ),
    ]
    for fg_name, smarts, title, is_fast, subtitle in gnn_specs:
        patt = Chem.MolFromSmarts(smarts)
        cands = []
        for i, m in enumerate(mols):
            ms = m.GetSubstructMatches(patt)
            if not ms:
                continue
            aligned = (times[i] <= 60.0) if is_fast else (times[i] > 60.0)
            # For -COOH, prefer aromatic benzoic-acid probes for clean ring context
            ar_pref = 0
            if fg_name == "Carboxylic Acid (-COOH)":
                c_idx = ms[0][0]
                is_ar = any(nb.GetIsAromatic() for nb in m.GetAtomWithIdx(c_idx).GetNeighbors())
                ar_pref = 0 if is_ar else 1
            cands.append((0 if aligned else 1, ar_pref, m.GetNumAtoms(), i, ms[0]))
        cands.sort()
        rep_i, match_tup = cands[0][3], cands[0][4]
        hi_set = set(match_tup)
        sub, hi_a, ctr_a, hi_b = _extract_clean_submol(
            mols[rep_i], hi_set, hi_set, extra_hops=1
        )
        img = _render_submol_png(sub, hi_a, ctr_a, hi_b, is_fast=is_fast)
        row = fg_lookup.loc[fg_name]
        cards.append(
            dict(
                group="QC10 & D-MPNN Motifs",
                feature=fg_name,
                title=title,
                chem_note=smarts,
                subtitle=subtitle,
                direction="Fast (+)" if is_fast else "Slow (-)",
                is_fast=is_fast,
                metric_value=float(row["diff_pct"]),
                n_on=int(row["n_total"]),
                n_fast=int(row["n_fast"]),
                n_slow=int(row["n_slow"]),
                median_time_s=float(row["median_time_s"]),
                representative_graph_id=graph_ids[rep_i],
                representative_smiles=smiles_list[rep_i],
                image=img,
            )
        )

    catalog_df = pd.DataFrame([{k: v for k, v in c.items() if k != "image"} for c in cards])
    return cards, catalog_df


# ---------------------------------------------------------------------------
# Publication-Grade Matplotlib Plotting Helpers
# ---------------------------------------------------------------------------


def _draw_beeswarm_ax(
    ax: plt.Axes,
    shap_mat: np.ndarray,
    feat_mat: np.ndarray,
    feat_names: list[str],
    title: str,
    max_display: int = 16,
    seed: int = 42,
    xlabel: str = "SHAP value (→ Faster response)",
    show_cbar: bool = True,
):
    """Draw a crisp publication-quality SHAP beeswarm plot directly onto an Axes."""
    rng = np.random.default_rng(seed)
    order = np.argsort(-np.abs(shap_mat).mean(axis=0))[:max_display]
    cmap = plt.get_cmap("coolwarm")
    n_pts = shap_mat.shape[0]

    ax.axvline(0.0, color="#666666", lw=0.9, ls="--", zorder=1)
    for row_idx, col_idx in enumerate(order):
        sv = shap_mat[:, col_idx]
        fv = feat_mat[:, col_idx].astype(np.float64)
        vmin, vmax = np.percentile(fv, 2), np.percentile(fv, 98)
        if vmax - vmin <= 1e-12:
            norm_fv = np.full(n_pts, 0.5)
        else:
            norm_fv = np.clip((fv - vmin) / (vmax - vmin), 0.0, 1.0)
        # Density-aware vertical jitter (clean beeswarm packing)
        nbins = 28
        lo, hi = float(sv.min()), float(sv.max())
        if hi - lo <= 1e-12:
            jitter = rng.uniform(-0.18, 0.18, size=n_pts)
        else:
            bins = np.floor((sv - lo) / (hi - lo + 1e-12) * nbins).astype(int)
            jitter = np.zeros(n_pts, dtype=np.float64)
            for b in np.unique(bins):
                idxs = np.flatnonzero(bins == b)
                k = len(idxs)
                if k == 1:
                    jitter[idxs] = 0.0
                else:
                    spread = min(0.32, 0.045 * np.sqrt(k))
                    # Alternating symmetric vertical packing
                    pos = np.linspace(-spread, spread, k)
                    rng.shuffle(pos)
                    jitter[idxs] = pos
        ax.scatter(
            sv,
            row_idx + jitter,
            c=cmap(norm_fv),
            s=11,
            alpha=0.82,
            edgecolors="none",
            rasterized=False,
            zorder=3,
        )

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feat_names[i] for i in order], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=8.0)
    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if show_cbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.032, pad=0.02, aspect=26)
        cbar.set_ticks([0.05, 0.95])
        cbar.set_ticklabels(["Low", "High"])
        cbar.ax.tick_params(labelsize=6.8, length=0)
        cbar.outline.set_visible(False)


def _draw_panel_b_ax(ax: plt.Axes, fg_ig_df: pd.DataFrame, top_n: int = 15):
    """Panel B: Top Functional Group Contributions (D-MPNN Integrated Gradients)."""
    top = fg_ig_df.head(top_n)
    colors = plt.get_cmap("viridis")(np.linspace(0.22, 0.88, len(top)))
    y = np.arange(len(top))
    ax.barh(y, top["mean_sum_abs_ig"].to_numpy(), color=colors, edgecolor="none", height=0.74)
    labels = [f"{r['functional_group']} (n={int(r['n_molecules'])})" for _, r in top.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Group |IG| Contribution", fontsize=8.3)
    ax.set_title("Top Functional Group Contributions\n(D-MPNN Integrated Gradients)", fontsize=9.2, fontweight="bold", pad=6)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#ebebeb", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_panel_c_ax(ax: plt.Axes, feat_df: pd.DataFrame, top_n: int = 20):
    """Panel C: Top 20 SE(3)-Invariant Important Features (D-MPNN Integrated Gradients)."""
    top = feat_df.head(top_n)
    colors = plt.get_cmap("RdYlGn_r")(np.linspace(0.12, 0.88, len(top)))
    y = np.arange(len(top))
    ax.barh(y, top["mean_abs_net_ig"].to_numpy(), color=colors, edgecolor="none", height=0.74)
    tag_map = {"Node": "N", "Edge": "E", "Global": "G"}
    labels = [f"[{tag_map[r['category']]}] {r['label']}" for _, r in top.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |Net IG| Score (SE(3)-Invariant)", fontsize=8.3)
    ax.set_title("Top 20 Important Features\n(D-MPNN IG; No Raw x/y/z)", fontsize=9.2, fontweight="bold", pad=6)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#ebebeb", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_panel_d_ax(ax: plt.Axes, elem_df: pd.DataFrame):
    """Panel D: Heavy-Atom Element Importance (avg |atom IG| per all atoms)."""
    colors = plt.get_cmap("plasma")(np.linspace(0.20, 0.85, len(elem_df)))
    y = np.arange(len(elem_df))
    vals = elem_df["mean_abs_ig"].to_numpy()
    ax.barh(y, vals, color=colors, edgecolor="none", height=0.68)
    labels = [f"{r['element']} (n={int(r['n_atoms'])})" for _, r in elem_df.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Avg |Atom IG| per All Atoms", fontsize=8.3)
    ax.set_title("Element Importance\n(Avg per All Atoms, D-MPNN IG)", fontsize=9.2, fontweight="bold", pad=6)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#ebebeb", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_panel_e_ax(ax: plt.Axes, fg_freq_df: pd.DataFrame, n_fast: int, n_slow: int, top_n: int = 15):
    """Panel E: Key Substructure Occurrence Frequency Distribution (Fast vs Slow)."""
    # Show the 15 most prevalent probe functional groups (by max of Fast/Slow frequency) so
    # both Fast-enriched (-COOH, Pyridinium+) and Slow-enriched (-SO3-, Ar-OH) motifs appear.
    sub = fg_freq_df[fg_freq_df["n_total"] >= 4].copy()
    sub["_max_pct"] = np.maximum(sub["fast_freq_pct"], sub["slow_freq_pct"])
    sub = sub.sort_values(["_max_pct", "n_total"], ascending=[False, False]).head(top_n)
    y = np.arange(len(sub))
    h = 0.36
    ax.barh(y - h / 2, sub["fast_freq_pct"].to_numpy(), height=h, color="#1f77b4", label=f"Fast ≤60 s (n={n_fast})")
    ax.barh(y + h / 2, sub["slow_freq_pct"].to_numpy(), height=h, color="#d62728", label=f"Slow >60 s (n={n_slow})")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["functional_group"].tolist(), fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Substructure Occurrence Frequency (%)", fontsize=8.3)
    ax.set_title("Key Substructure Frequency Distribution\n(125 Unique Probes: Fast vs Slow)", fontsize=9.2, fontweight="bold", pad=6)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#ebebeb", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_panel_f_grid(fig: plt.Figure, outer_spec, cards: list[dict]):
    """Panel F: 4-family grid of chemically verified RDKit substructures with dedicated group headers."""
    groups = [
        ("ECFP4", "ECFP4 — Circular Topological Environments"),
        ("FCFP4", "FCFP4 — Pharmacophore Feature Environments"),
        ("AtomPair", "AtomPair — 2D Topological Distance Motifs"),
        ("QC10 & D-MPNN Motifs", "QC10 & D-MPNN — Key Electronic / Steric Motifs"),
    ]
    outer_2x2 = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer_spec, wspace=0.055, hspace=0.14
    )
    for g_idx, (g_key, g_title) in enumerate(groups):
        r_g, c_g = divmod(g_idx, 2)
        g_cards = [c for c in cards if c["group"] == g_key]

        # Outer box border
        box_ax = fig.add_subplot(outer_2x2[r_g, c_g])
        box_ax.set_xticks([])
        box_ax.set_yticks([])
        box_ax.patch.set_facecolor("#f9fbfd")
        for sp in box_ax.spines.values():
            sp.set_edgecolor("#b4c2d4")
            sp.set_linewidth(1.15)

        # Dedicated header strip + 2x2 card area inside each group box (zero title collision!)
        box_split = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer_2x2[r_g, c_g], height_ratios=[0.11, 0.89], hspace=0.06
        )
        hdr_ax = fig.add_subplot(box_split[0, 0])
        hdr_ax.set_xticks([])
        hdr_ax.set_yticks([])
        hdr_ax.patch.set_facecolor("#e8eef6")
        for sp in hdr_ax.spines.values():
            sp.set_edgecolor("#b4c2d4")
            sp.set_linewidth(0.8)
        hdr_ax.text(
            0.02,
            0.5,
            g_title,
            transform=hdr_ax.transAxes,
            fontsize=9.8,
            fontweight="bold",
            va="center",
            ha="left",
            color="#172a45",
        )

        # Sub-grid padded cleanly inside the box
        card_wrap = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=box_split[1, 0], width_ratios=[0.025, 0.95, 0.025], wspace=0.0
        )
        card_vwrap = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=card_wrap[0, 1], height_ratios=[0.03, 0.92, 0.05], hspace=0.0
        )
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=card_vwrap[1, 0], wspace=0.08, hspace=0.38
        )
        for idx, card in enumerate(g_cards[:4]):
            rr, cc = divmod(idx, 2)
            ax = fig.add_subplot(inner[rr, cc])
            ax.imshow(card["image"])
            ax.set_xticks([])
            ax.set_yticks([])
            border_col = "#1f78b4" if card["is_fast"] else "#d9483b"
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.25)
            badge = "[Fast +]" if card["is_fast"] else "[Slow -]"
            ax.set_title(
                f"{badge} {card['title']}",
                fontsize=8.3,
                fontweight="bold",
                color="#124e78" if card["is_fast"] else "#9e1c1c",
                pad=3.0,
            )
            ax.set_xlabel(card["subtitle"], fontsize=6.9, color="#2e2e2e", labelpad=2.5)


def save_individual_and_composite_figures(
    out_dir: Path,
    qc_fix: np.ndarray,
    qc_nes: np.ndarray,
    x_qc: np.ndarray,
    qc_oof_agree: list[str],
    fp_fix_all: np.ndarray,
    fp_nes_all: np.ndarray,
    fp_x_all: np.ndarray,
    fp_names_all: list[str],
    fg_ig_df: pd.DataFrame,
    gnn_feat_df: pd.DataFrame,
    gnn_elem_df: pd.DataFrame,
    fg_freq_df: pd.DataFrame,
    cards: list[dict],
    n_fast: int,
    n_slow: int,
):
    """Save crisp 300 DPI individual panels (A-F) and the unified composite manuscript figure."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )

    # Combine QC10 + all FP bits for A1 (fixed_mix) and A2 (nested_mix)
    qc_nice = [QC_LABELS[c] for c in QC]
    qc_nice_oof = [f"{QC_LABELS[c]} [{ag}]" for c, ag in zip(QC, qc_oof_agree)]
    all_names = qc_nice + fp_names_all
    all_fix = np.hstack([qc_fix, fp_fix_all])
    all_nes = np.hstack([qc_nes, fp_nes_all])
    all_x = np.hstack([x_qc, fp_x_all])

    # --- Individual Panel A (2x2 SHAP Beeswarm) ---
    fig_a, axes_a = plt.subplots(2, 2, figsize=(13.2, 10.2), dpi=300)
    _draw_beeswarm_ax(
        axes_a[0, 0], all_fix, all_x, all_names,
        "fixed_mix — Top 16 Overall Features (QC10 + FP)", max_display=16, seed=42,
    )
    _draw_beeswarm_ax(
        axes_a[0, 1], all_nes, all_x, all_names,
        "nested_mix — Top 16 Overall Features (RBF QC10 + FP)", max_display=16, seed=43,
    )
    _draw_beeswarm_ax(
        axes_a[1, 0], qc_fix, x_qc, qc_nice_oof,
        "fixed_mix — All 10 QC10 Descriptors (Exact Linear; [5-Fold Sign])", max_display=10, seed=44,
    )
    _draw_beeswarm_ax(
        axes_a[1, 1], fp_fix_all, fp_x_all, fp_names_all,
        "fixed_mix — Top 16 Structural Fingerprint Bits", max_display=16, seed=45,
    )
    fig_a.tight_layout(w_pad=2.0, h_pad=2.0)
    fig_a.savefig(out_dir / "panel_A_shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close(fig_a)

    # --- Individual Panels B, C, D, E ---
    for fname, figsize, drawer in [
        ("panel_B_functional_groups.png", (6.8, 5.8), lambda ax: _draw_panel_b_ax(ax, fg_ig_df)),
        ("panel_C_feature_importance.png", (6.8, 6.2), lambda ax: _draw_panel_c_ax(ax, gnn_feat_df)),
        ("panel_D_element_importance.png", (6.0, 4.2), lambda ax: _draw_panel_d_ax(ax, gnn_elem_df)),
        ("panel_E_substructure_freq.png", (7.0, 5.6), lambda ax: _draw_panel_e_ax(ax, fg_freq_df, n_fast, n_slow)),
    ]:
        fig, ax = plt.subplots(figsize=figsize, dpi=300)
        drawer(ax)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --- Individual Panel F (Extracted Substructures) ---
    fig_f = plt.figure(figsize=(17.5, 10.6), dpi=300, facecolor="white")
    gs_f = gridspec.GridSpec(1, 1, figure=fig_f, left=0.02, right=0.98, top=0.935, bottom=0.062)
    _draw_panel_f_grid(fig_f, gs_f[0, 0], cards)
    fast_patch = mpatches.Patch(facecolor="#c7eaf7", edgecolor="#1f78b4", lw=1.4, label="Fast-Promoting Substructure (+SHAP / ≤60 s enriched)")
    slow_patch = mpatches.Patch(facecolor="#fdd1cc", edgecolor="#d9483b", lw=1.4, label="Slow-Promoting Substructure (−SHAP / >60 s enriched)")
    fig_f.legend(
        handles=[fast_patch, slow_patch],
        loc="lower center",
        ncol=2,
        fontsize=9.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig_f.suptitle(
        "Extracted Characteristic Chemical Substructures from Top SHAP Bits & D-MPNN Motifs",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    fig_f.savefig(out_dir / "panel_F_extracted_substructures.png", dpi=300, bbox_inches="tight")
    plt.close(fig_f)

    # --- Unified Multi-Panel Manuscript Figure (Panels A-F mirroring reference layout) ---
    fig = plt.figure(figsize=(27.5, 24.0), dpi=300, facecolor="white")
    root_gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.08, 0.98], hspace=0.11,
        left=0.105, right=0.988, top=0.968, bottom=0.032,
    )

    # Top block: Left = Panel A (2x2 SHAP), Middle = Panel B (top) + D (bottom), Right = Panel C (top) + E (bottom)
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=root_gs[0, 0], width_ratios=[1.92, 0.86, 0.88], wspace=0.58
    )
    a_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=top_gs[0, 0], wspace=0.95, hspace=0.30)
    ax_a1 = fig.add_subplot(a_gs[0, 0])
    ax_a2 = fig.add_subplot(a_gs[0, 1])
    ax_a3 = fig.add_subplot(a_gs[1, 0])
    ax_a4 = fig.add_subplot(a_gs[1, 1])
    _draw_beeswarm_ax(
        ax_a1, all_fix, all_x, all_names,
        "fixed_mix — Top 15 Features", max_display=15, seed=42, show_cbar=False,
    )
    _draw_beeswarm_ax(
        ax_a2, all_nes, all_x, all_names,
        "nested_mix — Top 15 Features", max_display=15, seed=43, show_cbar=True,
    )
    _draw_beeswarm_ax(
        ax_a3, qc_fix, x_qc, qc_nice_oof,
        "fixed_mix — QC10 (Exact; 5-Fold Sign)", max_display=10, seed=44, show_cbar=False,
    )
    _draw_beeswarm_ax(
        ax_a4, fp_fix_all, fp_x_all, fp_names_all,
        "fixed_mix — Top 15 FP Bits", max_display=15, seed=45, show_cbar=True,
    )

    mid_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0, 1], height_ratios=[1.35, 0.85], hspace=0.30)
    ax_b = fig.add_subplot(mid_gs[0, 0])
    ax_d = fig.add_subplot(mid_gs[1, 0])
    _draw_panel_b_ax(ax_b, fg_ig_df, top_n=15)
    _draw_panel_d_ax(ax_d, gnn_elem_df)

    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top_gs[0, 2], height_ratios=[1.25, 0.95], hspace=0.30)
    ax_c = fig.add_subplot(right_gs[0, 0])
    ax_e = fig.add_subplot(right_gs[1, 0])
    _draw_panel_c_ax(ax_c, gnn_feat_df, top_n=20)
    _draw_panel_e_ax(ax_e, fg_freq_df, n_fast, n_slow, top_n=15)

    # Bottom block: Panel F (full width from left=0.03 to right=0.988 for maximum chemical clarity)
    bot_gs = gridspec.GridSpec(
        1, 1, figure=fig, left=0.032, right=0.988, top=0.455, bottom=0.036
    )
    _draw_panel_f_grid(fig, bot_gs[0, 0], cards)

    # Bold Panel Labels A - F positioned dynamically from subplot bounding boxes (zero overlap!)
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    pos_d = ax_d.get_position()
    pos_e = ax_e.get_position()
    panel_coords = [
        ("A", 0.008, 0.986),
        ("B", pos_b.x0 - 0.095, 0.986),
        ("C", pos_c.x0 - 0.072, 0.986),
        ("D", pos_d.x0 - 0.048, pos_d.y1 + 0.036),
        ("E", pos_e.x0 - 0.088, pos_e.y1 + 0.036),
        ("F", 0.008, 0.468),
    ]
    for letter, x_pos, y_pos in panel_coords:
        fig.text(x_pos, y_pos, letter, fontsize=22, fontweight="bold", va="top", ha="left", color="#111111")

    fig.legend(
        handles=[fast_patch, slow_patch],
        loc="lower center",
        ncol=2,
        fontsize=11.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )

    fig.savefig(out_dir / "response_time_interpretability_full.png", dpi=300)
    fig.savefig(out_dir / "response_time_interpretability_full.svg")
    plt.close(fig)


def run_explain(
    out_dir: Path = DEFAULT_OUT,
    n_antithetic_pairs: int = 4,
    ig_steps: int = 128,
    seed: int = 42,
    save_figures: bool = True,
) -> dict:
    """Execute the full response-time SHAP, IG, and substructure extraction pipeline."""
    warnings.filterwarnings("ignore", message="The usage of .*scatter.* can be accelerated.*")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, data, first, _, smiles, graph_ids, canon, fold_unique = load_unique_dataset()
    times = data.times
    y_fast = times <= 60.0
    n_fast, n_slow = int(y_fast.sum()), int((~y_fast).sum())

    fit_fix, smi_fix = read_kernel(FOLDER / "original_fixed_mix.npz")
    fit_nes, smi_nes = read_kernel(FOLDER / "original_nested_mix.npz")
    if smiles != smi_fix or smiles != smi_nes:
        raise ValueError("Exported model SMILES order does not match dataset canonical order")

    mols, mats, bitinfos = build_fingerprints(smiles)

    # 1. Exact QC10 SHAP (fixed_mix linear, nested_mix exact 2^10 RBF, and 5-fold scaffold OOF)
    qc_fix, f_qc_fix, err_qc_fix, w_fix = exact_linear_qc_shap(fit_fix, data.x)
    qc_nes, f_qc_nes, err_qc_nes = exact_rbf_qc_shap(fit_nes, data.x)
    qc_oof, oof_weights = oof_linear_qc_shap(data, fold_unique)

    qc_rows = []
    qc_oof_agree = []
    for j, col in enumerate(QC):
        r_fix = float(spearmanr(data.x[:, j], qc_fix[:, j]).statistic)
        r_nes = float(spearmanr(data.x[:, j], qc_nes[:, j]).statistic)
        w_m = float(oof_weights[:, j].mean())
        w_s = float(oof_weights[:, j].std())
        agree = int(np.sum(np.sign(oof_weights[:, j]) == np.sign(w_fix[j])))
        qc_oof_agree.append(f"{agree}/{len(oof_weights)}")
        qc_rows.append(
            dict(
                feature=col,
                label=QC_LABELS[col],
                fixed_weight=float(w_fix[j]),
                fixed_mean_abs_shap=float(np.abs(qc_fix[:, j]).mean()),
                fixed_spearman_r=r_fix,
                nested_mean_abs_shap=float(np.abs(qc_nes[:, j]).mean()),
                nested_spearman_r=r_nes,
                oof_mean_abs_shap=float(np.abs(qc_oof[:, j]).mean()),
                oof_weight_mean=w_m,
                oof_weight_std=w_s,
                oof_sign_agree=f"{agree}/{len(oof_weights)}",
                nonzero_count=int((data.x[:, j] != 0).sum()) if col.startswith("mol_") else len(times),
                direction="Fast (+)" if w_fix[j] >= 0 else "Slow (-)",
            )
        )
    qc_df = pd.DataFrame(qc_rows).sort_values("fixed_mean_abs_shap", ascending=False).reset_index(drop=True)
    qc_df.to_csv(out_dir / "qc10_shap_summary.csv", index=False, encoding="utf-8-sig")

    # 2. Exact-efficiency Tanimoto Bit SHAP for ECFP4, FCFP4, AtomPair
    fp_scale = PRIOR_MULTIPLIER * 0.75 / 3.0  # 2.0
    fp_fix: dict[str, np.ndarray] = {}
    fp_nes: dict[str, np.ndarray] = {}
    block_rows = []
    for idx_fp, fp_name in enumerate(("ECFP4", "FCFP4", "AP")):
        sh_f, fv_f, err_f = tanimoto_block_shap(
            mats[fp_name], fit_fix["alpha"], fp_scale, n_antithetic_pairs=n_antithetic_pairs, seed=seed + idx_fp
        )
        sh_n, fv_n, err_n = tanimoto_block_shap(
            mats[fp_name], fit_nes["alpha"], fp_scale, n_antithetic_pairs=n_antithetic_pairs, seed=seed + 10 + idx_fp
        )
        fp_fix[fp_name] = sh_f
        fp_nes[fp_name] = sh_n
        block_rows.append(
            dict(
                block=fp_name,
                fixed_mean_abs_centered=float(np.abs(fv_f - fv_f.mean()).mean()),
                fixed_std=float(fv_f.std()),
                fixed_additivity_err=err_f,
                nested_mean_abs_centered=float(np.abs(fv_n - fv_n.mean()).mean()),
                nested_std=float(fv_n.std()),
                nested_additivity_err=err_n,
            )
        )

    block_rows.append(
        dict(
            block="QC10",
            fixed_mean_abs_centered=float(np.abs(f_qc_fix - f_qc_fix.mean()).mean()),
            fixed_std=float(f_qc_fix.std()),
            fixed_additivity_err=err_qc_fix,
            nested_mean_abs_centered=float(np.abs(f_qc_nes - f_qc_nes.mean()).mean()),
            nested_std=float(f_qc_nes.std()),
            nested_additivity_err=err_qc_nes,
        )
    )

    pred_fix = predict_kernel(fit_fix, data.K, data.x)
    pred_nes = predict_kernel(fit_nes, data.K, data.x)
    tot_fix_shap = sum(fp_fix[k].sum(axis=1) for k in ("ECFP4", "FCFP4", "AP")) + qc_fix.sum(axis=1)
    tot_nes_shap = sum(fp_nes[k].sum(axis=1) for k in ("ECFP4", "FCFP4", "AP")) + qc_nes.sum(axis=1)
    full_err_fix = float(np.max(np.abs(tot_fix_shap + pred_fix.mean() - pred_fix)))
    full_err_nes = float(np.max(np.abs(tot_nes_shap + pred_nes.mean() - pred_nes)))

    # Summarize top 60 bits per fingerprint family (180 total) with exact RDKit fragment environments
    bit_rows = []
    for fp_name in ("ECFP4", "FCFP4", "AP"):
        ma = np.abs(fp_fix[fp_name]).mean(axis=0)
        for bid in np.argsort(-ma)[:60]:
            if ma[bid] <= 1e-8:
                continue
            bit_rows.append(
                describe_bit(
                    fp_name,
                    int(bid),
                    mols,
                    bitinfos[fp_name],
                    smiles,
                    graph_ids,
                    times,
                    mats[fp_name][:, bid],
                    fp_fix[fp_name][:, bid],
                    fp_nes[fp_name][:, bid],
                )
            )
    fp_df = pd.DataFrame(bit_rows).sort_values("fixed_mean_abs_shap", ascending=False).reset_index(drop=True)
    fp_df.to_csv(out_dir / "fp_bit_shap_summary.csv", index=False, encoding="utf-8-sig")

    # 3. D-MPNN SE(3)-invariant Integrated Gradients
    ig_res = compute_dmpnn_ig(first, mols, n_steps=ig_steps)
    ig_res["feat_df"].to_csv(out_dir / "gnn_feature_importance.csv", index=False, encoding="utf-8-sig")
    ig_res["elem_df"].to_csv(out_dir / "gnn_element_importance.csv", index=False, encoding="utf-8-sig")

    block_rows.append(
        dict(
            block="Gated_DMPNN_Residual",
            fixed_mean_abs_centered=np.nan,
            fixed_std=np.nan,
            fixed_additivity_err=np.nan,
            nested_mean_abs_centered=float(np.abs(ig_res["f_actual"] - ig_res["f_actual"].mean()).mean()),
            nested_std=float(ig_res["f_actual"].std()),
            nested_additivity_err=ig_res["completeness_err"],
        )
    )
    pd.DataFrame(block_rows).to_csv(out_dir / "model_block_decomposition.csv", index=False, encoding="utf-8-sig")

    # 4. Functional Group Frequencies (Fast vs Slow) & D-MPNN Group IG
    fg_freq_df, fg_ig_df = compute_functional_group_stats(
        mols, times, ig_res["atom_abs_ig"], ig_res["atom_signed_ig"], ig_res["offsets"]
    )
    fg_freq_df.to_csv(out_dir / "substructure_frequency.csv", index=False, encoding="utf-8-sig")
    fg_ig_df.to_csv(out_dir / "gnn_functional_group_importance.csv", index=False, encoding="utf-8-sig")

    # 5. Per-molecule QC10 SHAP table
    mol_table = pd.DataFrame(
        dict(
            graph_id=graph_ids,
            canonical_smiles=canon,
            response_time_s=times,
            is_fast=y_fast.astype(int),
            fixed_mix_score=pred_fix,
            nested_mix_score=pred_nes,
            gated_score=pred_nes + ig_res["f_actual"],
            gated_graph_delta=ig_res["f_actual"],
        )
    )
    for j, col in enumerate(QC):
        mol_table[f"val_{col}"] = data.x[:, j]
        mol_table[f"shap_fixed_{col}"] = qc_fix[:, j]
        mol_table[f"shap_nested_{col}"] = qc_nes[:, j]
        mol_table[f"shap_oof_{col}"] = qc_oof[:, j]
    mol_table.to_csv(out_dir / "qc10_shap_values.csv", index=False, encoding="utf-8-sig")

    # 6. Panel F Extracted Substructure Catalog & Figures
    cards, catalog_df = build_panel_f_catalog(
        mols, bitinfos, fp_df, qc_df, fg_freq_df, smiles, graph_ids, times
    )
    catalog_df.to_csv(out_dir / "extracted_substructures.csv", index=False, encoding="utf-8-sig")

    # Assemble top 60 candidate FP bits (20 per family) for clean beeswarm labeling
    top_fp_fix_cols = []
    top_fp_nes_cols = []
    top_fp_x_cols = []
    top_fp_names = []
    for _, r in fp_df.head(60).iterrows():
        fn = r["fp_type"]
        bid = int(r["bit_id"])
        top_fp_fix_cols.append(fp_fix[fn][:, bid])
        top_fp_nes_cols.append(fp_nes[fn][:, bid])
        top_fp_x_cols.append(mats[fn][:, bid])
        lbl = BIT_LABELS.get(r["feature"], r["canonical_fragment"][:18])
        top_fp_names.append(f"{r['feature']} ({lbl})")

    if save_figures:
        save_individual_and_composite_figures(
            out_dir=out_dir,
            qc_fix=qc_fix,
            qc_nes=qc_nes,
            x_qc=data.x,
            qc_oof_agree=qc_oof_agree,
            fp_fix_all=np.column_stack(top_fp_fix_cols),
            fp_nes_all=np.column_stack(top_fp_nes_cols),
            fp_x_all=np.column_stack(top_fp_x_cols),
            fp_names_all=top_fp_names,
            fg_ig_df=fg_ig_df,
            gnn_feat_df=ig_res["feat_df"],
            gnn_elem_df=ig_res["elem_df"],
            fg_freq_df=fg_freq_df,
            cards=cards,
            n_fast=n_fast,
            n_slow=n_slow,
        )

    meta = dict(
        n_unique_molecules=len(times),
        n_fast_le_60s=n_fast,
        n_slow_gt_60s=n_slow,
        n_antithetic_pairs=int(n_antithetic_pairs),
        n_shap_paths_per_molecule=int(len(times) * 2 * n_antithetic_pairs),
        ig_steps=int(ig_steps),
        seed=int(seed),
        fixed_qc10_additivity_err=err_qc_fix,
        nested_qc10_additivity_err=err_qc_nes,
        fixed_full_6154_additivity_err=full_err_fix,
        nested_full_6154_additivity_err=full_err_nes,
        gnn_ig_completeness_err=ig_res["completeness_err"],
        gnn_gate_weight=ig_res["w_gate"],
    )
    (out_dir / "explain_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description="SHAP, IG, and substructure extraction for response_hybrid.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pairs", type=int, default=4, help="Antithetic permutation pairs per background molecule.")
    parser.add_argument("--ig-steps", type=int, default=128, help="Integrated Gradients quadrature steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    meta = run_explain(
        out_dir=args.output,
        n_antithetic_pairs=args.pairs,
        ig_steps=args.ig_steps,
        seed=args.seed,
        save_figures=not args.no_figures,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
