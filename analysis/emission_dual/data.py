"""Current emission data, pair alignment and outer validation protocols."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from lumisul_training.config import ExperimentConfig
from lumisul_training.data import extract_murcko_scaffold
from lumisul_training.features.graphs import attach_global_features, load_molecular_graphs
from lumisul_training.splits import make_cv_splits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = ROOT / "analysis/dmpnn_E_review/dataset_emission_type_cls.csv"
CONFIG = ROOT / "configs/dmpnn_emission_type_cls_photophysics.yaml"
GRAPHS = ROOT / "molecular_data/new_multiwfn_E_curated"
PRE, POST = "Pre-binding SMILES", "post_can_smiles"
LABELS = {"type": ["Ratiometric","Turn-Off","Turn-On"], "mode": ["Ratiometric","Single-Channel"]}
TARGET = {"type":"emission_type", "mode":"emission_mode_binary"}


def columns():
    cols = list(ExperimentConfig.from_yaml(CONFIG).data.extra_feature_cols)
    if len(set(cols))!=64 or len(cols)!=64 or any(not c.startswith((
        "stddft_", "orca_qc_", "mol_", "post_stddft_", "post_orca_qc_", "post_mol_",
        "delta_stddft_", "delta_orca_", "log_ratio_stddft_", "pre_stddft_")) for c in cols):
        raise ValueError("Expected the 64 computed features")
    return cols


def targets(df, task):
    y = df[TARGET[task]].map(LABELS[task].index).to_numpy(int)
    if set(y) != set(range(len(LABELS[task]))):
        raise ValueError("Incomplete target classes")
    return y


def load_frame():
    from analysis.dmpnn_E_review.run_orca_stddft_post import deprotonate_sulfonic_acids

    df = pd.read_csv(TABLE)
    if not np.array_equal(df.graph_id, np.arange(1,len(df)+1)):
        raise ValueError("Unexpected data row IDs")
    if not np.array_equal(targets(df,"type")!=0, targets(df,"mode")):
        raise ValueError("Conflicting type and mode labels")
    products = df["Post-binding SMILES"].map(lambda s: deprotonate_sulfonic_acids(s)[0])
    if not products.equals(df[POST]):
        raise ValueError("Product graph and normalized product SMILES differ")
    groups = df.joint_mol_group.copy()
    keys = []
    for col in (PRE, POST, "Post-binding SMILES"):
        canonical = df[col].map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
        if groups.groupby(canonical).nunique().max()!=1:
            raise ValueError(f"Shared {col} across groups")
        if col in (PRE, POST):
            keys.append(canonical.map(extract_murcko_scaffold))
    # Connected components under equality of either side's scaffold.
    while True:
        old = groups
        for key in keys:
            if key.isna().any():
                raise ValueError("Missing scaffold")
            groups = groups.groupby(key).transform("min")
        if old.equals(groups):
            break
    df["scaffold_group"] = groups
    return df


def aligned_pairs(pre,post):
    if not pre or len(pre)!=len(post):
        raise ValueError("Unpaired graph list")
    if any(a.graph_id!=b.graph_id for a,b in zip(pre,post)):
        raise ValueError("Reactant/product graph IDs are out of order")
    if len({g.graph_id for g in pre})!=len(pre):
        raise ValueError("Duplicate graph IDs")
    a,b = pre[0], post[0]
    if (a.node_feature_names[:len(b.node_feature_names)]!=b.node_feature_names
            or a.edge_feature_names[:len(b.edge_feature_names)]!=b.edge_feature_names):
        raise ValueError("Incompatible structural features")


def make_graphs(df, graph_dir=GRAPHS):
    cols = columns()
    cfg = ExperimentConfig.from_yaml(CONFIG).gnn
    post_cfg = replace(cfg,use_local_electronic_features=False,use_orbital_pooling=False)
    if df.graph_id.isna().any():
        raise ValueError("Missing graph ID")
    ids = df.graph_id.astype(str).tolist()
    pre = load_molecular_graphs(graph_dir,ids,cfg,df[PRE].tolist())
    post = load_molecular_graphs(None,ids,post_cfg,df[POST].tolist())
    aligned_pairs(pre,post)
    if any(g.local_status!="matched" for g in pre):
        raise ValueError("Reactant graph identity mismatch")
    x = df[cols].to_numpy(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Missing computed descriptors")
    return attach_global_features(pre,x,cols),post


def plans(df):
    for task in LABELS:
        labels = targets(df,task)
        for protocol, name, folds, seeds in (
            ("joint10","joint_mol_group",10,(42,)),
            ("joint5","joint_mol_group",5,(13,47,83)),
            ("scaffold5","scaffold_group",5,(13,47,83))):
            groups = df[name].astype(str).to_numpy()
            for seed in seeds:
                assignment = np.zeros(len(df),int)
                for split in make_cv_splits(labels,groups,folds,"classification",True,seed):
                    tr,te = split.train_idx, split.test_idx
                    if (set(groups[tr]) & set(groups[te]) or (assignment[te]!=0).any()
                            or set(labels[tr]) != set(labels)):
                        raise ValueError("Invalid held-out groups")
                    assignment[te] = split.fold_id
                if not assignment.all():
                    raise ValueError("Incomplete OOF coverage")
                yield task,protocol,seed,assignment
