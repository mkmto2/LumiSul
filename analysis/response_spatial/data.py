"""Read only prespecified reactant features; keep time and all products out of the inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from lumisul_training.config import ExperimentConfig
from lumisul_training.features.graphs import attach_global_features,load_molecular_graphs
from lumisul_training.features.site_spatial import FEATURES,coordinate_digest,geometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/"molecular_data"
SOURCE = DATA/"dataset_multiwfn_E_curated_stddft_v2.csv"
GRAPHS = DATA/"new_multiwfn_E_curated"
SITES = HERE/"features"/"sites.csv"
CONFIG = ROOT/"configs/dmpnn_response_classification_kinetics.yaml"
SMI = "Pre-binding SMILES"
QC = ["orca_qc_homo_ev","orca_qc_lumo_ev","orca_qc_gap_ev","orca_qc_cdft_mu_ev",
      "orca_qc_cdft_eta_ev","orca_qc_cdft_omega_ev","orca_qc_dipole_debye",
      "mol_formal_charge","mol_has_aroh","mol_has_cooh"]


def load_inputs(source=SOURCE,graph_dir=GRAPHS,sites=SITES):
    cfg = ExperimentConfig.from_yaml(CONFIG)
    df = pd.read_csv(source,usecols=lambda k:k in [SMI,"graph_id",*QC],dtype={"graph_id":str})
    if "graph_id" not in df:
        if Path(source).resolve()!=SOURCE.resolve():
            raise ValueError("A new input table must specify graph_id for each molecule")
        df.insert(0,"graph_id",np.arange(1,len(df)+1).astype(str))
    ids = df.graph_id
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Expected unique graph_id values")
    smiles = df[SMI].to_list()
    can = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles])
    tab = pd.read_csv(sites,dtype={"graph_id":str}).set_index("graph_id",verify_integrity=True).loc[ids]
    if not np.array_equal(can,tab.canonical.to_numpy()):
        raise ValueError("Site features and reactant identities disagree")
    for gid,smi,expected in zip(ids,smiles,tab.geometry_sha256):
        if coordinate_digest(*geometry(smi,graph_dir,gid))!=expected:
            raise ValueError(f"Stale site geometry for graph {gid}. Rebuild site features.")
    g = load_molecular_graphs(graph_dir,ids.tolist(),cfg.gnn,smiles)
    if not all(x.local_status=="matched" for x in g):
        raise ValueError("Molecular graph missing or mismatched")
    qc = df[QC].to_numpy(np.float32)
    site = tab[FEATURES].to_numpy(np.float32)
    if not np.isfinite(qc).all() or not np.isfinite(site).all():
        raise ValueError("Non-finite global features")
    base = attach_global_features(g,qc,QC)
    spatial = attach_global_features(base,site,FEATURES)
    return df,can,base,spatial


def labels():
    values = pd.read_csv(SOURCE,usecols=["Response Time"])["Response Time"].to_numpy(float)
    if not np.isfinite(values).all() or not (values>0).all():
        raise ValueError("All response times must be finite positive seconds")
    return (values<=60).astype(int)
