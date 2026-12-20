"""Join validated path features to aligned reactant graphs by explicit ID and hash."""
import numpy as np
import pandas as pd
from analysis.response_spatial.data import load_inputs,FEATURES,SOURCE,GRAPHS,SITES
from lumisul_training.features.graphs import attach_global_features
from .features import KIN,HERE

WIDTH = len(FEATURES)+len(KIN)


def attach_paths(frame,canon,graphs,sites,kinetics):
    tab = pd.read_csv(kinetics,dtype={"graph_id":str}).set_index("graph_id",verify_integrity=True).loc[frame.graph_id]
    ref = pd.read_csv(sites,dtype={"graph_id":str}).set_index("graph_id",verify_integrity=True).loc[frame.graph_id]
    x = tab[KIN].to_numpy(dtype=np.float32)
    if (not np.array_equal(tab.canonical.to_numpy(),canon) or
            not np.array_equal(tab.geometry_sha256.to_numpy(),ref.geometry_sha256.to_numpy())
            or not (tab.kept>0).all() or not np.isfinite(x).all()):
        raise ValueError("Stale, missing or unvalidated reaction paths")
    return attach_global_features(graphs,x,KIN)


def inputs(source=SOURCE,graphs=GRAPHS,sites=SITES,kinetics=HERE/"kinetics.csv"):
    frame,can,_,base = load_inputs(source,graphs,sites)
    return frame,can,base,attach_paths(frame,can,base,sites,kinetics)
