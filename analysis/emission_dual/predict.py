"""Apply the saved dual/single D-MPNN or calibrated 64-feature kernel/fusion models, no labels required."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
import torch

from analysis.dmpnn_E_review.build_emission_type_dataset import add_reaction_features
from lumisul_training.models.response_fusion import kernel
from .data import HERE, GRAPHS, PRE, POST, LABELS, columns, make_graphs
from .train import network, batch

MODELS = ("dual", "single", "kernel", "dual_mix", "single_mix")


def _predict_kernel(enriched, saved_kernel):
    cols = columns()
    x = enriched[cols].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Missing computed descriptors")
    z = np.clip((x - saved_kernel["mean"]) / saved_kernel["sd"], -4.0, 4.0)
    K_struct = 0.5 * (
        kernel(enriched[PRE].tolist(), saved_kernel["pre_smiles"])
        + kernel(enriched[POST].tolist(), saved_kernel["post_smiles"])
    )
    d2 = cdist(z, saved_kernel["z_train"], "sqeuclidean")
    K_q = 0.5 * K_struct + 0.5 * np.exp(-0.5 * d2 / x.shape[1])
    emb = solve_triangular(saved_kernel["basis"], K_q.T, lower=True).T
    return saved_kernel["clf"].predict_proba(emb)


def _predict_graph(enriched, saved, graph_dir, dual):
    graphs = make_graphs(enriched, graph_dir)
    scales = saved["scales"]
    inputs = batch(scales, graphs, np.arange(len(enriched)))
    names = saved["labels"]
    model = network(scales[0], len(names), dual).eval()
    states = saved["states"] if dual else saved["single_states"]
    probs = []
    with torch.no_grad():
        for state in states:
            model.load_state_dict(state)
            z = model(*inputs) if dual else model(inputs[0])
            probs.append(z.softmax(1).numpy())
    return np.mean(probs, axis=0)


def predict(df, task="type", graph_dir=GRAPHS, model="dual"):
    if model not in MODELS:
        raise ValueError(f"Unsupported model '{model}'; choose from {MODELS}")
    # Only the trusted local training artifact is deserialized.
    saved = joblib.load(HERE/f"dual_{task}.joblib")
    if (saved["version"]!=2 or saved["task"]!=task or saved["labels"]!=LABELS[task]
            or saved["columns"]!=columns()):
        raise ValueError("Incompatible model or feature configuration")
    enriched = add_reaction_features(df)
    names = saved["labels"]
    if model == "kernel":
        p = _predict_kernel(enriched, saved["kernel"])
    elif model in ("dual", "single"):
        p = _predict_graph(enriched, saved, graph_dir, dual=(model == "dual"))
    else:
        dual = (model == "dual_mix")
        p = 0.5 * (_predict_graph(enriched, saved, graph_dir, dual=dual)
                   + _predict_kernel(enriched, saved["kernel"]))
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1):
        raise ValueError("Invalid class scores")
    out = pd.DataFrame({"graph_id":df.graph_id.to_numpy(),"predicted":np.asarray(names)[p.argmax(1)]})
    for i,name in enumerate(names):
        out["p_"+name] = p[:,i]
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--task",choices=list(LABELS),default="type")
    parser.add_argument("--model",choices=list(MODELS),default="dual")
    parser.add_argument("--graph-dir",type=Path,default=GRAPHS)
    args = parser.parse_args()
    if args.input.resolve()==args.output.resolve():
        parser.error("Refusing to overwrite the input table")
    torch.set_num_threads(1)
    allowed = {"graph_id",PRE,POST,*columns()}
    frame = pd.read_csv(args.input,usecols=lambda c: c in allowed,dtype={"graph_id":str})
    predict(frame,args.task,args.graph_dir,args.model).to_csv(args.output,index=False,encoding="utf-8-sig")
