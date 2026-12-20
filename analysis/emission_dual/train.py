"""Run paired outer validation, then fit independent full-data deployment ensembles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn import functional as F

from lumisul_training.models.dmpnn import DirectedMPNN
from lumisul_training.models.emission_dual import DualEmissionMPNN
from lumisul_training.models.response_fusion import kernel, scale_graphs, make_batch
from .data import HERE, TABLE, PRE, POST, LABELS, columns, make_graphs, load_frame, targets, plans

EPOCHS = (16, 24, 32)
MEMBERS = 3
CLASS_WEIGHT_POWER = 0.5
WEIGHT_DECAY = 0.01
LR = 0.0015
ETA_MIN = 0.00015
REACTION_SCALE_INIT = 0.1
KERNEL_C = 4.0


def init():
    global frame, pairs
    torch.set_num_threads(1)
    frame = load_frame()
    pairs = make_graphs(frame)


def share_topological_scaler(pre_scaler, post_graphs):
    """Slice reactant GraphScaler to the shared topological channels so identical atoms scale identically."""
    n_node = int(post_graphs[0].node_features.shape[1])
    n_edge = int(post_graphs[0].edge_features.shape[1])
    if n_node > pre_scaler.node_dim or n_edge > pre_scaler.edge_dim:
        raise ValueError("Product graph has more channels than reactant scaler")
    sc = deepcopy(pre_scaler)
    sc.node_dim, sc.edge_dim, sc.global_dim = n_node, n_edge, 0
    sc.global_scaler = sc.global_scale_mask = sc.global_medians = None

    for prefix, limit in (("node", n_node), ("edge", n_edge)):
        mask = getattr(pre_scaler, f"{prefix}_scale_mask", None)
        medians = getattr(pre_scaler, f"{prefix}_medians", None)
        scaler = getattr(pre_scaler, f"{prefix}_scaler", None)
        if medians is not None:
            setattr(sc, f"{prefix}_medians", medians[:limit].copy())
        if mask is not None:
            sub_mask = mask[:limit].copy()
            setattr(sc, f"{prefix}_scale_mask", sub_mask)
            if scaler is not None and bool(sub_mask.any()):
                keep = int(sub_mask.sum())
                sub = deepcopy(scaler)
                for attr in ("mean_", "scale_", "var_", "center_"):
                    val = getattr(sub, attr, None)
                    if val is not None:
                        setattr(sub, attr, val[:keep].copy())
                sub.n_features_in_ = keep
                setattr(sc, f"{prefix}_scaler", sub)
            else:
                setattr(sc, f"{prefix}_scaler", None)
    return sc


def fit_pair_scalers(pre_graphs, post_graphs):
    pre_scaler = scale_graphs(pre_graphs)
    return [pre_scaler, share_topological_scaler(pre_scaler, post_graphs)]


def batch(scales, graphs, indices):
    return tuple(make_batch(s,[side[i] for i in indices],"cpu") for s,side in zip(scales,graphs))


def network(scale,n,dual):
    if dual:
        return DualEmissionMPNN(scale.node_dim,scale.edge_dim,n,hidden_dim=48,num_layers=3,dropout=.2,
                                use_orbital_pooling=True,global_in_dim=scale.global_dim,
                                reaction_scale_init=REACTION_SCALE_INIT)
    return DirectedMPNN(scale.node_dim,scale.edge_dim,n,hidden_dim=48,num_layers=3,dropout=.2,
                        use_orbital_pooling=True,global_in_dim=scale.global_dim)


def fit(scales, train, y, n, dual, start, test=None):
    count = np.bincount(y,minlength=n)
    if not np.all(count):
        raise ValueError("Missing training class")
    target = torch.tensor(y,dtype=torch.long)
    weight = torch.tensor((len(y)/(n*count))**CLASS_WEIGHT_POWER,dtype=torch.float32)
    result = []
    max_ep = max(EPOCHS)
    for seed in range(start,start+MEMBERS):
        torch.manual_seed(seed)
        model = network(scales[0],n,dual)
        opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max_ep,eta_min=ETA_MIN)
        for step in range(1,max_ep+1):
            model.train()
            opt.zero_grad(set_to_none=True)
            logits = model(*train) if dual else model(train[0])
            loss = F.cross_entropy(logits,target,weight=weight,label_smoothing=.05)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            sched.step()
            if step in EPOCHS:
                model.eval()
                if test is None:
                    result.append(deepcopy(model.state_dict()))
                else:
                    with torch.no_grad():
                        z = model(*test) if dual else model(test[0])
                        result.append(z.softmax(1).numpy())
    return result if test is None else np.mean(result,axis=0)


def fit_kernel_bundle(df, y):
    """Fit full-data 64-feature Tanimoto + RBF kernel logistic model for inference."""
    cols = columns()
    x = df[cols].to_numpy(float)
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-10] = 1.0
    z = np.clip((x - mean) / sd, -4.0, 4.0)
    pre_smiles = df[PRE].tolist()
    post_smiles = df[POST].tolist()
    K_struct = 0.5 * (kernel(pre_smiles) + kernel(post_smiles))
    d2 = cdist(z, z, "sqeuclidean")
    K = 0.5 * K_struct + 0.5 * np.exp(-0.5 * d2 / x.shape[1])
    basis = np.linalg.cholesky(K + 1e-8 * np.eye(len(df)))
    clf = LogisticRegression(C=KERNEL_C, class_weight="balanced", max_iter=500).fit(basis, y)
    return dict(pre_smiles=pre_smiles, post_smiles=post_smiles, mean=mean, sd=sd,
                z_train=z, basis=basis, clf=clf, C=KERNEL_C)


def one_fold(job):
    task,protocol,seed,k,tr,te = job
    scales = fit_pair_scalers([pairs[0][i] for i in tr],[pairs[1][i] for i in tr])
    train, test = batch(scales,pairs,tr),batch(scales,pairs,te)
    y = targets(frame,task)[tr]
    results = []
    for dual in (False,True):
        p = fit(scales,train,y,len(LABELS[task]),dual,1000*seed+10*k,test)
        results.append(pd.DataFrame(dict(task=task,protocol=protocol,seed=seed,fold=k,
            graph_id=frame.graph_id.to_numpy()[te],model="dual" if dual else "single",
            p0=p[:,0],p1=p[:,1],p2=p[:,2] if task=="type" else np.full(len(te),np.nan,np.float32))))
    return pd.concat(results,ignore_index=True)


def cross_validate(workers):
    df = load_frame()
    jobs = [(task,protocol,seed,int(k),np.flatnonzero(folds!=k),np.flatnonzero(folds==k))
            for task,protocol,seed,folds in plans(df) for k in np.unique(folds)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        for i,r in enumerate(pool.map(one_fold,jobs),1):
            rows.append(r)
            if i%10==0:
                print(f"{i}/{len(jobs)} paired folds complete",flush=True)
    pd.concat(rows,ignore_index=True).to_csv(HERE/"graph_oof.csv",index=False)


def refit():
    init()
    scales = fit_pair_scalers(pairs[0], pairs[1])
    train = batch(scales,pairs,np.arange(len(frame)))
    for task,names in LABELS.items():
        y = targets(frame,task)
        states = fit(scales,train,y,len(names),True,42000)
        single_states = fit(scales,train,y,len(names),False,42000)
        kernel_bundle = fit_kernel_bundle(frame, y)
        bundle = dict(version=2,task=task,labels=names,columns=columns(),
                      dataset_sha256=hashlib.sha256(TABLE.read_bytes()).hexdigest(),
                      scales=scales,states=states,single_states=single_states,
                      kernel=kernel_bundle,
                      seeds=list(range(42000,42000+MEMBERS)),epochs=EPOCHS,
                      class_weight_power=CLASS_WEIGHT_POWER,weight_decay=WEIGHT_DECAY,
                      lr=LR,eta_min=ETA_MIN,reaction_scale_init=REACTION_SCALE_INIT)
        joblib.dump(bundle,HERE/f"dual_{task}.joblib",compress=3)
        print(task,"full refit",len(frame),"rows",len(states),"snapshots (+single +kernel64)")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--stage",choices=["both","cv","refit"],default="both")
    args = parser.parse_args()
    if args.stage!="refit":
        cross_validate(args.workers)
    if args.stage!="cv":
        refit()
