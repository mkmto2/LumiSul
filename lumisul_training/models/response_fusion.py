"""Fixed small D-MPNN with a group-cross-fitted structural prior for response screening."""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fp
from scipy.linalg import solve
from torch import nn
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from lumisul_training.features.graphs import GraphScaler
from lumisul_training.models.dmpnn import DirectedMPNN


def kernel(query, reference=None):
    """Equal Tanimoto mixture, matching the ECFP4/FCFP4/atom-pair control."""
    q = [Chem.MolFromSmiles(s) for s in query]
    ref = q if reference is None else [Chem.MolFromSmiles(s) for s in reference]
    K = np.zeros((len(q),len(ref)))
    for gen in (fp.GetMorganGenerator(radius=2,fpSize=2048),
                fp.GetMorganGenerator(radius=2,fpSize=2048,
                    atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()),
                fp.GetAtomPairGenerator(fpSize=2048)):
        train = [gen.GetFingerprint(m) for m in ref]
        test = train if ref is q else [gen.GetFingerprint(m) for m in q]
        K += np.array([DataStructs.BulkTanimotoSimilarity(x,train) for x in test])
    return K/3.


def fit_prior(K, y, groups):
    """Return full kernel-ridge coefficients and leave-one-group-out training scores.

    Refit the centering constant AND kernel solution for each held-out group.
    The linear solve via the diagonal inverse block is exact for ridge=1.
    """
    y,groups = np.asarray(y,float),np.asarray(groups)
    n = len(y)
    if K.shape!=(n,n) or len(groups)!=n or len(np.unique(groups))<2:
        raise ValueError("Need training kernel and at least two groups")
    inv = solve(K+np.eye(n),np.eye(n),assume_a="pos")
    full = inv@(y-y.mean())
    oof = np.empty(n)
    for group in np.unique(groups):
        hold = np.flatnonzero(groups==group)
        tr = np.flatnonzero(groups!=group)
        # Inverse block relation with the training-only mean. This expression
        # contains no y[hold], including for multiple reports on one molecule.
        rhs = inv[np.ix_(hold,tr)]@(y[tr]-y[tr].mean())
        oof[hold] = -np.linalg.solve(inv[np.ix_(hold,hold)],rhs)
    return full,oof


def scale_graphs(graphs):
    return GraphScaler(scaler_type="standard",task="classification",geometry_mode="invariant",
                       target_scaler_type="standard",target_transform="none").fit(graphs)


def make_batch(scaler,graphs,device):
    return Batch.from_data_list(scaler.transform_many(graphs)).to(device)


def network(scaler,spatial_dim=0):
    """Start at the matched 10-feature baseline. Learn the added columns from zero."""
    net = DirectedMPNN(scaler.node_dim,scaler.edge_dim,2,hidden_dim=48,num_layers=3,
                       dropout=.2,use_orbital_pooling=True,global_in_dim=scaler.global_dim-spatial_dim)
    if spatial_dim:
        old = net.global_encoder[0]
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            layer = nn.Linear(scaler.global_dim,old.out_features)
            layer.weight.zero_()
            layer.weight[:,:old.in_features].copy_(old.weight)
            layer.bias.copy_(old.bias)
            net.global_encoder[0] = layer
    return net


def train_member(scaler,train,y,seed,spatial_dim,prior_train=None,test=None):
    """Fit one seed. Return averaged D-MPNN corrections or export checkpoint states."""
    torch.manual_seed(seed)
    device = train.x.device
    model = network(scaler,spatial_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
    freq = np.bincount(y,minlength=2)
    if np.min(freq)==0:
        raise ValueError("Both classes are required")
    weight = torch.as_tensor(len(y)/(2*freq[y]),device=device,dtype=torch.float32)
    target = torch.as_tensor(y,device=device,dtype=torch.float32)
    offset = None if prior_train is None else torch.as_tensor(4*prior_train,device=device,dtype=torch.float32)
    out = []
    for step in range(1,65):
        model.train()
        opt.zero_grad(set_to_none=True)
        score = model(train)[:,0]
        logit = score if offset is None else offset+score
        loss = F.binary_cross_entropy_with_logits(logit,target,weight=weight)
        if offset is not None:
            loss = loss + .25*score.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (32,48,64):
            model.eval()
            if test is None:
                out.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            else:
                with torch.no_grad():
                    out.append(model(test)[:,0])
    if test is None:
        return out
    pred = torch.stack(out).mean(0).cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError(f"Non-finite predictions for seed {seed}")
    return pred
