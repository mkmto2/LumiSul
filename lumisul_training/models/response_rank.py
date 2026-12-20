"""Molecule-level ranking of response speed. No class threshold in the training loss."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F

from .response_fusion import fit_prior,network

TOP_FRACTION = .24
PRIOR_MULTIPLIER = 8.
SNAPSHOTS = (32,48,64)


def relevance(seconds):
    t = np.asarray(seconds,float)
    if not np.isfinite(t).all() or (t<=0).any():
        raise ValueError("Expected positive finite response times")
    return 60./(60.+t)


@dataclass
class RankingData:
    first: np.ndarray
    pool: np.ndarray
    times: np.ndarray
    group: np.ndarray
    alpha: np.ndarray
    prior: np.ndarray
    K: np.ndarray


def prepare_ranking(K,canonical,groups,seconds):
    """Use only the outer training block. One target, kernel row and score per molecule."""
    canonical,groups,seconds = map(np.asarray,(canonical,groups,seconds))
    n = len(canonical)
    if (n<2 or canonical.shape!=(n,) or seconds.shape!=(n,) or groups.shape!=(n,)
            or K.shape!=(n,n) or not np.isfinite(K).all()):
        raise ValueError("Inconsistent training block")
    relevance(seconds)
    _,first,idx,count = np.unique(canonical,return_index=True,return_inverse=True,return_counts=True)
    if not np.array_equal(groups[first[idx]],groups):
        raise ValueError("One molecule in multiple validation groups")
    pool = (np.arange(len(first))[:,None]==idx[None,:])/count[:,None]
    t = np.array([np.median(seconds[idx==i]) for i in range(len(first))])
    if len(np.unique(t))<2:
        raise ValueError("No ordered molecule pairs")
    k = K[np.ix_(first,first)]
    alpha,prior = fit_prior(k,relevance(t),groups[first])
    return RankingData(first,pool,t,groups[first],alpha,PRIOR_MULTIPLIER*prior,k)


def discounts(scores,top):
    """Mean position discount for tied predictions, including ties at the cutoff."""
    n = scores.numel()
    if scores.ndim!=1 or not 1<=top<=n:
        raise ValueError("Invalid list or top count")
    with torch.no_grad():
        start = (scores[None,:]>scores[:,None]).sum(1)
        size = (scores[None,:]==scores[:,None]).sum(1)
        positions = torch.arange(1,n+1,dtype=scores.dtype,device=scores.device)
        disc = (positions<=top)/torch.log2(positions+1)
        prefix = F.pad(disc.cumsum(0),(1,0))
        return (prefix[start+size]-prefix[start])/size


def rank_loss(scores,gain,top):
    """Pairwise RankNet with detached top-of-list DCG swap weights and a global term."""
    if scores.shape!=gain.shape:
        raise ValueError("Scores and gains must align")
    d = discounts(scores,top)
    diff = (gain[:,None]-gain[None,:]).clamp_min(0.)
    weights = diff*(.05+(d[:,None]-d[None,:]).abs())
    cost = F.softplus(scores[None,:]-scores[:,None])
    return (weights*cost).sum()/weights.sum().clamp_min(1e-12)


def top_count(n):
    return max(1,math.ceil(TOP_FRACTION*n))


def fp_rank_coef(data):
    """Standalone fingerprint pairwise ranker for comparison. No graph or QC inputs."""
    k = torch.as_tensor(data.K,dtype=torch.float64)
    gain = torch.as_tensor(relevance(data.times),dtype=k.dtype)
    a = torch.zeros(len(gain),dtype=k.dtype,requires_grad=True)
    opt = torch.optim.Adam([a],lr=.03)
    saved=[]
    for step in range(1,65):
        opt.zero_grad(set_to_none=True)
        scores = k@a
        loss = rank_loss(scores,gain,top_count(len(gain)))+.25*torch.dot(a,scores)/len(gain)
        loss.backward()
        opt.step()
        if step in SNAPSHOTS:
            saved.append(a.detach().numpy().copy())
    return np.mean(saved,axis=0)


def graph_correction(raw,cap=None):
    return raw if cap is None else cap*torch.tanh(raw)


def train_ranker(scaler,train,data,seed,extra_dim,test=None,*,cap=None,penalty=.25,snapshots=SNAPSHOTS):
    """Run one initialization. Return graph corrections or standalone checkpoint weights."""
    torch.manual_seed(seed)
    device = train.x.device
    net = network(scaler,extra_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005)
    gain,offset,pool = [torch.as_tensor(v,device=device,dtype=torch.float32)
                        for v in (relevance(data.times),data.prior,data.pool)]
    saved=[]
    if penalty<0 or (cap is not None and cap<=0) or not snapshots or min(snapshots)<1:
        raise ValueError("Invalid graph regularization or snapshot steps")
    for step in range(1,max(snapshots)+1):
        net.train()
        opt.zero_grad(set_to_none=True)
        corr = pool@graph_correction(net(train)[:,0],cap)
        loss = rank_loss(offset+corr,gain,top_count(len(gain)))+penalty*corr.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in snapshots:
            net.eval()
            if test is None:
                saved.append({k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
            else:
                with torch.inference_mode():
                    saved.append(graph_correction(net(test)[:,0],cap).cpu().numpy())
    if test is None:
        return saved
    pred = np.mean(saved,axis=0)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite rank score")
    return pred
