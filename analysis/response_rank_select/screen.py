"""Small-sample inner group CV. No project data or OOF files are read here."""
from dataclasses import replace

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from lumisul_training.models.response_fusion import fit_prior
from lumisul_training.models.response_rank import relevance,top_count
from analysis.response_spatial.data import QC,FEATURES
from analysis.response_kinetics.features import KIN

COLUMNS = tuple(QC+FEATURES+KIN)
# Fixed original order keeps the network initialization and 22-wide channel identical.
CORE = (1,2,6,7)
SPACE = tuple(range(10,16))
PATH = tuple(range(16,22))
CANDIDATES = {
    "graph_only":(), "core":CORE, "electronic":tuple(range(10)),
    "steric":SPACE, "approach":PATH, "core_steric":CORE+SPACE,
    "core_approach":CORE+PATH, "sites_paths":SPACE+PATH,
    "all":tuple(range(22))
}
AUTO = {"reduced":22,"residual4":4,"residual8":8}
POLICIES = (*CANDIDATES,*AUTO)
INNER_SEEDS = (117,231,405)
TOLERANCE = .005


def matrix(graphs):
    if any(tuple(g.global_feature_names)!=COLUMNS for g in graphs):
        raise ValueError("Incorrect global feature names or order")
    x=np.stack([g.global_features for g in graphs]).astype(float)
    if not np.isfinite(x).all() or x.shape!=(len(graphs),len(COLUMNS)):
        raise ValueError("Invalid feature matrix")
    return x


def masked(graphs,columns):
    chosen=set(columns)
    if not chosen.issubset(COLUMNS) or len(chosen)!=len(columns):
        raise ValueError("Unknown or duplicate descriptors")
    mask=np.array([name in chosen for name in COLUMNS])
    if any(tuple(g.global_feature_names)!=COLUMNS for g in graphs):
        raise ValueError("Stale global descriptor schema")
    return [replace(g,global_features=np.where(mask,g.global_features,0.).astype(np.float32))
            for g in graphs]


def candidates(x,residual):
    """All filtering and ordering must use this training subset only."""
    sd=x.std(0)
    good=sd>1e-8
    # Remove either member of a redundant pair at |Pearson| >= 0.90.
    z=(x-x.mean(0))/np.where(good,sd,1.)
    similarity=np.abs(z.T@z/len(x))
    ranks=rankdata(x,axis=0)
    ranks-=ranks.mean(0)
    y=rankdata(residual)
    y-=y.mean()
    corr=np.abs(ranks.T@y)/np.maximum(np.linalg.norm(ranks,axis=0)*np.linalg.norm(y),1e-12)
    def thin(order):
        keep=[]
        for j in order:
            if good[j] and all(similarity[j,k]<.90 for k in keep):
                keep.append(int(j))
        return keep
    ranked=thin(np.argsort(-corr,kind="stable"))
    options={key:tuple(j for j in ids if good[j]) for key,ids in CANDIDATES.items()}
    options["reduced"]=tuple(thin(range(len(sd))))
    for key in ("residual4","residual8"):
        options[key]=tuple(sorted(ranked[:AUTO[key]]))
    return options


def screen_metrics(s,credit,gain):
    k=top_count(len(s))
    cutoff=np.sort(s)[-k]
    above=s>cutoff
    tie=s==cutoff
    p=(credit[above].sum()+(k-above.sum())*credit[tie].mean())/k
    order=np.argsort(-s,kind="stable")
    _,idx,count=np.unique(s,return_inverse=True,return_counts=True)
    avg=np.bincount(idx,weights=gain)/count
    d=1/np.log2(np.arange(2,k+2))
    n=(d@avg[idx[order[:k]]])/(d@np.sort(gain)[::-1][:k])
    return np.array([p,n])


def select(data,raw,seconds):
    """Rank candidate sets with a fast fingerprint + linear descriptor ridge proxy."""
    x=data.pool@raw
    y=relevance(data.times)
    fast=data.pool@(np.asarray(seconds)<=60).astype(float)
    if len(np.unique(data.group))<4:
        raise ValueError("Four distinct validation groups required")
    if raw.shape!=(data.pool.shape[1],len(COLUMNS)) or not np.isfinite(raw).all():
        raise ValueError("Unexpected input shape or non-finite descriptor")
    values={tag:[] for tag in POLICIES}
    for seed in INNER_SEEDS:
        cv=GroupKFold(4,shuffle=True,random_state=seed)
        for tr,va in cv.split(x,groups=data.group):
            if not set(data.group[tr]).isdisjoint(data.group[va]):
                raise ValueError("Training and validation groups overlap")
            xt=x[tr]; yt=y[tr]; kt=data.K[np.ix_(tr,tr)]
            cross=data.K[np.ix_(va,tr)]
            _,oof=fit_prior(kt,yt,data.group[tr])
            options=candidates(xt,yt-yt.mean()-oof)
            sd=xt.std(0)
            z=np.clip((x-xt.mean(0))/np.where(sd>1e-8,sd,1.),-4.,4.)
            for policy,cols in options.items():
                f=z[:,cols]
                coeff=.15/max(len(cols),1)
                A=kt+np.eye(len(tr))+coeff*(f[tr]@f[tr].T)
                beta=solve(A,yt-yt.mean(),assume_a="pos")
                scores=(cross+coeff*(f[va]@f[tr].T))@beta
                values[policy].append(screen_metrics(scores,fast[va],y[va]))
    result=[]
    for tag,m in values.items():
        a=np.stack(m)
        result.append(dict(policy=tag,precision=a[:,0].mean(),ndcg=a[:,1].mean(),
                           objective=a.mean(),sd=a.mean(1).std(ddof=1),n_inner=len(a)))
    # Refit the data-dependent masks on the entire training portion for deployment.
    from lumisul_training.models.response_rank import PRIOR_MULTIPLIER
    options=candidates(x,y-y.mean()-data.prior/PRIOR_MULTIPLIER)
    best=max(r["objective"] for r in result)
    near=[r for r in result if r["objective"]>=best-TOLERANCE]
    winner=min(near,key=lambda r:(len(options[r["policy"]]),-r["objective"]))["policy"]
    for r in result:
        tag=r["policy"]
        r["selected"]=tag==winner
        r["n_features"]=len(options[tag])
        r["features"]="|".join(COLUMNS[j] for j in options[tag])
    return winner,[COLUMNS[j] for j in options[winner]],result
