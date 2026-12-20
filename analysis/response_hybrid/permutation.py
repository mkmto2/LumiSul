"""Six molecule-level time permutations, refitting the nested prior on the fixed folds."""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from analysis.response_20261217.common import can,secs
from analysis.response_kinetics.train import jobs
from analysis.response_spatial.data import QC,SMI,SOURCE
from analysis.response_spatial.short_time import PROTOCOL
from lumisul_training.models.response_fusion import kernel
from lumisul_training.models.response_hybrid import molecules,tune,predict_kernel
from .train import HERE


def trial(seed):
    df=pd.read_csv(SOURCE,usecols=[SMI,*QC])
    groups,first,idx=np.unique(can,return_index=True,return_inverse=True)
    t=np.array([np.median(secs[idx==i]) for i in range(len(groups))])
    fast=np.array([(secs[idx==i]<=60).mean() for i in range(len(groups))])
    perm=np.random.default_rng(seed).permutation(len(groups))
    t=t[perm]
    fast=fast[perm]
    K=kernel(df[SMI].tolist())
    x=df[QC].to_numpy(float)
    rows=[]
    for split,rep,_,_,f,tr,te,g in jobs([("fixed","original")]):
        data,first_tr,_=molecules(K[np.ix_(tr,tr)],x[tr],can[tr],g[tr],t[idx[tr]])
        data.credit=fast[idx[tr[first_tr]]]
        fit,_=tune(data)
        s=predict_kernel(fit,K[np.ix_(te,tr[first_tr])],x[te])
        m,inv,c=np.unique(idx[te],return_inverse=True,return_counts=True)
        score=np.bincount(inv,weights=s)/c
        ordered=t[m,None]<t[m][None,:]
        correct=((score[:,None]>score[None,:])+.5*(score[:,None]==score[None,:]))[ordered].sum()
        rows.append(dict(seed=seed,protocol=PROTOCOL[split],rep=rep,fold=f,correct=correct,
                         pairs=ordered.sum()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        table=pd.concat(list(pool.map(trial,range(811,817))),ignore_index=True)
    folder=HERE/"results"
    folder.mkdir(exist_ok=True)
    assert len(table)==600
    by=table.groupby(["seed","protocol","rep"])[["correct","pairs"]].sum()
    c=(by.correct/by.pairs).groupby(["seed","protocol"]).mean().unstack()
    c["mean_C"]=c.mean(axis=1)
    c.to_csv(folder/"permutation.csv")
    print(c.round(4))
    print("Overall C",c.mean_C.mean())
