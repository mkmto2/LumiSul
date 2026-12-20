"""Matched outer-fold training. Choose the kernel and graph weight using training groups only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
import torch

from analysis.response_spatial.data import SOURCE,SMI,QC
from analysis.response_kinetics.data import inputs,WIDTH
from analysis.response_kinetics.train import jobs
from analysis.response_rank.train import SETTINGS
from analysis.response_spatial.short_time import scenarios,can,PROTOCOL
from lumisul_training.models.response_fusion import kernel,make_batch,scale_graphs
from lumisul_training.models.response_rank import relevance,train_ranker,SNAPSHOTS
from lumisul_training.models.response_hybrid import (
    CAP,PENALTY,WEIGHTS,FP,FIXED,GRID,fit_kernel,predict_kernel,
    molecules,objective,tune,crossfit
)

HERE=Path(__file__).resolve().parent


def setup(graph=True):
    global state
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    df=pd.read_csv(SOURCE,usecols=[SMI,*QC])
    graphs=None
    if graph:
        check,ids,_,graphs=inputs()
        assert np.array_equal(ids,can) and np.array_equal(df[QC],check[QC])
    state=df,graphs,df[QC].to_numpy(float),kernel(df[SMI].tolist()),scenarios()


def select_weight(data,pool,graphs,init):
    main,blocks=crossfit(data)
    perf=[]
    for j,(tr,va,prior) in enumerate(blocks):
        # Expand train and validation molecule IDs to disjoint raw graph rows.
        t=np.flatnonzero(pool[tr].sum(0))
        v=np.flatnonzero(pool[va].sum(0))
        if np.intersect1d(t,v).size or len(t)+len(v)!=len(graphs):
            raise ValueError("Invalid graph train/validation partition")
        sub=[graphs[i] for i in t]
        scale=scale_graphs(sub)
        bt=make_batch(scale,sub,"cpu")
        be=make_batch(scale,[graphs[i] for i in v],"cpu")
        inner=SimpleNamespace(times=data.times[tr],prior=prior,pool=pool[np.ix_(tr,t)])
        out=train_ranker(scale,bt,inner,init+j,WIDTH,be,cap=CAP,penalty=PENALTY,snapshots=(16,24,32))
        corr=pool[np.ix_(va,v)]@out
        scores=main[va,None]+corr[:,None]*np.array(WEIGHTS)[None,:]
        perf.append(objective(scores,data.credit[va],relevance(data.times[va])))
    means=np.mean(perf,axis=0)
    # Increasing grid order resolves exact ties toward the smaller correction.
    w=WEIGHTS[int(np.argmax(means))]
    return SimpleNamespace(times=data.times,prior=main,pool=pool),w,means


def regressors(data):
    y=relevance(data.times)
    fit,mean=tune(data)
    return {"intercept_fp":fit_kernel(data.K,data.x,y,FP),
            "fixed_mix":fit_kernel(data.K,data.x,y,FIXED),"nested_mix":fit},mean


def one_fold(job):
    _,graphs,x,K,times=state
    split,seed,scheme,case,fold,tr,te,group=job
    init=42 if split=="new_ten" else seed
    if not set(group[tr]).isdisjoint(group[te]) or not set(can[tr]).isdisjoint(can[te]):
        raise ValueError("Overlapping outer groups")
    data,first,pool=molecules(K[np.ix_(tr,tr)],x[tr],can[tr],group[tr],times[case][tr])
    fits,trace=regressors(data)
    cross=K[np.ix_(te,tr[first])]
    pred={key:predict_kernel(fit,cross,x[te]) for key,fit in fits.items()}
    meta=dict(scheme=scheme,case=case,protocol=PROTOCOL[split],seed=seed,fold=fold)
    fit=fits["nested_mix"]
    kind,a,lam=fit["params"]
    audit=dict(**meta,kind=kind,qc_weight=a,lam=lam,b=fit["intercept"],
               alpha_sum=fit["alpha"].sum(),n_train=len(data.times),
               **{f"kernel_{k}_{p}_{l}":v for (k,p,l),v in zip(GRID,trace)})
    if graphs is not None:
        train=[graphs[i] for i in tr]
        ranking,w,weight_scores=select_weight(data,pool,train,init*10000+fold*10+4)
        scale=scale_graphs(train)
        bt=make_batch(scale,train,"cpu")
        be=make_batch(scale,[graphs[i] for i in te],"cpu")
        members=[train_ranker(scale,bt,ranking,init*10000+fold*10+j,WIDTH,be,cap=CAP,
                              penalty=PENALTY,snapshots=SNAPSHOTS) for j in range(3)]
        corr=np.mean(members,axis=0)
        pred.update(corr=corr,w=w,bounded=pred["nested_mix"]+corr,
                    gated=pred["nested_mix"]+w*corr)
        audit.update(w=w,**{f"gate_{u}":v for u,v in zip(WEIGHTS,weight_scores)})
    return pd.DataFrame(dict(**meta,data_row=te+1,seconds=times[case][te],**pred)),audit


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--kernel-only",action="store_true")
    p.add_argument("--setting",choices=["all"]+["_".join(s) for s in SETTINGS],default="all")
    a=p.parse_args()
    for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        os.environ[key]="1"
    tasks=list(jobs([s for s in SETTINGS if a.setting in ["all","_".join(s)]]))
    folder=HERE/("kernel_oof" if a.kernel_only else "oof")
    folder.mkdir(exist_ok=True)
    print(len(tasks),"outer folds",a.workers,"workers",flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(not a.kernel_only,)) as workers:
        parts,details=[],[]
        for n,(panel,log) in enumerate(workers.map(one_fold,tasks),1):
            parts.append(panel)
            details.append(log)
            if n==1 or n%10==0:
                name=log["scheme"]+"_"+log["case"]
                tmp=folder/(name+".partial")
                par=folder/(name+"_choices.partial")
                scores=pd.concat(parts,ignore_index=True)
                scores.to_csv(tmp,index=False)
                pd.DataFrame(details).to_csv(par,index=False)
                print(n,name,log["protocol"],round(time.monotonic()-start,1),"s",flush=True)
                if len(parts)==100:
                    assert len(scores)==15*len(can) and not scores.isna().any().any()
                    assert not scores.duplicated(["protocol","seed","data_row"]).any()
                    tmp.replace(tmp.with_suffix(".csv"))
                    par.replace(par.with_suffix(".csv"))
                    parts.clear()
                    details.clear()


if __name__=="__main__":
    main()
