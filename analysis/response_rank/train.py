"""Paired evaluation with previous classification scores. No outer-fold model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch

from analysis.response_kinetics.data import inputs,WIDTH,HERE as PREVIOUS
from analysis.response_kinetics.train import jobs
from analysis.response_spatial.data import SMI
from analysis.response_spatial.short_time import can,scenarios,PROTOCOL
from lumisul_training.models.response_fusion import kernel,make_batch,scale_graphs
from lumisul_training.models.response_rank import prepare_ranking,train_ranker,fp_rank_coef,PRIOR_MULTIPLIER

HERE = Path(__file__).resolve().parent
SETTINGS = [("fixed","original"),("linked","shorter"),("linked","original")]
KEY = ["scheme","case","protocol","seed","fold","data_row","seconds"]


def setup(device):
    global state
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    df,ids,_,graphs = inputs()
    if not np.array_equal(ids,can):
        raise ValueError("Training inputs are out of order")
    state = device,graphs,kernel(df[SMI].tolist()),scenarios()


def one_fold(job):
    device,graphs,K,times = state
    split,seed,scheme,case,fold,tr,te,group = job
    init = 42 if split=="new_ten" else seed
    assert set(group[tr]).isdisjoint(group[te]) and set(can[tr]).isdisjoint(can[te])
    data = prepare_ranking(K[np.ix_(tr,tr)],can[tr],group[tr],times[case][tr])
    query = K[np.ix_(te,tr[data.first])]
    prior = PRIOR_MULTIPLIER*(query@data.alpha)
    fp = query@fp_rank_coef(data)
    train = [graphs[i] for i in tr]
    scale = scale_graphs(train)
    bt = make_batch(scale,train,device)
    be = make_batch(scale,[graphs[i] for i in te],device)
    members = [train_ranker(scale,bt,data,init*10000+fold*10+j,WIDTH,be) for j in range(3)]
    corr = np.mean(members,axis=0)
    pairs = int((data.times[:,None]<data.times[None,:]).sum())
    return pd.DataFrame(dict(scheme=scheme,case=case,protocol=PROTOCOL[split],seed=seed,
             fold=fold,data_row=te+1,seconds=times[case][te],training_molecules=len(data.times),
             ordered_pairs=pairs,fp_gain=prior,fp_rank=fp,correction=corr,dmpnn_rank=prior+corr))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--setting",choices=["all"]+["_".join(s) for s in SETTINGS],default="all")
    a = p.parse_args()
    if a.workers<1 or (a.device!="cpu" and a.workers!=1):
        p.error("Select one worker for GPU training")
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    out = HERE/"oof"
    out.mkdir(exist_ok=True)
    work = list(jobs([s for s in SETTINGS if a.setting in ("all","_".join(s))]))
    start = time.time()
    print(a.device,len(work),"folds",a.workers,"workers",flush=True)
    if a.workers>1:
        pool = ProcessPoolExecutor(a.workers,initializer=setup,initargs=(a.device,))
        outputs = pool.map(one_fold,work)
    else:
        setup(a.device)
        outputs = map(one_fold,work)
    storage = {}
    for n,result in enumerate(outputs,1):
        name = result.scheme.iloc[0]+"_"+result.case.iloc[0]
        rows = storage.setdefault(name,[])
        rows.append(result)
        if n%5==0 or n==1:
            merged = pd.concat(rows,ignore_index=True)
            tmp = out/(name+".partial")
            merged.to_csv(tmp,index=False)
            print(n,name,result.protocol.iloc[0],result.seed.iloc[0],round(time.time()-start,1),"s",flush=True)
            if len(rows)==100:
                ref = pd.read_csv(PREVIOUS/"oof"/(name+".csv"))[KEY+["fp","base","kinetic"]]
                merged = merged.merge(ref,on=KEY,validate="one_to_one").rename(columns={
                    "fp":"fp_cls","base":"spatial_cls","kinetic":"dmpnn_cls"})
                if len(merged)!=15*len(can) or merged.isna().any().any():
                    raise ValueError("Incomplete or mismatched held-out data")
                merged.to_csv(tmp,index=False)
                tmp.replace(tmp.with_suffix(".csv"))
    if a.workers>1:
        pool.shutdown()


if __name__=="__main__":
    main()
