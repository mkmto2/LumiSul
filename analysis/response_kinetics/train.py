"""Fixed D-MPNN and fingerprint prior, with or without six scan descriptors."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .data import inputs, WIDTH, FEATURES, KIN, HERE
from analysis.response_spatial.data import SMI
from analysis.response_spatial.short_time import (can,RAW,ALL,PROTOCOL,OUT,partitions,
                                                scenarios,plans,extra_tens,slices)
from lumisul_training.models.response_fusion import (
    fit_prior,kernel,make_batch,scale_graphs,train_member
)


def setup(device):
    global state
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    df,groups,base,new = inputs()
    if not np.array_equal(groups,can):
        raise ValueError("Molecule alignment failed")
    block = np.stack([g.global_features[-len(KIN):] for g in new])
    state = device,base,new,block,kernel(df[SMI].tolist()),scenarios()


def one_fold(job):
    device,base,new,block,K,times = state
    split,seed,scheme,case,k,tr,te,group = job
    init = 42 if split=="new_ten" else seed
    y = (times[case][tr]<=60).astype(int)
    alpha,prior = fit_prior(K[np.ix_(tr,tr)],y,group[tr])
    fp = K[np.ix_(te,tr)]@alpha
    simple = make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight="balanced",max_iter=1000))
    simple.fit(block[tr],y)
    result = dict(scheme=scheme,case=case,protocol=PROTOCOL[split],seed=seed,fold=k,
                  data_row=te+1,seconds=times[case][te],fp=fp,
                  scan_only=simple.decision_function(block[te]))
    for name,graphs,width in [("base",base,len(FEATURES)),("kinetic",new,WIDTH)]:
        train = [graphs[i] for i in tr]
        scale = scale_graphs(train)
        bt = make_batch(scale,train,device)
        be = make_batch(scale,[graphs[i] for i in te],device)
        scores = [train_member(scale,bt,y,init*10000+k*10+j,width,prior,be) for j in range(3)]
        result[name] = 4*fp+np.mean(scores,axis=0)
    return pd.DataFrame(result)


def jobs(settings):
    for scheme,case in settings:
        for split,seed,initial in [*plans(),*extra_tens()]:
            folds,group = partitions(split,initial,scheme=="linked")
            for k,tr,te in slices(folds):
                yield split,seed,scheme,case,k,tr,te,group


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--experiment",choices=["original","shorter","both","linked_original"],default="both")
    a=p.parse_args()
    if a.workers<1 or (a.device!="cpu" and a.workers!=1):
        p.error("Use one worker per GPU")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    settings = [("fixed",RAW),("linked",ALL)]
    if a.experiment=="linked_original":
        settings = [("linked",RAW)]
    elif a.experiment!="both":
        settings = [s for s in settings if s[1]==a.experiment]
    folder = HERE/"oof"
    folder.mkdir(exist_ok=True)
    reference = pd.read_csv(OUT/"oof.csv")
    tasks = list(jobs(settings))
    print(a.device,len(tasks),"outer folds,",a.workers,"workers",flush=True)
    t = time.time()
    if a.workers==1:
        setup(a.device)
        outputs = map(one_fold,tasks)
    else:
        pool = ProcessPoolExecutor(a.workers,initializer=setup,initargs=(a.device,))
        outputs = pool.map(one_fold,tasks)
    seen = {}
    for n,result in enumerate(outputs,1):
        scheme,case = result.scheme.iloc[0],result.case.iloc[0]
        key = (scheme,case)
        seen.setdefault(key,[]).append(result)
        if n%5==0 or n==1:
            table = pd.concat(seen[key],ignore_index=True)
            tmp = folder/f"{scheme}_{case}.partial"
            table.to_csv(tmp,index=False)
            print(n,scheme,case,result.protocol.iloc[0],result.seed.iloc[0],
                  round(time.time()-t,1),"s",flush=True)
            if len(seen[key])==100:
                cols = ["scheme","case","protocol","seed","fold","data_row","seconds"]
                check = table.merge(reference[cols+["fp"]],on=cols,validate="1:1")
                assert len(check)==len(table)==15*len(can)
                assert np.allclose(check.fp_x,check.fp_y,atol=1e-10,rtol=0)
                tmp.replace(tmp.with_suffix(".csv"))
    if a.workers>1:
        pool.shutdown()


if __name__=="__main__":
    main()
