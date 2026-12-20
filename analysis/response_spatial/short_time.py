"""Paired response-time sensitivity analysis. The published source stays untouched."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch

from .data import SOURCE, HERE, FEATURES, SMI, load_inputs
from analysis.response_20261217.common import can, scaffold, fast, secs, plans, extra_tens, slices
from lumisul_training.models.response_fusion import fit_prior, kernel, make_batch, scale_graphs, train_member

OUT = HERE/"short_time"
# First index of each pair has the longer reported time. data_row excludes header.
PAIRS = ((35,122,100,60),(88,55,300,30),(40,112,180,60))
CHANGED = np.array([i-1 for i,_,_,_ in PAIRS])
SIX = np.array([i-1 for p in PAIRS for i in p[:2]])
RAW = "original"
SAME = "same_only"
ALL = "shorter"
CASES = (RAW,SAME,ALL)
PROTOCOL = dict(original="molecule10",new_ten="molecule10",molecule="molecule5",scaffold="scaffold5")


def scenarios():
    times = {name:secs.copy() for name in CASES}
    for a,b,old,new in PAIRS:
        assert (secs[a-1],secs[b-1])==(old,new) and old>60>=new
        assert (can[a-1]==can[b-1]) == (a==35)
        if can[a-1]==can[b-1]:
            times[SAME][a-1] = new
        times[ALL][a-1] = new
    assert np.array_equal(np.where(times[ALL]!=secs)[0],np.sort(CHANGED))
    return times


def write_variants():
    OUT.mkdir(exist_ok=True,parents=True)
    times = scenarios()
    source = SOURCE.read_bytes()
    # Preserve original numeric string precision, quoting, BOM and line endings.
    lines = source.splitlines(keepends=True)
    assert len(lines)==len(secs)+1
    header = next(csv.reader([lines[0].decode("utf-8-sig")]))
    col = header.index("Response Time")
    log = []
    for case in (SAME,ALL):
        edited = list(lines)
        for a,b,old,new in PAIRS:
            if old==times[case][a-1]:
                continue
            fields = lines[a].split(b",")
            assert len(fields)==len(header) and fields[col]==str(old).encode()
            fields[col] = str(new).encode()
            edited[a] = b",".join(fields)
            log.append(dict(scenario=case,data_row=a,file_line=a+1,paired_row=b,
                            original_seconds=old,scenario_seconds=new,
                            canonical_identical=can[a-1]==can[b-1],
                            rule="pair minimum, user-specified sensitivity analysis"))
        path = OUT/f"{SOURCE.stem}_{case}.csv"
        path.write_bytes(b"".join(edited))
        check = pd.read_csv(path)
        original = pd.read_csv(SOURCE)
        original["Response Time"] = times[case].astype(int)
        pd.testing.assert_frame_equal(original,check,check_exact=True)
    pd.DataFrame(log).to_csv(OUT/"edits.csv",index=False,encoding="utf-8-sig")
    assert SOURCE.read_bytes()==source
    (OUT/"source.sha256").write_text(hashlib.sha256(source).hexdigest()+"  "+SOURCE.name+"\n",encoding="utf8")
    print("Verified changes",[(case,int((t<=60).sum())) for case,t in times.items()])


def partitions(split,original,linked):
    """For linked evaluation put paired molecules (or entire scaffolds) together.
    Only the smaller group moves. In a tie move the group of the higher row ID.
    No class labels are consulted in this operation.
    """
    folds = original.copy()
    group = (scaffold if split=="scaffold" else can).copy()
    if linked:
        for a,b,_,_ in PAIRS:
            i,j = sorted([a-1,b-1])
            src,dst = group==group[j],group==group[i]
            if src.sum()>dst.sum():
                src,dst = dst,src
            folds[src] = folds[dst][0]
            group[src] = group[dst][0]
        for a,b,_,_ in PAIRS:
            assert folds[a-1]==folds[b-1] and group[a-1]==group[b-1]
    assert len(set(folds))==len(set(original))
    for _,tr,te in slices(folds):
        assert set(group[tr]).isdisjoint(group[te])
        if split=="scaffold":
            assert set(scaffold[tr]).isdisjoint(scaffold[te])
    return folds,group


def run(device):
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    frame,group,_,graphs = load_inputs()
    assert np.array_equal(group,can)
    K = kernel(frame[SMI].tolist())
    times = scenarios()
    original_oof = pd.read_csv(HERE/"oof"/"combined.csv")
    start = time.time()
    rows = []
    # Same folds show continuity with the previous experiment. Linked folds
    # prevent label sharing between paired analogues across training and test.
    for scheme,cases in [("fixed",[RAW,ALL]),("linked",[RAW,ALL,SAME])]:
        for split,seed,initial in [*plans(),*extra_tens()]:
            folds,groups = partitions(split,initial,scheme=="linked")
            old = original_oof.query("split==@split and seed==@seed").sort_values("data_row")
            assert np.array_equal(old.data_row,np.arange(1,len(can)+1))
            assert np.array_equal(old.fast,fast) and np.array_equal(old.fold,initial)
            init = 42 if split=="new_ten" else seed
            result = {c:np.full((2,len(can)),np.nan) for c in cases}
            for k,tr,te in slices(folds):
                train = [graphs[i] for i in tr]
                scaler = scale_graphs(train)
                bt = make_batch(scaler,train,device)
                be = make_batch(scaler,[graphs[i] for i in te],device)
                # The exact same fit can be reused only for identical training labels,
                # indices, group definitions, seeds and hyperparameters.
                cache = {}
                if scheme=="fixed":
                    cache[fast[tr].tobytes()] = (old.fp.to_numpy()[te],old.combined.to_numpy()[te])
                for case in cases:
                    labels = (times[case][tr]<=60).astype(int)
                    key = labels.tobytes()
                    if key not in cache:
                        alpha,prior = fit_prior(K[np.ix_(tr,tr)],labels,groups[tr])
                        fp = K[np.ix_(te,tr)]@alpha
                        logit = np.mean([train_member(scaler,bt,labels,init*10000+k*10+i,
                                                      len(FEATURES),prior,be) for i in range(3)],axis=0)
                        cache[key] = fp,4*fp+logit
                    result[case][0,te],result[case][1,te] = cache[key]
            for case,arr in result.items():
                assert np.isfinite(arr).all()
                rows.append(pd.DataFrame(dict(scheme=scheme,protocol=PROTOCOL[split],seed=seed,
                     data_row=np.arange(1,len(can)+1),original_fold=initial,fold=folds,case=case,
                     reported_seconds=secs,seconds=times[case],fp=arr[0],combined=arr[1])))
            pd.concat(rows,ignore_index=True).to_csv(OUT/"oof.partial",index=False)
            print(scheme,split,seed,round(time.time()-start,1),flush=True)
    (OUT/"oof.partial").replace(OUT/"oof.csv")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--prepare-only",action="store_true")
    args = p.parse_args()
    write_variants()
    if not args.prepare_only:
        run(args.device)
