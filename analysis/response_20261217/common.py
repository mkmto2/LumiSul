"""Fold definitions and metrics. All analysis scores point toward FAST (project class 0)."""
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from lumisul_training.data import extract_murcko_scaffold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SMI = "Pre-binding SMILES"
frame = pd.read_csv(ROOT/"molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv")
mols = [Chem.MolFromSmiles(x) for x in frame[SMI]]
can = np.array([Chem.MolToSmiles(m) for m in mols])
scaffold = np.array([extract_murcko_scaffold(x) or x for x in can])
secs = frame["Response Time"].to_numpy(float)
fast = (secs <= 60).astype(int)
idx = np.arange(len(frame))
assert (secs > 0).all() and np.isfinite(secs).all()
runs = sorted((ROOT/"runs").glob("*response-cls*20261215*"))


def read_oof(path):
    o = pd.read_csv(path/"oof_predictions.csv").sort_values("data_row").reset_index(drop=True)
    assert np.array_equal(o.data_row,idx+1) and np.array_equal(o.group,can)
    assert np.array_equal(o.observed,1-fast)
    return o


saved = np.zeros(len(idx), int)
for _k, (_, _te) in enumerate(StratifiedGroupKFold(10, shuffle=True, random_state=42).split(idx, 1-fast, can), 1):
    saved[_te] = _k


def plans(reps=5):
    yield "original", 42, saved
    for split, groups in [("molecule",can),("scaffold",scaffold)]:
        for seed in range(42,42+reps):
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            folds = np.zeros(len(idx),int)
            for k,(tr,te) in enumerate(cv.split(idx,fast,groups),1):
                assert set(groups[tr]).isdisjoint(groups[te])
                folds[te] = k
            assert np.all(folds>0)
            yield split,seed,folds


def extra_tens():
    """Only change the outer partitions. The GNN initialization seeds stay fixed."""
    for seed in range(42,47):
        cv = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
        folds = np.zeros(len(idx),int)
        for k,(_,te) in enumerate(cv.split(idx,1-fast,can),1):
            folds[te] = k
        if seed == 42:
            assert np.array_equal(saved,folds)
        else:
            yield "new_ten",seed,folds


def slices(folds):
    for k in sorted(set(folds)):
        tr,te = idx[folds!=k],idx[folds==k]
        assert set(can[tr]).isdisjoint(can[te])
        yield k,tr,te


def stats(score, pred=None, y=fast, t=secs):
    score = np.asarray(score)
    assert np.isfinite(score).all()
    y = np.asarray(y)
    pred = (score>=0) if pred is None else np.asarray(pred,dtype=bool)
    return dict(auc=roc_auc_score(y,score), f1=f1_score(y,pred,average="macro"),
                bacc=balanced_accuracy_score(y,pred), acc=(pred==y).mean(),
                fast_precision=y[pred].mean() if pred.any() else 0.,
                fast_recall=pred[y==1].mean(),slow_as_fast=pred[y==0].sum(),
                fast_as_slow=(~pred[y==1]).sum(),very_slow_as_fast=pred[t>=180].sum(),
                errors_at_60=(~pred[t==60]).sum())
