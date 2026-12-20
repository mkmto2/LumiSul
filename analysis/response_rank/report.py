"""Within-test-fold ranking metrics. No cross-fold comparison of absolute scores."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from analysis.response_spatial.short_time import (
    PROTOCOL,scenarios,can,scaffold,partitions,plans,extra_tens
)
from lumisul_training.models.response_rank import relevance
from .train import SETTINGS,HERE

MODELS = ["dmpnn_rank","dmpnn_cls","fp_gain","fp_rank","fp_cls","spatial_cls"]
BUDGETS = [10,20,30,50]
KEY = ["case","scheme","protocol"]
OUT = HERE/"results"


def selection(scores,k):
    """Expected selection credit for uniform random ordering of exact score ties."""
    if not 1<=k<=len(scores):
        raise ValueError("Screening budget incompatible with this fold")
    edge = np.sort(scores)[-k]
    above = scores>edge
    at = scores==edge
    return above.astype(float)+at*(k-above.sum())/at.sum()


def ndcg(scores,gain,k):
    disc = 1/np.log2(np.arange(2,k+2))
    order = np.argsort(-scores,kind="stable")
    _,idx,count = np.unique(scores,return_inverse=True,return_counts=True)
    tie_avg = np.bincount(idx,weights=gain)/count
    return (tie_avg[idx[order[:k]]]@disc)/(np.sort(gain)[::-1][:k]@disc)


def evaluate_fold(mol,method,nfolds):
    t = mol.seconds.to_numpy()
    y = mol.fast_credit.to_numpy()
    s = mol[method].to_numpy()
    rank = rankdata(-s,method="average")
    n = len(t)
    pct = 1-(rank-.5)/n
    ordered = t[:,None]<t[None,:]
    pairs = ordered.sum()
    correct = ((s[:,None]>s[None,:])+.5*(s[:,None]==s[None,:]))[ordered].sum()
    rows = dict(n_pairs=pairs,correct=correct,random_rate=y.mean())
    for b in BUDGETS:
        k = b//nfolds
        mass = selection(s,k)
        rows["hits"+str(b)] = mass@y
        rows["ndcg"+str(b)] = ndcg(s,relevance(t),k)
        if b==30:
            rows["log_time"] = mass@np.log(t)
            rows["very_slow"] = mass@mol.slow180_credit.to_numpy()
            chosen = mass
    return rows,rank,pct,chosen


def run_setting(scheme,case):
    table = pd.read_csv(HERE/"oof"/f"{scheme}_{case}.csv")
    assert len(table)==len(can)*15 and np.isfinite(table[MODELS]).all().all()
    assert table.scheme.eq(scheme).all() and table.case.eq(case).all()
    assert np.allclose(table.dmpnn_rank,table.fp_gain+table.correction)
    original = {(PROTOCOL[k],s):(k,v) for k,s,v in [*plans(),*extra_tens()]}
    results,positions = [],[]
    for (p,seed),rep in table.groupby(["protocol","seed"]):
        r = rep.sort_values("data_row").copy()
        split,init = original[p,seed]
        fold,groups = partitions(split,init,scheme=="linked")
        assert np.array_equal(r.data_row,1+np.arange(len(can)))
        assert np.array_equal(r.seconds,scenarios()[case])
        assert np.array_equal(r.fold,fold)
        assert r.groupby(groups).fold.nunique().max()==1
        assert r.groupby(can).fold.nunique().max()==1
        if split=="scaffold":
            assert r.groupby(scaffold).fold.nunique().max()==1
        r["canonical"]=can
        r["fast_credit"]=(r.seconds<=60).astype(float)
        r["slow180_credit"]=(r.seconds>=180).astype(float)
        agg = {key:"mean" for key in MODELS+["fast_credit","slow180_credit"]}
        agg.update(fold="first",seconds="median",data_row=lambda v:"|".join(map(str,v)))
        mol = r.groupby("canonical",as_index=False).agg(agg)
        assert len(mol)==125
        total = mol.fold.nunique()
        for f,m in mol.groupby("fold"):
            tr = r[r.fold!=f].groupby("canonical").seconds.median().to_numpy()
            assert r.loc[r.fold==f,"ordered_pairs"].eq((tr[:,None]<tr[None,:]).sum()).all()
            assert r.loc[r.fold==f,"training_molecules"].eq(len(tr)).all()
            info = dict(case=case,scheme=scheme,protocol=p,seed=seed,fold=f)
            pos = m[["canonical","data_row","seconds","fast_credit"]].copy().assign(**info)
            for name in MODELS:
                vals,rank,pct,mass = evaluate_fold(m,name,total)
                results.append(dict(**info,method=name,**vals))
                pos[name+"_rank"] = rank
                pos[name+"_pct"] = pct
                pos[name+"_picked"] = mass
            positions.append(pos)
    return pd.DataFrame(results),pd.concat(positions,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    fold,rank = (pd.concat(blocks,ignore_index=True) for blocks in zip(
        *(run_setting(*s) for s in SETTINGS)))
    fold.to_csv(OUT/"per_fold.csv",index=False)
    rank.to_csv(OUT/"molecule_ranks.csv",index=False,encoding="utf-8-sig")
    per = []
    for key,t in fold.groupby(KEY+["method","seed"]):
        row = dict(zip(KEY+["method","seed"],key))
        row["random_hits30"] = 30*t.random_rate.mean()
        row["concordance"] = t.correct.sum()/t.n_pairs.sum()
        row["geo_seconds30"] = np.exp(t.log_time.sum()/30)
        row["very_slow30"] = t.very_slow.sum()
        for b in BUDGETS:
            row[f"hits{b}"] = t[f"hits{b}"].sum()
            row[f"p{b}"] = row[f"hits{b}"]/b
            row[f"ndcg{b}"] = t[f"ndcg{b}"].mean()
        per.append(row)
    per = pd.DataFrame(per)
    per["lift30"] = per.hits30/per.random_hits30
    per.to_csv(OUT/"per_repeat.csv",index=False)
    grouped = per.groupby(KEY+["method"])
    assert (grouped.size()==5).all() and len(per)==270
    summary = grouped.mean(numeric_only=True).drop(columns="seed")
    summary[["sd_hits30","sd_ndcg30"]] = grouped[["hits30","ndcg30"]].std()
    summary.to_csv(OUT/"summary.csv")
    reference = pd.read_csv(HERE.parent/"response_kinetics"/"results"/"evaluation_repeats.csv")
    for prev,now in [("fp","fp_cls"),("base","spatial_cls"),("kinetic","dmpnn_cls")]:
        keys = KEY+["seed"]
        old = reference[reference.method==prev].set_index(keys).sort_index()
        new = per[per.method==now].set_index(keys).sort_index()
        assert old.index.equals(new.index)
        np.testing.assert_allclose(old.hits30,new.hits30,atol=1e-10)
    paired=[]
    for keys,t in per.groupby(KEY):
        for alt in MODELS[1:]:
            entry = dict(zip(KEY,keys),control=alt)
            for metric in ["hits30","ndcg30","concordance","geo_seconds30","very_slow30"]:
                wide = t.pivot(index="seed",columns="method",values=metric)
                d = wide.dmpnn_rank-wide[alt]
                entry["delta_"+metric]=d.mean()
                if metric in ("hits30","ndcg30"):
                    entry[metric+"_wins"]=(d>1e-10).sum()
                    entry[metric+"_ties"]=(d.abs()<=1e-10).sum()
                    entry[metric+"_min"]=d.min()
                    entry[metric+"_max"]=d.max()
            paired.append(entry)
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    # Descriptive consensus only. Performance above uses each test fold separately.
    data = rank[(rank.scheme=="fixed")&(rank.case=="original")]
    for protocol,g in data.groupby("protocol"):
        names = {m+"_pct":"mean" for m in MODELS}
        names.update({"dmpnn_rank_picked":"sum","dmpnn_cls_picked":"sum","canonical":"first",
                      "seconds":"first","fast_credit":"first"})
        board=g.groupby("data_row",as_index=False).agg(names).sort_values(
            ["dmpnn_rank_pct","canonical"],ascending=[False,True])
        board.insert(0,"consensus_rank",board.dmpnn_rank_pct.rank(ascending=False,method="min").astype(int))
        board.to_csv(OUT/f"consensus_{protocol}.csv",index=False,encoding="utf-8-sig")
    print(summary.loc[("original","fixed"),["hits30","ndcg30","concordance","geo_seconds30","very_slow30"]].round(4))


if __name__=="__main__":
    main()
