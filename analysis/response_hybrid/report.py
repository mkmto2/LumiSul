"""Compare against the saved classifiers/rankers without looking across test folds."""
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.response_rank.train import SETTINGS,KEY,HERE as OLD
from analysis.response_rank.report import evaluate_fold,BUDGETS
from analysis.response_spatial.short_time import (
    PROTOCOL,can,scaffold,plans,extra_tens,partitions,scenarios
)
from lumisul_training.models.response_hybrid import WEIGHTS,GRID,CAP
from .train import HERE

OUT=HERE/"results"
BASE=["case","scheme","protocol"]
FOLD=BASE+["seed","fold"]
METHODS=["dmpnn_rank","selected_rank","fp_gain","legacy_quarter","intercept_fp",
         "fixed_mix","nested_mix","bounded","gated"]


def read(scheme,case):
    name=scheme+"_"+case
    panel=pd.read_csv(HERE/"oof"/(name+".csv"))
    choice=pd.read_csv(HERE/"oof"/(name+"_choices.csv"))
    assert not choice.duplicated(FOLD).any() and len(choice)==100
    assert choice.alpha_sum.abs().max()<1e-8
    assert choice.w.isin(WEIGHTS).all()
    for _,r in choice.iterrows():
        k=np.argmax([r[f"kernel_{j}_{a}_{l}"] for j,a,l in GRID])
        assert (r.kind,r.qc_weight,r.lam)==GRID[k]
        assert r.w==WEIGHTS[np.argmax([r[f"gate_{w}"] for w in WEIGHTS])]
    panel=panel.merge(choice[FOLD+["w"]],on=FOLD+["w"],validate="m:1")
    old=pd.read_csv(OLD/"oof"/(name+".csv"))
    slim=pd.read_csv(OLD.parent/"response_rank_select"/"oof"/(name+".csv"))
    panel=panel.merge(old[KEY+["fp_gain","correction","dmpnn_rank"]],on=KEY,validate="1:1")
    panel=panel.merge(slim[KEY+["selected_rank"]],on=KEY,validate="1:1")
    assert len(panel)==len(can)*15
    panel["legacy_quarter"]=panel.fp_gain+.25*panel.correction
    panel["delta"]=panel.w*panel["corr"]
    assert panel["corr"].abs().max()<=CAP+1e-7
    np.testing.assert_allclose(panel.gated,panel.nested_mix+panel.delta,atol=1e-6)
    np.testing.assert_allclose(panel.bounded,panel.nested_mix+panel["corr"],atol=1e-6)
    assert np.isfinite(panel[METHODS]).all().all()
    return panel,choice


def main():
    OUT.mkdir(exist_ok=True)
    designs={(PROTOCOL[sp],seed):(sp,f) for sp,seed,f in [*plans(),*extra_tens()]}
    times=scenarios()
    fold,selection,diagnostic,choices=[],[],[],[]
    for scheme,case in SETTINGS:
        d,choice=read(scheme,case)
        choices.append(choice)
        for (proto,seed),part in d.groupby(["protocol","seed"]):
            q=part.sort_values("data_row").copy()
            sp,init=designs[proto,seed]
            folds,g=partitions(sp,init,scheme=="linked")
            assert np.array_equal(q.data_row,1+np.arange(len(can)))
            assert np.array_equal(q.seconds,times[case]) and np.array_equal(q.fold,folds)
            assert q.groupby(g).fold.nunique().max()==1 and q.groupby(can).fold.nunique().max()==1
            if sp=="scaffold":
                assert q.groupby(scaffold).fold.nunique().max()==1
            q["canonical"]=can
            q["fast_credit"]=(q.seconds<=60).astype(float)
            q["slow180_credit"]=(q.seconds>=180).astype(float)
            agg={m:"mean" for m in METHODS+["fast_credit","slow180_credit","correction","delta","corr"]}
            agg.update(fold="first",seconds="median",data_row=lambda ids:"|".join(map(str,ids)))
            mol=q.groupby("canonical",as_index=False).agg(agg)
            assert len(mol)==125
            info=dict(case=case,scheme=scheme,protocol=proto,seed=seed)
            for name,prior,corr in [("old","fp_gain","correction"),("raw_bounded","nested_mix","corr"),
                                    ("gated","nested_mix","delta")]:
                a=q[prior]; b=q[corr]
                diagnostic.append(dict(**info,method=name,prior_sd=a.std(),delta_sd=b.std(),
                    ratio=b.std()/a.std(),pearson=a.corr(b),abs_max=b.abs().max()))
            for f,sub in mol.groupby("fold"):
                position=sub.copy().assign(**info)
                for name in METHODS:
                    vals,rank,pct,mass=evaluate_fold(sub,name,mol.fold.nunique())
                    fold.append(dict(**info,fold=f,method=name,**vals))
                    position[name+"_rank"]=rank
                    position[name+"_picks"]=mass
                    position[name+"_pct"]=pct
                selection.append(position)
    ranks=pd.concat(selection,ignore_index=True)
    ranks.to_csv(OUT/"molecule_ranks.csv",index=False,encoding="utf-8-sig")
    choices=pd.concat(choices,ignore_index=True)
    choices[BASE+["seed","fold","kind","qc_weight","lam","w","alpha_sum"]].to_csv(
        OUT/"choices.csv",index=False)
    diag=pd.DataFrame(diagnostic)
    diag.to_csv(OUT/"diagnostics_by_repeat.csv",index=False)
    diag.groupby(BASE+["method"]).mean(numeric_only=True).drop(columns="seed").to_csv(OUT/"diagnostics.csv")
    details=pd.DataFrame(fold)
    details.to_csv(OUT/"per_fold.csv",index=False)
    rows=[]
    for key,t in details.groupby(BASE+["method","seed"]):
        row=dict(zip(BASE+["method","seed"],key))
        for b in BUDGETS:
            row[f"hits{b}"]=t[f"hits{b}"].sum()
            row[f"p{b}"]=row[f"hits{b}"]/b
            row[f"ndcg{b}"]=t[f"ndcg{b}"].mean()
        row.update(very_slow30=t.very_slow.sum(),concordance=t.correct.sum()/t.n_pairs.sum(),
                   geo_seconds30=np.exp(t.log_time.sum()/30))
        rows.append(row)
    per=pd.DataFrame(rows)
    assert len(per)==45*len(METHODS) and not per.isna().any().any()
    for directory,methods in [(OLD,["dmpnn_rank","fp_gain"]),(OLD.parent/"response_rank_select",["selected_rank"])]:
        ref=pd.read_csv(directory/"results"/"per_repeat.csv")
        keys=BASE+["method","seed"]
        v=per[per.method.isin(methods)].set_index(keys).sort_index()
        b=ref[ref.method.isin(methods)].set_index(keys).sort_index()
        assert v.index.equals(b.index)
        for m in ["hits30","ndcg30","concordance","very_slow30","geo_seconds30"]:
            np.testing.assert_allclose(v[m],b[m],atol=1e-10)
    per.to_csv(OUT/"per_repeat.csv",index=False)
    groups=per.groupby(BASE+["method"])
    assert groups.size().eq(5).all()
    summary=groups.mean(numeric_only=True).drop(columns="seed")
    summary[["sd_hits30","sd_ndcg30"]]=groups[["hits30","ndcg30"]].std()
    summary.to_csv(OUT/"summary.csv")
    diffs=[]
    for key,t in per.groupby(BASE):
        for mode,baseline in [("intercept_fp","fp_gain"),("legacy_quarter","dmpnn_rank"),
                              ("fixed_mix","dmpnn_rank"),("nested_mix","dmpnn_rank"),
                              ("gated","dmpnn_rank"),("gated","nested_mix"),("bounded","nested_mix"),
                              ("fixed_mix","nested_mix")]:
            a=t[t.method==mode].set_index("seed")
            b=t[t.method==baseline].set_index("seed")
            r=dict(zip(BASE,key),method=mode,baseline=baseline)
            for metric in ["hits30","ndcg30","very_slow30","concordance","geo_seconds30"]:
                diff=a[metric]-b[metric]
                r["delta_"+metric]=diff.mean()
                r["better_"+metric]=int(((diff if metric not in ("very_slow30","geo_seconds30") else -diff)>1e-9).sum())
                r["same_"+metric]=int((diff.abs()<=1e-9).sum())
            diffs.append(r)
    pd.DataFrame(diffs).to_csv(OUT/"paired.csv",index=False)
    focus=ranks[(ranks.scheme=="fixed")&(ranks.case=="original")&(ranks.protocol=="scaffold5")]
    cols={m+"_picks":"sum" for m in METHODS}
    cols.update({k:"mean" for k in ["correction","delta","fp_gain","nested_mix_pct","gated_pct","fixed_mix_pct"]})
    cols.update(canonical="first",seconds="first")
    board=focus.groupby("data_row",as_index=False).agg(cols).sort_values("nested_mix_pct",ascending=False)
    board.to_csv(OUT/"scaffold_review.csv",index=False,encoding="utf-8-sig")
    print(summary.loc[("original","fixed"),["hits30","ndcg30","very_slow30","concordance","hits10","geo_seconds30"]].round(4).to_string())


if __name__=="__main__":
    main()
