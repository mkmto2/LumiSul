"""Audit exported predictors on unlabeled inputs and repeat selected fold calculations."""
from pathlib import Path
import tempfile
import warnings
import numpy as np
import pandas as pd
import torch

from analysis.response_spatial.data import SMI,QC,SOURCE,GRAPHS,SITES
from analysis.response_kinetics.data import HERE as KINETIC
from analysis.response_kinetics.train import jobs
from analysis.response_rank.train import SETTINGS
from analysis.response_spatial.short_time import can,scenarios,PROTOCOL
from lumisul_training.models.response_fusion import kernel
from lumisul_training.models.response_hybrid import molecules,tune,predict_kernel,GRID,CAP
from .model import predict,KERNELS,FOLDER,read_kernel
from .train import HERE


def main():
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    raw=pd.read_csv(SOURCE,usecols=[SMI,*QC])
    raw.insert(0,"graph_id",np.arange(1,len(raw)+1))
    kin=KINETIC/"kinetics.csv"
    q=raw.iloc[[34,121,39,111,54,87,38,99]].copy()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"test.csv"
        for case in ["original","shorter"]:
            q.to_csv(path,index=False)
            out=predict(path,"gated",case,GRAPHS,SITES,kin)
            assert len(out)==7 and out.in_training.all() and out.score.is_monotonic_decreasing
            assert (out.graph_delta.abs()<=CAP+1e-7).all()
            np.testing.assert_allclose(out.prior+out.graph_delta,out.score,atol=1.e-7)
            pred=out.set_index("canonical").sort_index()
            q.iloc[::-1].assign(**{"Response Time":9999}).to_csv(path,index=False)
            alt=predict(path,"gated",case,GRAPHS,SITES,kin).set_index("canonical").sort_index()
            np.testing.assert_allclose(pred.score,alt.score,atol=1.e-5)
            q.iloc[[2]].to_csv(path,index=False)
            single=predict(path,"gated",case,GRAPHS,SITES,kin)
            np.testing.assert_allclose(single.score,out[out.graph_id=="40"].score,atol=1.e-5)
            q[[SMI,*QC]].to_csv(path,index=False)
            for key in KERNELS:
                c=predict(path,key,case).set_index("canonical").sort_index()
                assert np.isfinite(c.score).all()
                if key=="nested_mix":
                    np.testing.assert_allclose(c.score,pred.prior,atol=1.e-8)
            sent=q.drop(columns=[QC[0]])
            sent.to_csv(path,index=False)
            try:
                predict(path,"fixed_mix",case)
            except ValueError as exc:
                assert "requires" in str(exc)
            else:
                raise AssertionError("Incomplete QC10 accepted")
            print(case,"QC-only, graph, duplicate, ignored labels, row order and single checks passed")
    # Independently recompute one fold for every protocol/label/split combination.
    from lumisul_training.models.response_hybrid import fit_kernel,FP,FIXED
    K=kernel(raw[SMI].tolist())
    x=raw[QC].to_numpy(float)
    labs=scenarios()
    seen=set()
    for split,seed,scheme,case,f,tr,te,grp in jobs(SETTINGS):
        key=(scheme,case,PROTOCOL[split])
        if key in seen:
            continue
        seen.add(key)
        s,first,_=molecules(K[np.ix_(tr,tr)],x[tr],can[tr],grp[tr],labs[case][tr])
        fit,vals=tune(s)
        d=pd.read_csv(HERE/"oof"/f"{scheme}_{case}.csv")
        o=d[(d.protocol==PROTOCOL[split])&(d.seed==seed)&(d.fold==f)].sort_values("data_row")
        np.testing.assert_array_equal(te+1,o.data_row)
        from lumisul_training.models.response_rank import relevance
        for name,info in [("nested_mix",fit),("fixed_mix",fit_kernel(s.K,s.x,relevance(s.times),FIXED)),
                          ("intercept_fp",fit_kernel(s.K,s.x,relevance(s.times),FP))]:
            a=predict_kernel(info,K[np.ix_(te,tr[first])],x[te])
            np.testing.assert_allclose(a,o[name],atol=1e-10,rtol=0)
    assert len(seen)==9
    print("All three priors match on nine held-out folds")


if __name__=="__main__":
    main()
