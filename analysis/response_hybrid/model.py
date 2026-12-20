"""Reproducible full-data fits and label-free ranking with QC10 alone or an optional graph."""
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from rdkit import Chem
import torch

from analysis.response_spatial.data import SMI,QC,SOURCE,SITES
from analysis.response_kinetics.data import inputs,WIDTH,FEATURES,KIN
from lumisul_training.models.response_fusion import kernel,make_batch,scale_graphs,network
from lumisul_training.models.response_rank import train_ranker,graph_correction
from lumisul_training.models.response_hybrid import (
    CAP,PENALTY,WEIGHTS,GRID,PRIOR_MULTIPLIER,molecules,predict_kernel
)

HERE=Path(__file__).resolve().parent
FOLDER=HERE/"models"
KERNELS=("nested_mix","fixed_mix","intercept_fp")
MODES=(*KERNELS,"gated")


def export_kernel(path,fit,smiles,case):
    kind,qc_weight,lam=fit["params"]
    items={k:v for k,v in fit.items() if k!="params"}
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(out,**items,kind=kind,qc_weight=qc_weight,lam=lam,scenario=case,
                            scale=PRIOR_MULTIPLIER,smiles=np.asarray(smiles,dtype=str),
                            columns=np.asarray(QC),version="qc10_rank_v1")
    tmp.replace(path)


def read_kernel(path):
    with np.load(path,allow_pickle=False) as archive:
        if (str(archive["version"])!="qc10_rank_v1" or archive["columns"].tolist()!=QC
                or float(archive["scale"])!=PRIOR_MULTIPLIER):
            raise ValueError("Incompatible QC10 ranking kernel")
        fit={k:archive[k] for k in ("mean","std","reference","alpha","intercept")}
        fit["params"]=(str(archive["kind"]),float(archive["qc_weight"]),float(archive["lam"]))
        smiles=archive["smiles"].tolist()
    if (fit["reference"].shape!=(len(smiles),len(QC)) or fit["alpha"].shape!=(len(smiles),)
            or abs(fit["alpha"].sum())>1e-8 or np.any(fit["std"]<=0)):
        raise ValueError("Invalid stored kernel coefficients or transform")
    return fit,smiles


def fit_all(graph=True):
    from analysis.response_spatial.short_time import can,scenarios,partitions,plans,RAW,ALL
    from .train import regressors,select_weight
    torch.set_num_threads(1)
    df=pd.read_csv(SOURCE,usecols=[SMI,*QC])
    if graph:
        _,ids,_,graphs=inputs()
        assert np.array_equal(can,ids)
        scale=scale_graphs(graphs)
        batch=make_batch(scale,graphs,"cpu")
    K=kernel(df[SMI].tolist())
    split,_,fold=next(s for s in plans() if s[0]=="scaffold")
    seconds=scenarios()
    FOLDER.mkdir(parents=True,exist_ok=True)
    params=[]
    for case in (RAW,ALL):
        _,groups=partitions(split,fold,case==ALL)
        data,first,pool=molecules(K,df[QC].to_numpy(float),can,groups,seconds[case])
        smiles=df[SMI].iloc[first].tolist()
        fits,trace=regressors(data)
        for name,fit in fits.items():
            export_kernel(FOLDER/f"{case}_{name}.npz",fit,smiles,case)
        pd.DataFrame([dict(kind=k,qc_weight=a,lam=l,objective=v) for (k,a,l),v in zip(GRID,trace)]
                    ).to_csv(FOLDER/f"{case}_grid.csv",index=False)
        fit=fits["nested_mix"]
        print(case,len(smiles),"molecules",len(np.unique(data.group)),"groups",fit["params"],flush=True)
        if not graph:
            continue
        ranking,w,ws=select_weight(data,pool,graphs,1714)
        states=[]
        seeds=(1710,1711,1712)
        for seed in seeds:
            states.extend(train_ranker(scale,batch,ranking,seed,WIDTH,cap=CAP,penalty=PENALTY))
        blob=dict(task="qc10_bounded_v1",smiles=smiles,fit=fit,scale=scale,w=w,cap=CAP,
                  penalty=PENALTY,scenario=case,seeds=seeds,states=states,columns=QC+FEATURES+KIN,
                  node=graphs[0].node_feature_names,edge=graphs[0].edge_feature_names)
        path=FOLDER/f"{case}_gated.pt"
        tmp=path.with_suffix(".tmp")
        torch.save(blob,tmp)
        tmp.replace(path)
        params.append(dict(case=case,weight=w,**{f"cv_{weight}":s for weight,s in zip(WEIGHTS,ws)}))
        print(case,"gate",w,"states",len(states),flush=True)
    if graph:
        pd.DataFrame(params).to_csv(FOLDER/"weights.csv",index=False)


def predict(source,method="nested_mix",case="original",graphs=None,sites=None,kinetics=None,folder=FOLDER):
    if case not in ("original","shorter") or method not in MODES:
        raise ValueError("Unknown time scenario or model")
    graph=method=="gated"
    if graph:
        # Only use locally fitted, trusted graph files. QC10 kernels are pickle-free.
        blob=torch.load(folder/f"{case}_gated.pt",map_location="cpu",weights_only=False)
        if (blob["task"]!="qc10_bounded_v1" or blob["scenario"]!=case or
                blob["columns"]!=QC+FEATURES+KIN or blob["w"] not in WEIGHTS):
            raise ValueError("Graph model schema mismatch")
        fit,reference=blob["fit"],blob["smiles"]
    else:
        fit,reference=read_kernel(folder/f"{case}_{method}.npz")
    cols=[SMI] if method=="intercept_fp" else [SMI,*QC]
    table=pd.read_csv(source,usecols=lambda k:k in ["graph_id",*cols],dtype={"graph_id":str})
    if table.empty or not set(cols).issubset(table.columns):
        raise ValueError(f"Input requires nonempty rows and {cols}")
    if "graph_id" not in table:
        table["graph_id"]=np.arange(1,len(table)+1).astype(str)
    if table.graph_id.isna().any() or table.graph_id.duplicated().any():
        raise ValueError("Expected unique row identifiers")
    smiles=table[SMI].tolist()
    mols=[Chem.MolFromSmiles(s) for s in smiles]
    if any(m is None for m in mols):
        raise ValueError("Invalid reactant SMILES")
    canonical=[Chem.MolToSmiles(m) for m in mols]
    x=table[QC].to_numpy(float) if method!="intercept_fp" else np.zeros((len(table),len(QC)))
    if not np.isfinite(x).all():
        raise ValueError("QC descriptors must be finite")
    prior=predict_kernel(fit,kernel(smiles,reference),x)
    corr=np.zeros(len(prior))
    w=blob["w"] if graph else 0.
    if w:
        if not all([graphs,sites,kinetics]):
            raise ValueError("A nonzero graph weight needs --graphs, --sites and --kinetics")
        df,ids,_,g=inputs(source,graphs,sites,kinetics)
        if (not np.array_equal(ids,canonical) or not np.array_equal(df.graph_id,table.graph_id) or
                g[0].node_feature_names!=blob["node"] or g[0].edge_feature_names!=blob["edge"] or
                g[0].global_feature_names!=blob["columns"]):
            raise ValueError("Graph identity or schema mismatch")
        batch=make_batch(blob["scale"],g,"cpu")
        net=network(blob["scale"],WIDTH).eval()
        scores=[]
        with torch.inference_mode():
            for state in blob["states"]:
                net.load_state_dict(state)
                scores.append(graph_correction(net(batch)[:,0],blob["cap"]).numpy())
        corr=np.mean(scores,axis=0)
    known={Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in reference}
    rows=pd.DataFrame(dict(canonical=canonical,graph_id=table.graph_id,prior=prior,
                           graph_delta=w*corr,score=prior+w*corr))
    if not np.isfinite(rows.score).all():
        raise ValueError("Invalid rank score")
    out=rows.groupby("canonical",as_index=False).agg(dict(graph_id=lambda s:"|".join(sorted(s)),
                  score="mean",prior="mean",graph_delta="mean"))
    out["in_training"]=out.canonical.isin(known)
    out["graph_weight"]=w
    out=out.sort_values(["score","canonical"],ascending=[False,True]).reset_index(drop=True)
    out.insert(0,"rank",out.score.rank(ascending=False,method="min").astype(int))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","predict"])
    p.add_argument("--kernel-only",action="store_true")
    p.add_argument("--method",choices=MODES,default="nested_mix")
    p.add_argument("--case",choices=["original","shorter"],default="original")
    for key in ["input","output","graphs","sites","kinetics"]:
        p.add_argument("--"+key,type=Path)
    p.add_argument("--top",type=int)
    p.add_argument("--novel-only",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="The usage of .*scatter.* can be accelerated.*")
    if a.action=="fit":
        if a.input or a.output or a.graphs or a.sites or a.kinetics:
            p.error("Fit uses the curated training set only")
        fit_all(not a.kernel_only)
        return
    if not a.input or not a.output or a.output.suffix.lower()!=".csv" or (a.top is not None and a.top<=0):
        p.error("Provide --input and --output CSV and an optional positive --top")
    if a.output.resolve() in {q.resolve() for q in (a.input,a.sites,a.kinetics,SOURCE,SITES) if q}:
        p.error("Choose a separate output CSV")
    out=predict(a.input,a.method,a.case,a.graphs,a.sites,a.kinetics)
    if a.novel_only:
        out=out[~out.in_training].copy()
        out["rank"]=out.score.rank(ascending=False,method="min").astype(int)
    if a.top:
        out=out[out["rank"]<=a.top]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.output,index=False,encoding="utf-8-sig")
    print(len(out),"unique molecules",a.method,a.case)


if __name__=="__main__":
    main()
