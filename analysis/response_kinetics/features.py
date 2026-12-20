"""QC and decomposition of reactant-side approach energies. All inputs are target-free."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .scan import HERE,D,KCAL

# kcal/mol for the first four descriptors; the last two are bond order and e.
KIN = ["cs_rise","cs_work_2p5","cs_strain_2p3","cs_interaction_2p3","cs_wbo_2p3","cs_dq_2p3"]


def summarize(record):
    if record["status"]!="ok":
        raise ValueError(record["status"])
    f = pd.DataFrame([{k:v for k,v in m.items() if k!="xyz"} for m in record["frames"]])
    if len(f)!=len(D) or not np.array_equal(f.target,D):
        raise ValueError("Incomplete reaction scan")
    i = record["atom_1based"]-1
    xyz = np.stack([x["xyz"] for x in record["frames"]])
    if record["symbols"][i]!="C" or record["symbols"][-4:]!=list("SOOO"):
        raise ValueError("Wrong incoming nucleophile or target atom")
    d = np.linalg.norm(xyz[:,i]-xyz[:,-4],axis=1)
    if not np.allclose(f.actual,d,atol=1e-6) or not np.isfinite(xyz).all():
        raise ValueError("Scan coordinates disagree with the C-S distances")
    e = (f.energy.to_numpy()-f.energy.iloc[0])*KCAL
    upto = D.index(2.1)+1
    rise = e[:upto]-np.minimum.accumulate(e[:upto])
    a = f.iloc[0]
    b = f.iloc[D.index(2.3)]
    strain = (b.probe+b.so3-a.probe-a.so3)*KCAL
    work = e[D.index(2.3)]
    row = dict(cs_rise=float(rise.max()),cs_work_2p5=e[D.index(2.5)],
               cs_strain_2p3=strain,cs_interaction_2p3=work-strain,cs_wbo_2p3=b.cs_wbo,
               cs_dq_2p3=b.so3_charge-a.so3_charge,work_2p3=work,end_work=e[-1],
               max_dev=np.max(np.abs(d-D)),max_other_wbo=f.other_wbo.max(),
               max_so=f.max_so.max(),max_ratio=f.max_bond_ratio.max(),last_wbo=f.cs_wbo.iloc[-1],
               max_bias=f.bias_kcal.max(),probe_strain=(b.probe-a.probe)*KCAL,
               first_charge=a.so3_charge,steps=f.iterations.sum())
    if not np.isfinite(list(row.values())).all():
        raise ValueError("Non-finite path feature")
    flags = []
    if row["max_dev"]>.07 or np.any(np.diff(d)>=0):
        flags.append("distance")
    if row["max_ratio"]>1.30 or row["max_so"]>1.80:
        flags.append("fragment")
    if row["max_other_wbo"]>.30:
        flags.append("other_bond")
    if row["last_wbo"]<.20:
        flags.append("no_contact")
    row["qc"] = ",".join(flags) or "ok"
    f["relative_kcal"] = e
    return row,f


def collect(folder):
    manifest = pd.read_csv(folder/"manifest.csv",dtype={"graph_id":str})
    if (manifest.duplicated(["graph_id","atom_1based"]).any() or
        not np.allclose(manifest.groupby("graph_id").weight.sum(),1.)):
        raise ValueError("Candidate manifest mismatch")
    paths,points = [],[]
    for rec in manifest.drop_duplicates("key").itertuples():
        obj = json.loads((folder/"paths"/(rec.key+".json")).read_text())
        if rec.key!=obj["key"] or rec.atom_1based!=obj["atom_1based"]:
            raise ValueError("Stale reaction path")
        row,f = summarize(obj)
        paths.append(dict(key=rec.key,**row))
        points.append(f.assign(key=rec.key))
    unique = pd.DataFrame(paths)
    print(unique.qc.value_counts(),flush=True)
    print(unique.describe().T.round(3).to_string())
    candidates = manifest.merge(unique,validate="many_to_one",on="key")
    candidates.to_csv(folder/"site_paths.csv",index=False)
    pd.concat(points,ignore_index=True).to_csv(folder/"scan_points.csv",index=False)
    pooled = []
    for gid,g in candidates.groupby("graph_id",sort=False):
        valid = g[g.qc=="ok"]
        if valid.empty:
            raise ValueError(f"No validated path for {gid}")
        z = np.average(valid[KIN].to_numpy(),axis=0,weights=valid.weight)
        pooled.append(dict(graph_id=gid,canonical=g.canonical.iloc[0],
            geometry_sha256=g.geometry_sha256.iloc[0],kept=len(valid),n_sites=len(g),
            retained_weight=valid.weight.sum(),**dict(zip(KIN,z))))
    out = pd.DataFrame(pooled)
    out.to_csv(folder/"kinetics.csv",index=False)
    print("Total",len(out),"molecules (including repeated records)",out.kept.sum(),"paths retained")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE)
    collect(p.parse_args().out)
