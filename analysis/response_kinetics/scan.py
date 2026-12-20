"""Constrained sulfite attack at reactant-only candidate carbons. No target or adduct input."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.spatial.distance import cdist

from lumisul_training.features.site_spatial import geometry,coordinate_digest,parse_fukui

HERE = Path(__file__).resolve().parent
SPATIAL = HERE.parent/"response_spatial"/"features"
ROOT = HERE.parents[1]
SOURCE = ROOT/"molecular_data"/"dataset_multiwfn_E_curated_stddft_v2.csv"
GRAPHS = ROOT/"molecular_data"/"new_multiwfn_E_curated"
SMI = "Pre-binding SMILES"
CACHE = HERE/"paths"
D = (3.4,3.0,2.7,2.5,2.3,2.1,1.95,1.8)
KCAL = 627.509474
ENV = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
ARGS = ["--gfn","2","--alpb","water","--norestart"]


def place(mol,xyz,i):
    """Launch along the less crowded normal, rotating O atoms to avoid clashes."""
    nb = sorted(a.GetIdx() for a in mol.GetAtomWithIdx(int(i)).GetNeighbors())
    if len(nb)!=3:
        raise ValueError("Expected sp2 carbon with three neighbours")
    bonds = xyz[nb]-xyz[i]
    w = np.linalg.svd(bonds/np.linalg.norm(bonds,axis=1,keepdims=True))[-1][-1]
    u = bonds[0]-w*np.dot(w,bonds[0])
    u /= np.linalg.norm(u)
    v = np.cross(w,u)
    pt = Chem.GetPeriodicTable()
    r = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    radii = r[:,None]+np.array([1.8,1.52,1.52,1.52])
    arrangements = []
    for axis in (w,-w):
        for phase in np.arange(12)*np.pi/18:
            theta = phase+np.arange(3)*2*np.pi/3
            s = xyz[i]+D[0]*axis
            so3 = np.vstack([s,s+.55*axis+1.41*(np.cos(theta[:,None])*u+np.sin(theta[:,None])*v)])
            dist = cdist(xyz,so3)
            clash = np.sum((radii/dist)**12)
            arrangements.append((clash,so3))
    return nb,np.vstack([xyz,min(arrangements,key=lambda a:a[0])[1]])


def control(i,j,nb,d):
    # Carbon goes from trigonal toward tetrahedral. S enters lone-pair first.
    a = 90+16*np.clip((2.8-d),0.,1.)
    s = f"$constrain\n force constant=0.6\n distance: {i+1},{j+1},{d}\n"
    s += "".join(f" angle: {n+1},{i+1},{j+1},{a:.5f}\n" for n in nb)
    s += "".join(f" angle: {i+1},{j+1},{n+1},111.0\n" for n in range(j+1,j+4))
    return s+"$end\n"


def xyzfile(symbols,xyz):
    lines = [f"{a} {x:.12f} {y:.12f} {z:.12f}" for a,(x,y,z) in zip(symbols,xyz)]
    return str(len(symbols))+"\nC-S approach\n"+"\n".join(lines)+"\n"


def run(exe,tmp,symbols,x,q,inp,log):
    (tmp/"input.xyz").write_text(xyzfile(symbols,x),encoding="ascii")
    args = [exe,"input.xyz",*ARGS,"--chrg",str(q)]
    if inp:
        (tmp/"ctrl.inp").write_text(inp,encoding="ascii")
        args += ["--opt","loose","--input","ctrl.inp","--cycles","400"]
    for name in ["xtbopt.xyz","charges","wbo",".xtboptok","NOT_CONVERGED"]:
        (tmp/name).unlink(missing_ok=True)
    res = subprocess.run(args,cwd=tmp,env=ENV,capture_output=True,text=True,
                         errors="replace",timeout=100)
    out = res.stdout+"\n"+res.stderr
    log.write(" ".join(args)+"\n"+(inp or "")+out+"\n")
    charge = re.search(r"net charge\s+([-+]?\d+)",out)
    if (res.returncode or "normal termination of xtb" not in out or
        "convergence criteria satisfied" not in out or "failed to converge" in out.lower()
        or "abnormal termination" in out.lower() or not charge or int(charge[1])!=q):
        raise ValueError(f"xTB failed for charge {q}, code {res.returncode}, {out[-180:]}")
    if inp:
        ok = re.search(r"GEOMETRY OPTIMIZATION CONVERGED AFTER\s+(\d+)",out)
        if (not ok or not (tmp/".xtboptok").is_file() or out.count("constraining angle")!=6
                or out.count("constraining bond")!=1):
            raise ValueError("Missing geometry convergence or constraints")
        lines = (tmp/"xtbopt.xyz").read_text().splitlines()
        fields = [l.split() for l in lines[2:] if l.strip()]
        if [l[0] for l in fields]!=symbols:
            raise ValueError("xTB atom reordering")
        xyz = np.array([l[1:4] for l in fields],float)
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid geometry")
        return xyz,int(ok[1]),float(lines[1].split()[1])
    energy = float(re.search(r"\| TOTAL ENERGY\s+([-+\d.E]+) Eh",out)[1])
    if not np.isfinite(energy):
        raise ValueError("Invalid single-point energy")
    return energy


def path_input(mol,xyz,i,exe_id):
    nb,start = place(mol,xyz,i)
    j = len(xyz)
    syms = [a.GetSymbol() for a in mol.GetAtoms()]+list("SOOO")
    q = Chem.GetFormalCharge(mol)-2
    ctrls = [control(i,j,nb,d) for d in D]
    stamp = [exe_id,ARGS,"loose400-v1",q,xyzfile(syms,start),ctrls]
    key = hashlib.sha256(json.dumps(stamp).encode()).hexdigest()
    bonds = [(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return key,(syms,q,start,ctrls,bonds,i,nb)


def calculate(exe,cache,key,task):
    dest = cache/(key+".json")
    if dest.is_file():
        return json.loads(dest.read_text())["status"]
    symbols,q,x,ctrls,bonds,i,nb = task
    j = len(x)-4
    record = dict(key=key,atom_1based=i+1,charge=q,symbols=symbols,frames=[],status="ok")
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        tmp = Path(folder)
        with gzip.open(tmp/"run.log.gz","wt",encoding="utf8",compresslevel=2) as log:
            try:
                orig = cdist(x[:j],x[:j])
                b1,b2 = np.array(bonds).T
                for d,inp in zip(D,ctrls):
                    x,steps,biased = run(exe,tmp,symbols,x,q,inp,log)
                    # Recompute without any restraints at this geometry, not the penalized energy.
                    e = run(exe,tmp,symbols,x,q,None,log)
                    charge = np.loadtxt(tmp/"charges")
                    if len(charge)!=len(x) or not np.isclose(charge.sum(),q,atol=1e-5):
                        raise ValueError("Invalid partial charges")
                    bo = np.loadtxt(tmp/"wbo",ndmin=2)
                    wbo = 0.
                    other = 0.
                    for a,b,val in bo:
                        a,b = sorted([int(a)-1,int(b)-1])
                        if a==i and b==j:
                            wbo = float(val)
                        elif a<j<=b:
                            other = max(other,float(val))
                    distances = cdist(x[:j],x[j:])
                    ds = cdist(x[:j],x[:j])
                    f = dict(target=d,actual=float(distances[i,0]),energy=e,iterations=steps,
                             bias_kcal=(biased-e)*KCAL,cs_wbo=wbo,other_wbo=other,
                             so3_charge=float(charge[j:].sum()),
                             max_bond_ratio=float(np.max(ds[b1,b2]/orig[b1,b2])),
                             other_cs=float(np.min(np.delete(distances[:,0],i))),
                             max_so=float(np.linalg.norm(x[j+1:]-x[j],axis=1).max()),
                             xyz=np.round(x,9).tolist())
                    if d in (D[0],2.3):
                        f["probe"] = run(exe,tmp,symbols[:j],x[:j],q+2,None,log)
                        f["so3"] = run(exe,tmp,symbols[j:],x[j:],-2,None,log)
                    record["frames"].append(f)
            except (ValueError,subprocess.TimeoutExpired,FileNotFoundError) as err:
                record["status"] = str(err)
        (tmp/"run.log.gz").replace(cache/(key+".log.gz"))
        (tmp/"record.json").write_text(json.dumps(record,allow_nan=False),encoding="ascii")
        (tmp/"record.json").replace(dest)
    return record["status"]


def build(source,graphs,spatial,exe_id):
    table = pd.read_csv(source,usecols=lambda c:c in [SMI,"graph_id"],dtype={"graph_id":str})
    if "graph_id" not in table:
        if source.resolve()!=SOURCE.resolve():
            raise ValueError("New inputs must specify graph_id")
        table["graph_id"] = np.arange(1,len(table)+1).astype(str)
    if table.graph_id.duplicated().any() or table.graph_id.isna().any():
        raise ValueError("Duplicate or missing identifiers")
    ids = pd.read_csv(spatial/"sites.csv",dtype={"graph_id":str}).set_index("graph_id",verify_integrity=True)
    tasks,manifest = {},[]
    for gid,smi in zip(table.graph_id,table[SMI]):
        mol,xyz = geometry(smi,graphs,gid)
        row = ids.loc[gid]
        if (coordinate_digest(mol,xyz)!=row.geometry_sha256 or
            Chem.MolToSmiles(Chem.RemoveHs(mol))!=row.canonical):
            raise ValueError(f"Stale site data for {gid}")
        log = (spatial/"xtb"/(row.digest+".log")).read_text(encoding="utf8")
        f = parse_fukui(log,[a.GetSymbol() for a in mol.GetAtoms()],Chem.GetFormalCharge(mol))[:,0]
        atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()==6
                 and a.GetHybridization()==Chem.HybridizationType.SP2]
        min_f = np.sort(f[atoms])[-min(3,len(atoms))]
        keep = [i for i in atoms if f[i]>0 and f[i]>=min_f]
        for i in keep:
            key,task = path_input(mol,xyz,i,exe_id)
            tasks[key] = task
            manifest.append(dict(graph_id=gid,canonical=row.canonical,geometry_sha256=row.geometry_sha256,
                                 atom_1based=i+1,fplus=f[i],weight=f[i]**2/sum(f[b]**2 for b in keep),key=key))
    return tasks,pd.DataFrame(manifest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=9)
    p.add_argument("--xtb",default="xtb")
    p.add_argument("--input",type=Path,default=SOURCE)
    p.add_argument("--graphs",type=Path,default=GRAPHS)
    p.add_argument("--sites-dir",type=Path,default=SPATIAL)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    exe = shutil.which(a.xtb)
    if not exe:
        raise FileNotFoundError("xTB required")
    cache = a.out/"paths"
    cache.mkdir(parents=True,exist_ok=True)
    exe_id = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
    tasks,manifest = build(a.input,a.graphs,a.sites_dir,exe_id)
    manifest["binary_sha256"] = exe_id
    manifest.to_csv(a.out/"manifest.csv",index=False)
    jobs = list(tasks.items())[:a.limit]
    print("Sites",len(manifest),"unique paths",len(tasks),"submitted",len(jobs),flush=True)
    start = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        pending = {pool.submit(calculate,exe,cache,k,t):k for k,t in jobs}
        failed = 0
        for n,future in enumerate(as_completed(pending),1):
            status = future.result()
            if status!="ok":
                failed += 1
                print("Check",pending[future][:9],status[:85],flush=True)
            if n%25==0 or n==len(jobs) or n==1:
                print(n,"finished",failed,"flagged",round(time.time()-start,1),"s",flush=True)


if __name__=="__main__":
    main()
