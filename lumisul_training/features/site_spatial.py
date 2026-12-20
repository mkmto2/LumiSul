"""Reactant-only Fukui site selection and steric accessibility from explicit-H coordinates."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem

from lumisul_training.features.dmpnn import _align


def geometry(smiles, folder, graph_id):
    """Return the explicit-H molecule and coordinates in verified graph order."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not str(graph_id).strip() or any(x in str(graph_id) for x in ("/","\\",":")):
        raise ValueError("Invalid reactant or graph identifier")
    nodes = pd.read_csv(Path(folder)/f"{graph_id}_nodes.csv")
    edges = pd.read_csv(Path(folder)/f"{graph_id}_edges.csv")
    ref = Chem.AddHs(mol)
    if len(nodes) != ref.GetNumAtoms() or _align(mol,nodes,edges) is None:
        raise ValueError(f"Expected an aligned all-atom graph for {graph_id}")
    xyz = nodes[["x","y","z"]].to_numpy(float)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Invalid coordinates for {graph_id}")
    for bond in ref.GetBonds():
        dist = np.linalg.norm(xyz[bond.GetBeginAtomIdx()]-xyz[bond.GetEndAtomIdx()])
        if not 0.7 < dist < 2.4:
            raise ValueError(f"Check atom order and units for {graph_id} (bond length {dist:.3f} A)")
    return ref,xyz


def coordinate_digest(mol,xyz):
    """Bind stored spatial columns to the atom sequence, charge and actual geometry."""
    payload = str(Chem.GetFormalCharge(mol))+"\n"+"\n".join(
        f"{a.GetSymbol()} {x:.10f} {y:.10f} {z:.10f}"
        for a,(x,y,z) in zip(mol.GetAtoms(),xyz))
    return hashlib.sha256(payload.encode()).hexdigest()


def parse_fukui(text, symbols, charge):
    if ("normal termination of xtb" not in text or "convergence criteria satisfied" not in text
            or "failed to converge" in text.lower() or "abnormal termination" in text.lower()):
        raise ValueError("Unsuccessful xTB computation")
    q = re.search(r"net charge\s+([-+]?\d+)",text)
    if not q or int(q[1]) != charge:
        raise ValueError("Wrong xTB charge")
    header = re.search(r"Fukui functions:\s*#\s+f\(\+\)\s+f\(-\)\s+f\(0\)",text)
    if not header:
        raise ValueError("Missing xTB Fukui table")
    lines = text[header.end():].strip().split("\n\n",1)[0].splitlines()
    if len(lines)!=len(symbols):
        raise ValueError("Incomplete Fukui table")
    values = []
    for i,(sym,line) in enumerate(zip(symbols,lines),1):
        fields = line.split()
        if len(fields)!=4 or fields[0].lower()!=f"{i}{sym}".lower():
            raise ValueError(f"xTB atom mismatch at {i}")
        values.append(list(map(float,fields[1:])))
    values = np.asarray(values)
    if not np.isfinite(values).all() or np.max(np.abs(values.sum(0)-1)) > .00051*len(values):
        raise ValueError("Invalid Fukui values or normalization")
    if np.max(np.abs(values[:,2]-.5*(values[:,0]+values[:,1])))>.0011:
        raise ValueError("Invalid f(0) values")
    return values


def xtb_fukui(mol, xyz, cache, binary="xtb"):
    """Content-addressed, validated single-point calculations. No geometry optimization."""
    exe = shutil.which(str(binary))
    if not exe:
        raise FileNotFoundError(f"Missing xTB binary: {binary}")
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    q = Chem.GetFormalCharge(mol)
    args = ["reactant.xyz","--gfn","2","--vfukui","--chrg",str(q),"--alpb","water"]
    lines = [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s,(x,y,z) in zip(symbols,xyz)]
    geom = str(len(symbols))+"\nreactant\n"+"\n".join(lines)+"\n"
    stamp = Path(exe).stat()
    key = f"{exe}:{stamp.st_size}:{stamp.st_mtime_ns} "+" ".join(args)+"\n"+geom
    digest = hashlib.sha256(key.encode()).hexdigest()
    cache = Path(cache).resolve()
    cache.mkdir(exist_ok=True,parents=True)
    log = cache/(digest+".log")
    if log.is_file():
        return parse_fukui(log.read_text(encoding="utf-8"),symbols,q),digest
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        (Path(tmp)/args[0]).write_text(geom,encoding="ascii")
        cp = subprocess.run([exe,*args],cwd=tmp,capture_output=True,text=True,
                            errors="replace",env=env,timeout=180,check=True)
        text = cp.stdout+"\n"+cp.stderr
        data = parse_fukui(text,symbols,q)
        part = Path(tmp)/"validated.log"
        part.write_text(text,encoding="utf-8")
        os.replace(part,log)
    return data,digest


# Dimensionless fractions except clearance in angstroms. All values are unchanged
# by rigid motions, reflection, or switching the two faces of the local plane.
FEATURES = ["site_open_best", "site_open_other", "site_axial_clearance_A",
            "site_nonbonded_crowding", "site_open_spread", "site_top_open"]


def face_geometry(xyz, radii, center, neighbors, probe=1.4):
    """Probe-center access at vdW contact in two 60-degree cones about an sp2 carbon.

    The normal comes from the least-squares plane of the three bond directions.
    A local bond anchors azimuth. Averaging the three anchors avoids ordering bias.
    These are static geometric descriptors, not energies or reaction probabilities.
    """
    xyz = np.asarray(xyz,dtype=float)
    rel = xyz-xyz[center]
    length = np.linalg.norm(rel,axis=1)
    bonds = rel[neighbors]
    if len(bonds)!=3 or np.min(length[neighbors])<1e-6:
        raise ValueError("Expected three nonzero bonds to the candidate carbon")
    unit = bonds/length[neighbors,None]
    _,sv,V = np.linalg.svd(unit,full_matrices=False)
    if sv[1]-sv[2] < 1e-6:
        raise ValueError("Undefined local plane")
    normal = V[-1]
    u = unit-np.outer(unit@normal,normal)
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    v = np.cross(normal,u)
    phi = np.arange(24)*(2*np.pi/24)
    ring = (np.cos(phi)[:,None]*u[:,None,:]+np.sin(phi)[:,None]*v[:,None,:]).reshape(-1,3)
    cos = .5+(np.arange(10)+.5)/20
    lateral = np.sqrt(1-cos**2)[:,None,None]*ring[None,:,:]
    reach = radii[center]+probe
    mask = (length>0)&(length<=reach+np.max(radii)+probe+2.)
    other = rel[mask]
    blocked = radii[mask]+probe
    base = reach**2+length[mask]**2
    exposure,axial = [],[]
    for side in (-1,1):
        directions = (lateral+side*cos[:,None,None]*normal).reshape(-1,3)
        dsq = base[None,:]-2*reach*(directions@other.T)
        exposure.append(np.mean(np.all(dsq >= blocked[None,:]**2,axis=1)))
        axial.append(np.min(np.linalg.norm(other-side*reach*normal,axis=1)-blocked))
    # Smooth contact count outside the first coordination shell. Include H.
    remote = np.ones(len(rel),dtype=bool)
    remote[[center,*neighbors]] = False
    crowd = np.exp(-np.square(length[remote]/4.)).sum()
    return max(exposure),min(exposure),max(axial),float(crowd)


def describe(mol,xyz,fplus):
    """Select the top three sp2 carbons without labels or product structures."""
    xyz,fplus = np.asarray(xyz,float),np.asarray(fplus,float)
    n = mol.GetNumAtoms()
    if (xyz.shape!=(n,3) or fplus.shape!=(n,) or not np.isfinite(xyz).all()
            or not np.isfinite(fplus).all()):
        raise ValueError("Coordinate/Fukui length or value mismatch")
    atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum()==6 and
             a.GetHybridization()==Chem.HybridizationType.SP2]
    if not atoms:
        raise ValueError("No eligible sp2 carbon")
    scores = np.array([fplus[a.GetIdx()] for a in atoms])
    # Keep all boundary ties (xTB prints three decimals). Clip negative weights.
    keep = scores >= np.sort(scores)[-min(3,len(scores))]
    weights = keep*np.maximum(scores,0.)**2
    if weights.sum()<=0:
        raise ValueError("No positive candidate Fukui weight")
    weights /= weights.sum()
    pt = Chem.GetPeriodicTable()
    radii = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    values = []
    for a in atoms:
        neighbors = [x.GetIdx() for x in a.GetNeighbors()]
        values.append(face_geometry(xyz,radii,a.GetIdx(),neighbors))
    vals = np.asarray(values)
    best = vals[:,0]
    spread = np.sqrt(weights @ (best-weights@best)**2)
    top = scores==scores.max()
    features = dict(zip(FEATURES,[*(weights@vals),spread,best[top].mean()]))
    detail = pd.DataFrame(vals,columns=FEATURES[:4])
    detail["atom_1based"] = [a.GetIdx()+1 for a in atoms]
    detail["fplus"] = scores
    detail["top"] = top
    detail["weight"] = weights
    return features,detail
