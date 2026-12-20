"""Identify sulfite-addition sites, align Multiwfn data, and assess association with response time."""
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'molecular_data'
GRAPHS = DATA / 'new_multiwfn_E_curated'
PRE, POST = "Pre-binding SMILES", "Post-binding SMILES"
PT = Chem.GetPeriodicTable()


def skeleton(mol, skip):
    """Retain all element labels and heavy-atom edges. Ignore bond order and protonation."""
    new = Chem.RWMol()
    ix = {}
    for a in mol.GetAtoms():
        i = a.GetIdx()
        if i not in skip:
            ix[i] = new.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in ix and j in ix:
            new.AddBond(ix[i], ix[j], Chem.BondType.SINGLE)
    return new.GetMol(), list(ix)


def candidates(pre, post):
    """Return tuples of sites in the pre-reaction molecule. Never use response or orbital data."""
    if post is None:
        return [], 'invalid_or_missing_product'
    extra = post.GetNumAtoms() - pre.GetNumAtoms()
    if extra <= 0 or extra % 4:
        return [], 'not_only_SO3_added'
    motifs = []
    for s in post.GetAtoms():
        if s.GetAtomicNum() != 16 or s.GetDegree() != 4:
            continue
        oxy = [o.GetIdx() for o in s.GetNeighbors() if o.GetAtomicNum() == 8 and o.GetDegree() == 1]
        carbon = [c.GetIdx() for c in s.GetNeighbors() if c.GetAtomicNum() == 6]
        if len(oxy) == 3 and len(carbon) == 1:
            motifs.append((carbon[0], [s.GetIdx(), *oxy]))
    target, _ = skeleton(pre, set())
    hits = set()
    unsaturated = set()
    for added in itertools.combinations(motifs, extra // 4):
        saturated = all(post.GetAtomWithIdx(c).GetHybridization() == Chem.HybridizationType.SP3
                        for c, _ in added)
        omit = {i for _, fragment in added for i in fragment}
        query, ids = skeleton(post, omit)
        if query.GetNumBonds() != target.GetNumBonds() or query.GetNumAtoms() != target.GetNumAtoms():
            continue
        matches = target.GetSubstructMatches(query, uniquify=False, maxMatches=20000)
        if len(matches) == 20000:
            return [], 'mapping_limit'
        for match in matches:
            site_ids = tuple(sorted(match[ids.index(c)] for c, _ in added))
            (hits if saturated else unsaturated).add(site_ids)
    if not hits:
        if unsaturated:
            return sorted(unsaturated), 'unsaturated_product_site'
        return [], 'skeleton_or_motif_mismatch'
    # Restrict to an unsaturated C in the reactant becoming saturated after C-S addition.
    good = [h for h in hits if all(pre.GetAtomWithIdx(i).GetHybridization()
                                    == Chem.HybridizationType.SP2 for i in h)]
    if not good:
        return sorted(hits), 'non_sp2_reactant'
    if len(good) > 1:
        # Equivalent sites may be exchanged by a symmetry of the original molecule.
        ranks = Chem.CanonicalRankAtoms(pre, breakTies=False)
        if len({tuple(sorted(ranks[i] for i in h)) for h in good}) > 1:
            return sorted(good), 'inequivalent_mappings'
    return sorted(good), 'multiple_added_groups' if extra > 4 else 'ok'


def partner(mol, i):
    atom = mol.GetAtomWithIdx(i)
    bonds = [b for b in atom.GetBonds() if b.GetBondTypeAsDouble() == 2]
    if len(bonds) == 1:
        j = bonds[0].GetOtherAtomIdx(i)
        return j, 'C=' + mol.GetAtomWithIdx(j).GetSymbol()
    return None, 'aromatic' if atom.GetIsAromatic() else 'other'


def read_inputs():
    data = pd.read_csv(DATA / 'dataset_multiwfn_E_curated.csv')
    audit = pd.read_csv(DATA / 'dataset_multiwfn_E_curated.alignment_audit.csv')
    assert len(data) == len(audit) and (data[PRE] == audit.dataset_smiles).all()
    result = []
    for k, row in data.iterrows():
        mol = Chem.MolFromSmiles(row[PRE])
        with rdBase.BlockLogs():
            post = Chem.MolFromSmiles(str(row[POST]))
        hits, status = candidates(mol, post)
        sites = sorted({i for h in hits for i in h})
        tagged = Chem.Mol(mol)
        for i in sites:
            tagged.GetAtomWithIdx(i).SetAtomMapNum(1)
        rec = dict(data_row=k+1, response_s=row['Response Time'], canonical=Chem.MolToSmiles(mol),
                   mapped_smiles=Chem.MolToSmiles(tagged) if sites else '',
                   scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol), charge=Chem.GetFormalCharge(mol),
                   n_heavy=mol.GetNumHeavyAtoms(), site_status=status,
                   pre_sites_1based='|'.join(str(i+1) for i in sites),
                   site_bond='|'.join(sorted(set(partner(mol, i)[1] for i in sites))),
                   mapping_count=len(hits), **{PRE: row[PRE], POST: row[POST]})
        a = audit.iloc[k]
        for field in ['qc_file', 'graph_alignment', 'source_sha256', 'water_wb97xd_tzvp_sp',
                      'qc_method', 'qc_basis', 'cross_charge_geometry']:
            rec[field] = a[field]
        rec['qc_ok'] = a.graph_alignment in {'index_matched', 'coord_matched'}
        rec['standard'] = a.graph_alignment == 'coord_matched' and a.water_wb97xd_tzvp_sp == True
        result.append(rec)
    df = pd.DataFrame(result)
    print(pd.crosstab(df.site_status, df.qc_ok), '\n', df.site_bond.value_counts())
    print('duplicates', df[df.duplicated('canonical', False)][
        ['data_row','response_s','site_status','pre_sites_1based','site_bond','qc_file']].to_string(index=False))
    return data, df



FEATURES = {
    'ow_plus': 'OW f+', 'ow_minus': 'OW f−', 'ow_dual': 'OW dual descriptor',
    'local_omega_ev': 'Local electrophilicity (eV)', 'adch_e': 'ADCH charge (e)',
    'cm5_e': 'CM5 charge (e)', 'lumo': 'LUMO fraction', 'homo': 'HOMO fraction',
    'lumo_homo': 'LUMO − HOMO fraction', 'mayer_valence': 'Mayer valence',
    'esp_mean': 'Mean surface ESP (kcal/mol)', 'area': 'Surface area (Å²)',
    'cc_mayer': 'C=C Mayer bond order', 'cc_d_adch': 'C=C ΔADCH (e)',
    'cc_d_plus': 'C=C ΔOW f+', 'cc_d_lumo': 'C=C ΔLUMO',
}


def write(frame, stem):
    frame.to_csv(HERE / f'{stem}.csv', index=False, encoding='utf-8-sig', float_format='%.10g')


def load_ow(df):
    atoms = pd.read_csv(DATA / 'dataset_multiwfn_E.atoms.csv')
    all_atoms, checks = {}, []
    for row in df[df.qc_ok].drop_duplicates('qc_file').itertuples():
        file = row.qc_file
        folder = HERE / 'wfn' / Path(file).stem
        assert (folder/'sha256.txt').read_text().strip().lower() == row.source_sha256.lower()
        log = (folder/'ow.log').read_text(encoding='utf-8', errors='replace')
        assert 'Delta parameter:       0.100000' in log and '9060 per center' in log
        table = log.split('OW DD\n')[-1].split('Sum of orbital')[0]
        vals = re.findall(r'^\s*(\d+)\(([A-Za-z]+)\s*\)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$', table, re.M)
        aa = atoms[atoms.qc_file == file].sort_values('atom_1based').reset_index(drop=True)
        assert len(vals) == len(aa) > 0, (file, len(vals), len(aa))
        assert [int(x[0]) for x in vals] == aa.atom_1based.tolist()
        assert [PT.GetAtomicNumber(x[1].title()) for x in vals] == aa.atomic_num.tolist()
        nums = np.array([x[2:] for x in vals], float)
        assert np.isfinite(nums).all() and np.allclose(nums[:, 0]-nums[:, 1], nums[:, 3], atol=1.1e-5)
        sums = [float(x) for x in re.findall(r'Sum of orbital weighted f[+-]\s+(\S+)', log)]
        assert len(sums) == 2 and np.allclose(sums, 1, atol=0.002)
        assert np.allclose(nums[:, :2].sum(axis=0), sums, atol=0.001)
        aa[['ow_plus', 'ow_minus', 'ow_zero', 'ow_dual']] = nums
        all_atoms[file] = aa
        checks.append(dict(qc_file=file, sha256=row.source_sha256, atoms=len(aa),
                           sum_plus=sums[0], sum_minus=sums[1], delta_Ha=0.1))
    write(pd.DataFrame(checks), 'ow_check')
    write(pd.concat(all_atoms.values()), 'atom_features')
    return all_atoms


def align(mol, row, aa):
    gid = row.data_row
    n = pd.read_csv(GRAPHS / f'{gid}_nodes.csv')
    e = pd.read_csv(GRAPHS / f'{gid}_edges.csv')
    ref = mol if len(n) == mol.GetNumAtoms() else Chem.AddHs(mol)
    assert [a.GetAtomicNum() for a in ref.GetAtoms()] == n.atomic_num.tolist(), gid
    pairs = {tuple(sorted([x.source_atom_idx, x.target_atom_idx])): x for x in e.itertuples()}
    assert len(pairs) == len(e) == ref.GetNumBonds()
    for b in ref.GetBonds():
        key = tuple(sorted([b.GetBeginAtomIdx(), b.GetEndAtomIdx()]))
        assert pairs[key].bond_type == b.GetBondTypeAsDouble(), gid
    # Reconcile graph order with raw FCH order using one-to-one element and coordinate checks.
    coords = n[['x', 'y', 'z']].to_numpy()
    raw = aa[['x_ang', 'y_ang', 'z_ang']].to_numpy()
    distances = np.linalg.norm(coords[:, None] - raw[None, :], axis=2)
    idx = distances.argmin(axis=1)
    if row.graph_alignment == 'index_matched':
        idx = np.arange(len(n)) if len(n) == len(aa) else np.flatnonzero(aa.atomic_num > 1)
    else:
        assert distances.min(axis=1).max() < 0.02, (gid, distances.min(axis=1).max())
    assert len(set(idx)) == len(n) and np.array_equal(aa.iloc[idx].atomic_num, n.atomic_num), gid
    for col in ['mwfn_charge', 'cm5_charge', 'mwfn_lumo_contrib', 'mwfn_homo_contrib']:
        assert np.allclose(n[col], aa.iloc[idx][col], atol=1e-6), (gid, col)
    return idx, pairs


def extract(data, df):
    atoms = load_ow(df)
    bonds = pd.read_csv(DATA / 'dataset_multiwfn_E.bonds.csv')
    records, ranking, predicted = [], [], []
    for k, row in df[df.qc_ok].iterrows():
        mol = Chem.MolFromSmiles(row[PRE])
        aa = atoms[row.qc_file]
        idx, pairs = align(mol, row, aa)
        omega = data.loc[k, 'qc_cdft_omega_ev']
        h, l = data.loc[k, ['qc_homo_ev', 'qc_lumo_ev']]
        assert np.isclose(omega, ((h+l)/2)**2 / (2*(l-h))), row.data_row
        # Select candidate(s) using reactants alone before consulting the C-S bond.
        carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6
                   and a.GetHybridization() == Chem.HybridizationType.SP2]
        pool = aa.iloc[idx[carbons]]
        best = pool[pool.ow_plus == pool.ow_plus.max()]
        top = best.mean(numeric_only=True)
        predicted.append(dict(data_row=row.data_row, sp2_carbons=len(pool), top_count=len(best),
                              top_pre_1based='|'.join(str(i+1) for i in carbons if idx[i] in best.index),
                              ow_plus=top.ow_plus, ow_minus=top.ow_minus, ow_dual=top.ow_dual,
                              local_omega_ev=omega*top.ow_plus, adch_e=top.mwfn_charge, cm5_e=top.cm5_charge,
                              lumo=top.mwfn_lumo_contrib, homo=top.mwfn_homo_contrib,
                              lumo_homo=top.mwfn_lumo_contrib-top.mwfn_homo_contrib,
                              mayer_valence=top.mwfn_mayer_valency, esp_mean=top.mwfn_atom_esp_avg,
                              area=best.mwfn_atom_surf_area.fillna(0).mean()))
        if row.site_status not in ['ok', 'multiple_added_groups', 'unsaturated_product_site']:
            continue
        for site in str(row.pre_sites_1based).split('|'):
            i = int(site) - 1
            a = aa.iloc[idx[i]]
            j, kind = partner(mol, i)
            if row.site_status == 'ok':
                ranking.append(dict(data_row=row.data_row, site_bond=kind, sp2_carbons=len(pool),
                                    site_1based=i+1, ow_plus=a.ow_plus, top_score=pool.ow_plus.max(),
                                    top_pre_1based=predicted[-1]['top_pre_1based'],
                                    rank_ow=int((pool.ow_plus >= a.ow_plus).sum()),
                                    rank_lumo=int((pool.mwfn_lumo_contrib >= a.mwfn_lumo_contrib).sum())))
            rec = dict(data_row=row.data_row, qc_file=row.qc_file,
                       pre_atom_1based=i+1, fch_atom_1based=a.atom_1based, site_bond=kind,
                       ow_plus=a.ow_plus, ow_minus=a.ow_minus, ow_dual=a.ow_dual,
                       local_omega_ev=omega*a.ow_plus, adch_e=a.mwfn_charge,
                       cm5_e=a.cm5_charge, lumo=a.mwfn_lumo_contrib, homo=a.mwfn_homo_contrib,
                       lumo_homo=a.mwfn_lumo_contrib-a.mwfn_homo_contrib,
                       mayer_valence=a.mwfn_mayer_valency, esp_mean=a.mwfn_atom_esp_avg,
                       area=0 if pd.isna(a.mwfn_atom_surf_area) else a.mwfn_atom_surf_area)
            if j is not None:
                b = aa.iloc[idx[j]]
                pair = tuple(sorted([i, j]))
                p, q = sorted([a.atom_1based, b.atom_1based])
                bo = bonds[(bonds.qc_file == row.qc_file) & (bonds.i_1based == p) &
                           (bonds.j_1based == q)].mwfn_mayer_bo.item()
                assert np.isclose(bo, pairs[pair].mwfn_mayer_bo), row.data_row
                rec.update(pre_partner_1based=j+1, fch_partner_1based=b.atom_1based,
                           double_bond_mayer=bo)
                if kind == 'C=C':
                    rec.update(cc_mayer=bo, cc_d_adch=a.mwfn_charge-b.mwfn_charge,
                               cc_d_plus=a.ow_plus-b.ow_plus,
                               cc_d_lumo=a.mwfn_lumo_contrib-b.mwfn_lumo_contrib)
            records.append(rec)
    write(pd.DataFrame(predicted), 'reactant_only')
    rank = pd.DataFrame(ranking).merge(df[['data_row', 'primary', 'canonical']], on='data_row')
    write(rank, 'site_ranks')
    by_mol = rank[rank.primary].groupby('canonical')[['rank_ow', 'rank_lumo', 'sp2_carbons']].max()
    print('Whole molecule top1 and top3, median candidate count',
          (by_mol <= 1).sum().to_dict(), (by_mol <= 3).sum().to_dict(), by_mol.sp2_carbons.median())
    site = pd.DataFrame(records).merge(df[['data_row','site_status']], on='data_row')
    write(site, 'sites')
    # Multi-addition entries are reported separately without guessing which site controls the time.
    single = site[site.site_status == 'ok'].drop(columns=['qc_file', 'site_bond', 'site_status'])
    out = df.merge(single, how='left', on='data_row', validate='one_to_one')
    assert out.ow_plus.notna().equals(out.eligible)
    write(out, 'response_site_features')
    print('Eligible', out.eligible.sum(), 'primary', out.primary.sum())
    return out




def molecules(frame):
    rows = []
    for name, group in frame.groupby('canonical', sort=False):
        assert group.mapped_smiles.nunique() == 1, group.data_row.tolist()
        assert group.site_bond.nunique() == 1
        times = group.response_s.to_numpy()
        fast = times <= 60
        rec = dict(canonical=name, data_rows='|'.join(map(str, group.data_row)), n_reports=len(group),
                   reported_times_s='|'.join(map(str, times)), time_s=np.median(times),
                   fast=int(fast[0]) if fast.all() or not fast.any() else np.nan,
                   has_60=bool((times == 60).any()), **group.iloc[0][
                       ['mapped_smiles', 'site_bond', 'scaffold', 'charge', 'n_heavy']].to_dict())
        rec.update(group[list(FEATURES)].mean().to_dict())
        rows.append(rec)
    return pd.DataFrame(rows)


def rankscale(arr):
    v = stats.rankdata(arr, axis=-1)
    v -= v.mean(axis=-1, keepdims=True)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def partial_rank(data, x, y):
    # Sensitivity only. Residualize ranks on categorical net charge/site type and heavy-atom rank.
    controls = pd.get_dummies(data[['charge','site_bond']].astype(str), drop_first=True, dtype=float)
    z = np.column_stack([np.ones(len(data)), controls, stats.rankdata(data.n_heavy)])
    v = np.column_stack([stats.rankdata(x), stats.rankdata(y)])
    residuals = v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
    return np.corrcoef(residuals.T)[0, 1]


def compare(table, label, detailed=False):
    rng = np.random.default_rng(20261215)
    rows = []
    for name in FEATURES:
        d = table.dropna(subset=[name])
        x, y = d[name].to_numpy(), d.time_s.to_numpy()
        a, b = rankscale(x), rankscale(y)
        rho = a @ b
        fast, slow = x[d.fast == 1], x[d.fast == 0]
        mw = stats.mannwhitneyu(fast, slow, alternative='two-sided', method='asymptotic')
        rec = dict(cohort=label, feature=name, n=len(d), rho=rho,
                   adjusted_rho=partial_rank(d, x, y),
                   fast_n=len(fast), slow_n=len(slow),
                   fast_median=np.median(fast), slow_median=np.median(slow),
                   cliffs_delta=2*mw.statistic/(len(fast)*len(slow))-1,
                   p_fast_mw=mw.pvalue)
        if detailed:
            boot = rng.integers(len(x), size=(5000, len(x)))
            samples = (rankscale(x[boot]) * rankscale(y[boot])).sum(axis=1)
            rec['ci_low'], rec['ci_high'] = np.quantile(samples, [.025, .975])
            count = 0
            for _ in range(50):
                null = rng.permuted(np.broadcast_to(b, (1000, len(x))), axis=1) @ a
                count += (np.abs(null) >= abs(rho) - 1e-12).sum()
            rec['p_time_perm'] = (1 + count) / 50001
        rows.append(rec)
    result = pd.DataFrame(rows)
    if detailed:
        pv = result[['p_time_perm', 'p_fast_mw']].values
        result[['q_time', 'q_fast']] = stats.false_discovery_control(pv.ravel(), method='bh').reshape(pv.shape)
    return result


def assess(out):
    primary = molecules(out[out.primary])
    write(primary, 'molecules')
    print('N, class counts, sites', len(primary), primary.fast.value_counts(dropna=False).to_dict(),
          primary.site_bond.value_counts().to_dict())
    main = compare(primary, 'primary', True)
    write(main, 'associations')
    print(main[['feature','n','rho','ci_low','ci_high','adjusted_rho','p_time_perm','q_time',
                'cliffs_delta','p_fast_mw','q_fast']].round(4).to_string(index=False))
    extra = [compare(molecules(out[out.eligible]), 'all_matched'),
             compare(primary[primary.site_bond == 'C=C'], 'CC_only'),
             compare(primary[~primary.has_60], 'no_60_reports'),
             compare(primary[primary.n_reports == 1], 'single_report')]
    write(pd.concat(extra, ignore_index=True), 'sensitivity')
    return primary, main




def screening_check(df):
    """Secondary internal benchmark. Use no information from the product, even for inclusion."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.linalg import solve
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, f1_score
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    preds = pd.read_csv(HERE / 'reactant_only.csv')
    pre = df[df.standard][['data_row','canonical','response_s']].merge(preds, on='data_row', validate='1:1')
    assert len(pre) == df.standard.sum()
    cols = [c for c in FEATURES if not c.startswith('cc_')]
    groups = pre.groupby('canonical', sort=False)
    x = groups[cols].mean()
    times = groups.response_s.agg(['min','max'])
    keep = ((times['min'] > 60) | (times['max'] <= 60))
    x = x.loc[keep]
    y = (times.loc[keep, 'max'] <= 60).to_numpy(int)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in x.index]
    tan = np.array([DataStructs.BulkTanimotoSimilarity(f, fp) for f in fp])
    x = x.to_numpy()
    reports = []
    for seed in range(42, 62):
        scores = np.full((3, len(y)), np.nan)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            a = SimpleImputer(strategy='median').fit(x[tr]).transform(x)
            z = StandardScaler().fit(a[tr]).transform(a)
            local = rbf_kernel(z, gamma=0.5/z.shape[1])
            for j, kernel in enumerate([tan, local, 0.5*(tan+local)]):
                mu = y[tr].mean()
                w = solve(kernel[np.ix_(tr, tr)] + np.eye(len(tr)), y[tr]-mu, assume_a='pos')
                scores[j, te] = mu + kernel[np.ix_(te, tr)] @ w
        for method, score in zip(['ECFP4', 'OW_top_site', 'ECFP4_and_OW_top_site'], scores):
            reports.append(dict(seed=seed, method=method, n=len(y), fast_n=y.sum(),
                                auc=roc_auc_score(y, score), macro_f1=f1_score(y, score >= 0.5, average='macro')))
    metrics = pd.DataFrame(reports)
    write(metrics, 'screening_cv')
    print('Screening results', len(y), y.sum(), metrics.groupby('method')[['auc','macro_f1']].mean())



if __name__ == '__main__':
    data, df = read_inputs()
    df['eligible'] = (df.site_status == 'ok') & df.qc_ok & (df.mapping_count == 1)
    df['primary'] = df.eligible & df.standard
    df.to_csv(HERE / 'mapping.csv', index=False, encoding='utf-8-sig')
    out = extract(data, df)
    primary, main = assess(out)
    screening_check(df)
