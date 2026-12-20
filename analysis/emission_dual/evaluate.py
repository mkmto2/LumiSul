"""Compare single/dual branches and the matched 64-feature kernel baseline on identical folds."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, log_loss, precision_recall_fscore_support, roc_auc_score,
)

from lumisul_training.models.response_fusion import kernel
from .data import HERE, PRE, POST, LABELS, columns, targets, load_frame, plans


def embedding(K, x, tr, te):
    """Fit training-only standardization & Cholesky kernel coordinates."""
    mean, sd = x[tr].mean(0), x[tr].std(0)
    sd[sd < 1e-10] = 1.0
    def features(rows):
        return ((x[rows] - mean) / sd).clip(-4.0, 4.0)
    train = features(tr)
    def mixed(rows):
        d2 = cdist(features(rows), train, "sqeuclidean")
        return 0.5 * K[np.ix_(rows, tr)] + 0.5 * np.exp(-0.5 * d2 / x.shape[1])
    basis = np.linalg.cholesky(mixed(tr) + 1e-8 * np.eye(len(tr)))
    return basis, solve_triangular(basis, mixed(te).T, lower=True).T


def classify(x, y, test):
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=500).fit(x, y).predict_proba(test)


def metrics(y, p, pred):
    p = p / p.sum(1, keepdims=True)
    return dict(acc=accuracy_score(y, pred), macro=f1_score(y, pred, average="macro"),
                balanced=balanced_accuracy_score(y, pred),
                auc=roc_auc_score(y, p if p.shape[1] == 3 else p[:, 1], multi_class="ovr"),
                logloss=log_loss(y, p), correct=int((y == pred).sum()),
                **{f"hit{i}": int(((y == i) & (pred == i)).sum()) for i in range(p.shape[1])})


def macro_by_group(y, pred, inv, weights, k):
    """Vectorized group-weighted macro-F1 across bootstrap draws."""
    n_g = weights.shape[1]
    out = np.zeros(weights.shape[0], float)
    for c in range(k):
        tp = np.bincount(inv, weights=((y == c) & (pred == c)).astype(float), minlength=n_g)
        fp = np.bincount(inv, weights=((y != c) & (pred == c)).astype(float), minlength=n_g)
        fn = np.bincount(inv, weights=((y == c) & (pred != c)).astype(float), minlength=n_g)
        num = 2.0 * (weights @ tp)
        den = num + (weights @ fp) + (weights @ fn)
        out += np.where(den > 0, num / den, 0.0)
    return out / k


def auc_by_group(y, p, inv, weights, n_cls):
    out = np.empty(len(weights), float)
    for i, wg in enumerate(weights):
        sw = wg[inv]
        if n_cls == 2:
            out[i] = roc_auc_score(y, p[:, 1], sample_weight=sw)
        else:
            out[i] = float(np.mean([roc_auc_score((y == c).astype(int), p[:, c], sample_weight=sw)
                                    for c in range(n_cls)]))
    return out


def evaluate():
    df = load_frame()
    table = pd.read_csv(HERE/"graph_oof.csv")
    if table.duplicated(["task","protocol","seed","model","graph_id"]).any():
        raise ValueError("Duplicate OOF row")
    K = (kernel(df[PRE].tolist())+kernel(df[POST].tolist()))/2
    # Exact 64-feature parity with the GNN global encoder (avoids diluting RBF with redundant 2D topology).
    x = df[columns()].to_numpy(float)
    scores,rows,classes,audit,auc_rows = [],[],[],[],[]
    for task,protocol,seed,assignment in plans(df):
        y = targets(df,task)
        n = len(LABELS[task])
        section = table[(table.task==task)&(table.protocol==protocol)&(table.seed==seed)]
        key = dict(task=task,protocol=protocol,seed=seed)
        predictions = {}
        for model in ("single","dual"):
            part = section[section.model==model].set_index("graph_id").loc[df.graph_id]
            if not np.array_equal(part.fold,assignment):
                raise ValueError("Fold mismatch")
            predictions[model] = part[[f"p{i}" for i in range(n)]].to_numpy()
        predictions["kernel"] = np.full((len(y),n),np.nan)
        for k in np.unique(assignment):
            tr,te = np.where(assignment!=k)[0],np.where(assignment==k)[0]
            group = "scaffold_group" if protocol=="scaffold5" else "joint_mol_group"
            overlap = set(df[group].iloc[tr]) & set(df[group].iloc[te])
            if overlap or set(df.joint_mol_group.iloc[tr]) & set(df.joint_mol_group.iloc[te]):
                raise ValueError("Group leakage")
            train,test = embedding(K,x,tr,te)
            predictions["kernel"][te] = classify(train,y[tr],test)
            audit.append(dict(**key,fold=k,n_train=len(tr),n_test=len(te),overlap=len(overlap),
                              counts=json.dumps(np.bincount(y[te],minlength=n).tolist())))
        for branch in ("single","dual"):
            predictions[branch+"_mix"] = .5*(predictions[branch]+predictions["kernel"])
        for model,p in predictions.items():
            if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-6):
                raise ValueError("Invalid probabilities")
            pred = p.argmax(1)
            info = dict(**key,model=model)
            rows.append(pd.DataFrame(dict(**info,graph_id=df.graph_id,group=df.joint_mol_group,
                        scaffold_group=df.scaffold_group,fold=assignment,observed=y,predicted=pred,
                        actual_label=np.array(LABELS[task])[y],prediction=np.array(LABELS[task])[pred],
                        **{f"p{i}":p[:,i] for i in range(n)})))
            m_dict = metrics(y,p,pred)
            scores.append(dict(**info,**m_dict,
                               confusion=json.dumps(confusion_matrix(y,pred).tolist())))
            auc_rec = dict(**info,auc=m_dict["auc"],Ratiometric=np.nan,
                           **{"Turn-Off":np.nan,"Turn-On":np.nan,"Single-Channel":np.nan})
            if n == 3:
                for i,name in enumerate(LABELS[task]):
                    auc_rec[name] = roc_auc_score((y==i).astype(int),p[:,i])
            else:
                auc_rec["Single-Channel"] = roc_auc_score(y,p[:,1])
            auc_rows.append(auc_rec)
            pr,rc,f,support = precision_recall_fscore_support(y,pred,zero_division=0)
            for i,name in enumerate(LABELS[task]):
                classes.append(dict(**info,label=name,precision=pr[i],recall=rc[i],f1=f[i],support=support[i]))
    out = pd.DataFrame(scores)
    out.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(classes).to_csv(HERE/"per_class.csv",index=False)
    pd.DataFrame(audit).to_csv(HERE/"fold_audit.csv",index=False)
    oof = pd.concat(rows,ignore_index=True)
    oof.to_csv(HERE/"oof.csv",index=False)
    auc_by_cls = pd.DataFrame(auc_rows).groupby(["task","protocol","model"],sort=False)[
        ["auc","Ratiometric","Turn-Off","Turn-On","Single-Channel"]].mean().reset_index()
    auc_by_cls.to_csv(HERE/"roc_auc_by_class.csv",index=False)
    compare(df,oof)
    summary = out.groupby(["task","protocol","model"],sort=False)[
        ["acc","macro","balanced","auc","logloss","correct","hit0","hit1","hit2"]].mean()
    summary.to_csv(HERE/"summary.csv")
    print(summary.round(4).to_string())


def compare(df,oof):
    comparisons = []
    auc_comparisons = []
    changes = []
    for (task,protocol),block in oof.groupby(["task","protocol"]):
        col = "scaffold_group" if protocol=="scaffold5" else "joint_mol_group"
        g,inv = np.unique(df[col],return_inverse=True)
        rng = np.random.default_rng(513)
        weights = np.vstack([np.ones(len(g),int),rng.multinomial(len(g),np.ones(len(g))/len(g),5000)])
        y = targets(df,task)
        n_cls = len(LABELS[task])
        draws = {}
        auc_draws = {}
        pcols = [f"p{i}" for i in range(n_cls)]
        for model,part in block.groupby("model"):
            values = []
            avalues = []
            for _,run in part.groupby("seed"):
                run = run.set_index("graph_id").loc[df.graph_id]
                values.append(macro_by_group(y,run.predicted.to_numpy(),inv,weights,n_cls))
                avalues.append(auc_by_group(y,run[pcols].to_numpy(),inv,weights[:1001],n_cls))
            draws[model] = np.array(values)
            auc_draws[model] = np.array(avalues)
        for a,b in (("single","dual"),("single_mix","dual_mix"),("dual","dual_mix"),
                    ("single","dual_mix"),("kernel","single_mix"),("kernel","dual_mix")):
            delta = draws[b] - draws[a]
            lo,hi = np.quantile(delta.mean(0)[1:],[.025,.975])
            comparisons.append(dict(task=task,protocol=protocol,base=a,model=b,
                macro_delta=delta.mean(0)[0],lo=lo,hi=hi,wins=int((delta[:,0]>0).sum()),
                repeats=len(delta)))
        for a,b in (("single","dual"),("dual","dual_mix"),("single","single_mix"),
                    ("kernel","single_mix"),("kernel","dual_mix")):
            ad = auc_draws[b] - auc_draws[a]
            lo,hi = np.quantile(ad.mean(0)[1:],[.025,.975])
            auc_comparisons.append(dict(task=task,protocol=protocol,base=a,model=b,
                auc_base=auc_draws[a].mean(0)[0],auc_model=auc_draws[b].mean(0)[0],
                delta=ad.mean(0)[0],low=lo,high=hi))
        if protocol=="joint10":
            view = block.pivot(index="graph_id",columns="model",values="prediction").loc[df.graph_id]
            view["actual"] = np.array(LABELS[task])[y]
            view["task"] = task
            view["change"] = np.select([(view.single!=view.actual)&(view.dual==view.actual),
                                        (view.single==view.actual)&(view.dual!=view.actual)],
                                       ["gained","lost"],default="same_correctness")
            changes.append(view.reset_index())
    pd.concat(changes,ignore_index=True).to_csv(HERE/"sample_comparison.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(comparisons).to_csv(HERE/"paired.csv",index=False)
    pd.DataFrame(auc_comparisons).to_csv(HERE/"roc_auc_paired.csv",index=False)


if __name__=="__main__":
    evaluate()
