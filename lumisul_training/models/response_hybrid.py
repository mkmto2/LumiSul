"""Ranking with a fingerprint + QC10 kernel and a separately gated graph residual."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold

from .response_rank import relevance,top_count,PRIOR_MULTIPLIER

# (QC kernel, QC weight, regularization). All choices are fixed before outer evaluation.
FP = ("linear",0.,1.)
FIXED = ("linear",.25,1.)
GRID = tuple((kind,a,lam) for kind in ("linear","rbf")
             for a in (0.,.10,.25,.50) if a or kind=="linear"
             for lam in (.10,.30,1.,3.))
SEEDS = (117,231)
WEIGHTS = (0.,.25,.5,.75,1.)
CAP = .5
PENALTY = 2.


def intercept_ridge(k,y,lam):
    """Solve [K+lam*I,1; 1',0] [alpha,b]'=[y,0]' with an unpenalized intercept."""
    k=np.array(k,dtype=float,copy=True)
    y=np.asarray(y,float)
    if k.shape!=(len(y),len(y)) or y.ndim!=1 or not np.isfinite(lam) or lam<=0:
        raise ValueError("Invalid kernel ridge problem")
    k.flat[::len(y)+1]+=lam
    v,u=cho_solve(cho_factor(k),np.column_stack((y,np.ones_like(y)))).T
    b=v.sum()/u.sum()
    coef=v-b*u
    if not np.isfinite(b) or abs(coef.sum())>1e-8:
        raise ValueError("Invalid intercept fit")
    return coef,float(b)


def scale(x):
    mean=x.mean(0)
    std=x.std(0)
    return mean,np.where(std>1e-8,std,1.)


def standardize(x,mean,std):
    return np.clip((x-mean)/std,-4.,4.)


def qc_kernel(a,b,kind):
    if kind=="linear":
        return (a@b.T)/a.shape[1]
    if kind=="rbf":
        return np.exp(-cdist(a,b,metric="sqeuclidean")/(2*a.shape[1]))
    raise ValueError("Unknown QC kernel")


def fit_kernel(fp,x,y,params):
    kind,a,lam=params
    mean,std=scale(x)
    z=standardize(x,mean,std)
    gram=(1-a)*fp+a*qc_kernel(z,z,kind)
    alpha,b=intercept_ridge(gram,y,lam)
    return dict(params=params,alpha=alpha,intercept=b,mean=mean,std=std,reference=z)


def predict_kernel(fit,fp,x):
    kind,a,_=fit["params"]
    z=standardize(x,fit["mean"],fit["std"])
    mixed=(1-a)*fp+a*qc_kernel(z,fit["reference"],kind)
    # The constant is retained; score differences are on the previous 8x scale.
    return PRIOR_MULTIPLIER*(fit["intercept"]+mixed@fit["alpha"])


def objective(scores,credit,gain):
    """Per-column mean of precision and graded NDCG at the first 24%, including ties."""
    scores=np.asarray(scores,float).reshape(len(gain),-1)
    k=top_count(len(gain))
    order=np.argsort(-scores,axis=0,kind="stable")
    d=1./np.log2(np.arange(2,k+2))
    ideal=d@np.sort(gain)[::-1][:k]
    p=credit[order[:k]].mean(axis=0)
    ndcg=d@gain[order[:k]]/ideal
    ties=(np.diff(np.take_along_axis(scores,order,axis=0),axis=0)==0).any(0)
    for i in np.flatnonzero(ties):
        _,idx,count=np.unique(scores[:,i],return_inverse=True,return_counts=True)
        picked=idx[order[:k,i]]
        p[i]=(np.bincount(idx,weights=credit)/count)[picked].mean()
        ndcg[i]=d@(np.bincount(idx,weights=gain)/count)[picked]/ideal
    return .5*(p+ndcg)


@dataclass
class Sample:
    K: np.ndarray
    x: np.ndarray
    times: np.ndarray
    credit: np.ndarray
    group: np.ndarray

    def take(self,i):
        return Sample(self.K[np.ix_(i,i)],self.x[i],self.times[i],self.credit[i],self.group[i])

    def train_predict(self,tr,va):
        part=self.take(tr)
        fit,_=tune(part)
        return predict_kernel(fit,self.K[np.ix_(va,tr)],self.x[va])


def molecules(K,x,canonical,groups,seconds):
    """Aggregate repeated reports within the training block before splitting."""
    canonical,groups,seconds=map(np.asarray,(canonical,groups,seconds))
    n=len(seconds)
    if (x.shape!=(n,10) or K.shape!=(n,n) or not np.isfinite(x).all()
            or not np.isfinite(K).all() or canonical.shape!=(n,) or groups.shape!=(n,)):
        raise ValueError("Expected aligned fingerprint kernel, QC10 and molecule IDs")
    relevance(seconds)
    _,first,idx,count=np.unique(canonical,return_index=True,return_inverse=True,return_counts=True)
    if not np.array_equal(groups[first[idx]],groups):
        raise ValueError("A molecule cannot cross groups")
    pool=(np.arange(len(first))[:,None]==idx[None,:])/count[:,None]
    t=np.array([np.median(seconds[idx==i]) for i in range(len(first))])
    data=Sample(K[np.ix_(first,first)],pool@x,t,pool@(seconds<=60),groups[first])
    return data,first,pool


def grouped(data,seed):
    if len(np.unique(data.group))<4:
        raise ValueError("At least four independent groups required")
    for tr,va in GroupKFold(4,shuffle=True,random_state=seed).split(data.x,groups=data.group):
        if not set(data.group[tr]).isdisjoint(data.group[va]):
            raise ValueError("Overlapping validation groups")
        yield tr,va


def tune(data):
    """2 x 4 group CV. Every split fits its own QC transform, coefficients and intercept."""
    y=relevance(data.times)
    objectives=[]
    for seed in SEEDS:
        for tr,va in grouped(data,seed):
            fp=data.K[np.ix_(tr,tr)]
            cross=data.K[np.ix_(va,tr)]
            z=standardize(data.x,*scale(data.x[tr]))
            zt=z[tr]
            scores=[]
            for kind in ("linear","rbf"):
                km=qc_kernel(zt,zt,kind)
                kv=qc_kernel(z[va],zt,kind)
                for func,a,lam in GRID:
                    if func!=kind:
                        continue
                    alpha,b=intercept_ridge((1-a)*fp+a*km,y[tr],lam)
                    scores.append(((1-a)*cross+a*kv)@alpha+b)
            objectives.append(objective(np.column_stack(scores),data.credit[va],y[va]))
    mean=np.mean(objectives,axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("Nonfinite validation objective")
    best=GRID[int(mean.argmax())]
    return fit_kernel(data.K,data.x,y,best),mean


def crossfit(data):
    """Nested training offsets for the graph and the four graph-weight validation fits.

    Hyperparameter choice also excludes the predicted group. For a validation block i,
    train the graph on j != i with prior offsets fit without both i and j.
    """
    parts=list(grouped(data,SEEDS[0]))
    blocks=[v for _,v in parts]
    main=np.full(len(data.times),np.nan)
    nested=np.full((4,len(main)),np.nan)
    for i,(train,hold) in enumerate(parts):
        main[hold]=data.train_predict(train,hold)
        for j in range(i):
            both=np.r_[hold,blocks[j]]
            other=np.setdiff1d(train,blocks[j])
            if not set(data.group[both]).isdisjoint(data.group[other]):
                raise ValueError("Prior group leakage")
            values=data.train_predict(other,both)
            nested[i,blocks[j]]=values[len(hold):]
            nested[j,hold]=values[:len(hold)]
    if not np.isfinite(main).all() or not all(np.isfinite(nested[i,tr]).all() for i,(tr,_) in enumerate(parts)):
        raise ValueError("Incomplete graph training priors")
    return main,[(tr,va,nested[i,tr]) for i,(tr,va) in enumerate(parts)]
