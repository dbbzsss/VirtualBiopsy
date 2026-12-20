"""Post-lock numerical assessment of signed program vectors and retrospective Oracle."""
import numpy as np
def loss49(window,reference,scale,names,expected):
    if tuple(names)!=tuple(expected) or len(expected)!=49 or len(set(expected))!=49:raise ValueError('fixed ordered 49 program axis required')
    w=np.asarray(window,dtype=float);r=np.asarray(reference,dtype=float);sd=np.asarray(scale,dtype=float)
    if w.ndim!=2 or w.shape[1]!=49 or r.shape!=(49,) or sd.shape!=(49,):raise ValueError('invalid locked axes')
    if not np.isfinite(sd).all() or np.any(sd<=0):raise ValueError('missing or nonpositive development SD')
    if not np.isfinite(r).all():raise ValueError('not all 49 reference programs scorable')
    ok=np.isfinite(w).all(1);err=(w-r)/sd
    out=np.full(len(w),np.nan)
    out[ok]=np.mean(np.square(err[ok]),axis=1)
    return out
def oracle49(window,reference,scale,names,expected,candidates):
    e=loss49(window,reference,scale,names,expected)
    c=np.asarray(candidates)
    if c.shape!=(len(e),) or c.dtype.kind not in 'iu' or np.unique(c).size!=len(c):raise ValueError('unique explicit integer candidate IDs required')
    k=np.flatnonzero(np.isfinite(e))
    if not len(k):return dict(candidate_id=None,MSE=None,deployable=False,n_programs=49,reason='NO_FULL_49_ELIGIBLE_LAYOUT')
    j=min(k,key=lambda i:(e[i],int(c[i])))
    return dict(candidate_id=int(c[j]),MSE=float(e[j]),deployable=False,n_programs=49,reason='SAME_LAYOUT_RETROSPECTIVE_ONLY')
