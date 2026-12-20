"""Geometry-only spatial sampling planner; never accepts RNA input."""
import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from . import legacy_geometry as g
from .geometry_opt import mm,predict,TIE_ATOL
from .geom_reference import sample_geometries

ARMS=('Random-feasible','Maximum-coverage','Spatially balanced sampling','M3 geometric 0.5R')
SUPPORTED=('1x','4x')
def read_mask(p):
    p=Path(p)
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)-{'ij','mask','pitch_mm'}:raise ValueError('geometry-only NPZ permits ij,mask,pitch_mm only')
        a,t,q=z['ij'],z['mask'],z['pitch_mm']
    return validated(a,t,q)
def validated(ij,mask,pitch):
    a=np.asarray(ij); t=np.asarray(mask); q=np.asarray(pitch)
    if a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in 'iu' or len(np.unique(a,axis=0))!=len(a) or not np.all((a[:,0]-a[:,1])%2==0):raise ValueError('unique integer staggered row/col required')
    if t.shape!=(len(a),) or t.dtype.kind not in 'bui' or not np.isin(t,[0,1]).all() or not t.any():raise ValueError('nonempty binary mask required')
    if q.ndim or not np.isfinite(q) or q<=0:raise ValueError('positive scalar pitch_mm required')
    return a.astype(np.int64,copy=False),t.astype(bool),float(q)
def circ_candidates(ij,mask,pitch,slide,layer,m,size,area,device):
    on=np.flatnonzero(mask)
    if m==1:
        draw=np.random.default_rng(g.native_seed(slide,layer)); ids=draw.choice(on,size).reshape(-1,1); aa=draw.uniform(0,180,size)
    else:
        draw=np.random.default_rng(g.sd(g.RULE_VERSION,'multiple-circles',slide,layer,m))
        ids=draw.choice(on,size=(size,m),replace=True);aa=np.zeros(size)
    c=ij[ids];xy=mm(c.reshape(-1,2),pitch).reshape(size,m,2)
    source=[sample_geometries(ij,pitch,on,c[:,i],aa,kind='circle',length_mm=area/m,width_mm=1.,min_coverage=g.THRESHOLD,device=device) for i in range(m)]
    out=[];r=math.sqrt(area/(m*math.pi))
    for j in range(size):
        p=[x[j] for x in source]; idx=np.unique(np.concatenate([x['idx'] for x in p]))
        den=sum(x['nideal'] for x in p);v=len(idx)/den
        if m==1: reason='ELIGIBLE' if p[0]['valid'] else 'COVERAGE_LT_70'; design='circle'
        else:
            sep=float(pdist(xy[j]).min()); design=f'circular_core_{m}'
            reason=('CENTER_SEPARATION_LT_2R' if sep<2*r-1e-12 else 'REUSED_SPOT_BETWEEN_CORES' if len(idx)!=sum(len(x['idx']) for x in p)
                else 'SINGLE_CORE_COVERAGE_LT_70' if min(x['coverage'] for x in p)<g.THRESHOLD else 'COMBINED_COVERAGE_LT_70' if v<g.THRESHOLD else 'ELIGIBLE')
        out.append(g.shape_pack(design,idx,reason=='ELIGIBLE',den,v,c[j], [aa[j]] if m==1 else np.zeros(m),m,reason))
    return out
def expand_bank(ij,mask,pitch,slide,layer,device):
    C,B,A=g.generate_fair(ij,mask,pitch,slide,layer,device)
    E=[list(x) for x in B]
    for m in (1,2,3):
        ix=m+1; n=len(B[ix]); D=circ_candidates(ij,mask,pitch,slide,layer,m,4*n,g.A0,device)
        for i,j in enumerate(B[ix]):
            if not (np.array_equal(D[i][1],C[j][1]) and np.array_equal(D[i][5],C[j][5]) and D[i][2:5]==C[j][2:5]):
                raise RuntimeError('locked candidate stream / validity drift')
        E[ix].extend(range(len(C),len(C)+3*n));C.extend(D[n:])
    return C,B,E,A
def frozen_plan(ij,mask,pitch,slide,layer='whole',*,device='cpu',expanded=True):
    ij,mask,pitch=validated(ij,mask,pitch)
    if expanded:C,B,E,A=expand_bank(ij,mask,pitch,str(slide),str(layer),device)
    else:C,B,A=g.generate_fair(ij,mask,pitch,str(slide),str(layer),device);E=None
    Z,info=g.geometric_objectives(ij,mask,pitch,C)
    P=np.full((len(C),4),np.nan);P[:,2]=predict(ij,mask,pitch,.5*info['mask_equivalent_R_mm'],C,device=device)
    out={'metadata':info,'proposals':C,'objective_maxcoverage':Z[:,2],'objective_sbs':Z[:,4],'objective_euclidean':P[:,2], 'anchors':A,'pools':{}}
    for s,lists in [('1x',B),('4x',E)]:
        if lists is None:continue
        d,t,k,pool,prototype,_=g.choose(C,lists,A,Z,P,str(slide),str(layer))
        m=[g.METHODS.index(n) for n in ARMS]
        out['pools'][s]=dict(scenario_ids=lists,selected=d[2:5,0][:,:,m],status=t[2:5,0][:,:,m], k=k[2:5,0],comparison_pool_size=pool[2:5,0],canonical=prototype[2:5])
    return out
def operation_plan(ij,mask,pitch,slide,layer,m,area,shape,device):
    """User area/shape outside registered defaults; no claim of historical equivalence."""
    if m not in (1,2,3) or not math.isfinite(area) or area<=0 or shape not in ('circle','strip'):raise ValueError('invalid geometry')
    if shape=='strip' and m!=1:raise ValueError('legacy configurable strip uses one operation only')
    ij,mask,pitch=validated(ij,mask,pitch)
    n=g.N if m==1 else g.CORE_CANDIDATES
    if shape=='circle':C=circ_candidates(ij,mask,pitch,slide,layer,m,n,area,device)
    else:
        x=np.random.default_rng(g.native_seed(slide,layer));cc=ij[x.choice(np.flatnonzero(mask),n)]; aa=np.zeros(n)
        S=sample_geometries(ij,pitch,mask,cc,aa,kind='rect',length_mm=4,width_mm=area/4.,device=device)
        C=[g.shape_pack('fixed_width_by_area_strip',c['idx'],c['valid'],c['nideal'],c['coverage'],[cc[i]],[0.],1,'ELIGIBLE' if c['valid'] else 'COVERAGE_LT_70') for i,c in enumerate(S)]
    ids=[[] for _ in range(5)];ids[(m+1) if shape=='circle' else 3]=list(range(len(C)))
    an=np.zeros((5,g.N),np.int32); ix=(m+1) if shape=='circle' else 3;an[ix]=np.arange(g.N)
    # A strip uses the same matching/selection policies on its own single operation, not the original mixed FREE_SINGLE_OP scenario.
    Z,M=g.geometric_objectives(ij,mask,pitch,C);P=np.full((len(C),4),np.nan)
    P[:,2]=predict(ij,mask,pitch,.5*M['mask_equivalent_R_mm'],C,device=device)
    e=[]
    for ep in range(g.N):
        x0=C[ep]
        if not x0[2]:e.append(dict(episode=ep,status='INFEASIBLE_PHYSICAL_ANCHOR'));continue
        k=len(x0[1]); re={}
        for j,c in enumerate(C):
            if c[2] and len(c[1])==k:re.setdefault(c[1].astype('<i8',copy=False).tobytes(),j)
        a=re[x0[1].astype('<i8',copy=False).tobytes()]
        choice=[a]+[j for j in sorted(re.values()) if j!=a]
        rng=np.random.default_rng(g.sd(g.RULE_VERSION,'user-area-shape',slide,layer,shape,m,ep,len(choice)))
        j=[int(rng.choice(choice))]+[min(choice,key=lambda j:(g.tie(z[j]),j)) for z in [Z[:,2],Z[:,4],P[:,2]]]
        e.append(dict(episode=ep,status='COMPARABLE' if len(choice)>1 else 'COMMON_FALLBACK_ONLY_ONE_UNIQUE',effective_k=k,by_method={k:candidate_json(i,C,Z[:,2],Z[:,4],P[:,2]) for k,i in zip(ARMS,j)}))
    return dict(engineering_only_not_registered=True,metadata=M,proposals=len(C),legal=sum(c[2] for c in C),area_mm2=area,shape=shape,cores=m,episodes=e)
def candidate_json(i,c,mc,sbs,e):
    if i<0:return None
    q=c[i]
    return dict(draw_id=int(i),centers_ij=q[5].tolist(),spot_global_indices=q[1].tolist(),coverage=float(q[4]),nideal=int(q[3]),cores=int(q[7]),
        euclidean_05R=float(e[i]),maxcoverage_fraction=-float(mc[i]),sbs_total_variation=float(sbs[i]))
def summarize(plan,pool,cores):
    P=plan['pools'][pool];m=cores-1; ix=cores+1; X=P['scenario_ids'][ix];A=plan['anchors'][ix]
    C=plan['proposals']; k=P['k'][m];t=P['status'][m];sel=P['selected'][m]
    return dict(scenario=g.SCENARIOS[ix],pool=pool,area_mm2=g.A0,coverage_min=g.THRESHOLD,metadata=plan['metadata'],
     proposed=len(X),legal=sum(C[i][2] for i in X),unique_legal=len(set(int(P['canonical'][m,i]) for i in X if C[i][2])),
     episodes=[dict(episode=i,anchor_draw=int(A[i]),effective_k=int(k[i]),pool_size=int(P['comparison_pool_size'][m,i]),
       by_method={name:dict(status=g.STATUS[int(t[i,j])],layout=candidate_json(int(sel[i,j]),C,plan['objective_maxcoverage'],plan['objective_sbs'],plan['objective_euclidean']))
                  for j,name in enumerate(ARMS)}) for i in range(g.N)])


# Public API alias for standard multi-core planning.
plan_sampling = frozen_plan
