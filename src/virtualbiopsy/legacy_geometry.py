"""Prespecified geometry-only candidate harness for the immutable M3 predict."""
import hashlib, math
from collections import defaultdict, Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from virtualbiopsy.geometry_opt import generate, predict, mm, SEED, TIE_ATOL
from virtualbiopsy.geom_reference import sample_geometries

SCENARIOS=('FREE_SINGLE_OP','FIXED_STRIP','FIXED_CIRCULAR_CORE','FIXED_TWO_CORES','FIXED_THREE_CORES','NATIVE_RAW_M3')
BUDGETS=('FULL','B32','B64','B128')
METHODS=('Fixed-layout','Fixed-strip','Random-feasible','Max-dispersion','Maximum-coverage','Center-based','Edge-aware',
         'Spatially balanced sampling','M3 frozen objective','M3 fixed Peng mm','M3 geometric 0.5R','M3 geometric 1mm',
         'Oracle-best','NATIVE_FIXED_STRIP','NATIVE_ORIGINAL_M3')
A0=3.2
N=128
CORE_CANDIDATES=1024
THRESHOLD=.70
BUFFER_MM=1.0
EDGE_RISK_MM=.2
SBS='Spatially balanced sampling'
ZERO='fixed_strip_0_deg'
PENG_Q=.24578600574934895
PENG_ABS=1.0304034100679662
RULE_VERSION='FINAL-BENCHMARK-MASK-LOCK-1.0'
OFF=np.array([[0,2],[0,-2],[1,1],[1,-1],[-1,1],[-1,-1]],np.int32)
POP=np.array([k.bit_count() for k in range(256)],np.uint8)
STATUS={0:'COMPARABLE',1:'COMMON_FALLBACK_ONLY_ONE_UNIQUE',2:'INFEASIBLE_PHYSICAL_ANCHOR',
        3:'NONAPPLICABLE_OR_NO_FIXED_COMPARATOR',4:'METHOD_TECH_FAILURE',5:'MISSING_RNA',6:'NATIVE_UNPAIRED_TRUNCATED'}
def sd(*x):
    s='|'.join(map(str,x));return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')
def native_seed(slide,layer):
    return int.from_bytes(hashlib.sha256(f'{SEED}:{slide}:{layer}'.encode()).digest()[:8],'little')
def shape_pack(name,idx,ok,den,cov,centres,angles,ops,reason):
    return (name,np.asarray(idx,dtype=np.int64),bool(ok),int(den),float(cov),np.asarray(centres,dtype=np.int32),np.asarray(angles,dtype=np.float64),int(ops),reason)
def circ_cores(ij,mask,pitch,slide,layer,m,device):
    assert m in (2,3)
    t=CORE_CANDIDATES; s=np.flatnonzero(mask); g=np.random.default_rng(sd(RULE_VERSION,'multiple-circles',slide,layer,m))
    selected_centers=g.choice(s,size=(t,m),replace=True)
    centers=ij[selected_centers]; center_mm=mm(centers.reshape(-1,2),pitch).reshape(t,m,2)
    files=[]
    for i in range(m):
        files.append(sample_geometries(ij,pitch,s,centers[:,i],np.zeros(t),kind='circle',length_mm=A0/m,width_mm=1.,
                                      min_coverage=THRESHOLD,device=device))
    out=[];r=math.sqrt(A0/(m*math.pi))
    for t0 in range(t):
        row=[q[t0] for q in files]; covs=[x['coverage'] for x in row]
        d=sum(x['nideal'] for x in row);pts=np.unique(np.concatenate([x['idx'] for x in row]));c=len(pts)/d
        # Each circular physical operation is nonoverlapping; reject any duplicate sampled spot.
        sep=float(pdist(center_mm[t0]).min())
        why=('CENTER_SEPARATION_LT_2R' if sep<2*r-1e-12 else 'REUSED_SPOT_BETWEEN_CORES' if len(pts)!=sum(len(x['idx']) for x in row)
             else 'SINGLE_CORE_COVERAGE_LT_70' if min(covs)<THRESHOLD else 'COMBINED_COVERAGE_LT_70' if c<THRESHOLD else 'ELIGIBLE')
        out.append(shape_pack(f'circular_core_{m}',pts,why=='ELIGIBLE',d,c,centers[t0],np.zeros(m),m,why))
    return out
def generate_fair(ij,mask,pitch,slide,layer,device):
    d=generate(ij,mask,pitch,native_seed(slide,layer),device=device,n=N)
    assert len(d)==1024
    orig_base=[x for x in d if x[0]=='base_strip_0.8x4']
    centers=np.array([q[5][0] for q in orig_base]); s=np.flatnonzero(mask)
    zero=sample_geometries(ij,pitch,s,centers,np.zeros(N),kind='rect',length_mm=4,width_mm=.8,min_coverage=THRESHOLD,device=device)
    C=[shape_pack(ZERO,q['idx'],q['valid'],q['nideal'],q['coverage'],[centers[i]],[0.],1,'ELIGIBLE' if q['valid'] else 'COVERAGE_LT_70') for i,q in enumerate(zero)]
    for q in d:
        if q[0].startswith('dispersed_'):continue  # old short strips belong only to original native M3
        C.append(shape_pack(*q,1,'ELIGIBLE' if q[2] else 'COVERAGE_LT_70'))
    core1=[i for i,x in enumerate(C) if x[0]=='circle'];assert len(core1)==N
    loc2=len(C); C.extend(circ_cores(ij,mask,pitch,slide,layer,2,device))
    loc3=len(C); C.extend(circ_cores(ij,mask,pitch,slide,layer,3,device))
    one=list(range(loc2));fr=[i for i in one if C[i][0] in (ZERO,'base_strip_0.8x4','axis_parallel','axis_perpendicular')]
    ids=[one,fr,core1,list(range(loc2,loc3)),list(range(loc3,len(C)))]
    anchor=np.array([list(range(N)),list(range(N)),core1,list(range(loc2,loc2+N)),list(range(loc3,loc3+N))],np.int32)
    return C,ids,anchor
def mask_geometry(ij,mask,pitch):
    sel=np.flatnonzero(mask); ax=ij[sel]; xy=mm(ax,pitch)
    occupied={tuple(x) for x in ax}
    bd=np.array([any((int(x+dr),int(y+dc)) not in occupied for dr,dc in OFF) for x,y in ax])
    if not bd.any():raise ValueError('No captured boundary')
    dep=cKDTree(xy[bd]).query(xy,k=1)[0]
    val,levels,cnts=np.unique(dep,return_inverse=True,return_counts=True)
    cov_neighbors=cKDTree(xy).query_ball_point(xy,BUFFER_MM+1e-10)
    nb=np.zeros((len(sel),(len(sel)+7)//8),dtype=np.uint8)
    for t,i in enumerate(cov_neighbors):
        a=np.asarray(i);np.bitwise_or.at(nb[t],a//8,np.left_shift(1,a%8).astype(np.uint8))
    # Four nearly equal-area deterministic partitions; ties break by opposite coordinate then source row.
    lab=np.full(len(sel),-1,int); sort_x=np.lexsort((sel,xy[:,1],xy[:,0]))
    for i,h in enumerate(np.array_split(sort_x,2)):
        order=h[np.lexsort((sel[h],xy[h,0],xy[h,1]))]
        for j,sub in enumerate(np.array_split(order,2)):lab[sub]=2*i+j
    assert (lab>=0).all()
    inv=np.full(len(mask),-1,np.int64);inv[sel]=np.arange(len(sel))
    f=np.bincount(lab,minlength=4)/len(sel);F=np.cumsum(cnts)/len(sel)
    return xy,dep,levels,val,F,nb,lab,f,inv,bd
def geometric_objectives(ij,mask,pitch,C):
    xy,depth,lev,val,F,nb,lab,f,inv,bd=mask_geometry(ij,mask,pitch)
    M=len(C)
    # All numeric criteria are minimized. First Min-separation is unused (0) for single-operation choices.
    Z=np.full((M,6),np.nan,np.float64); centre=xy.mean(0)
    for i,a in enumerate(C):
        if not a[2]:continue
        w=inv[a[1]];assert len(w)>0 and (w>=0).all()
        x=xy[w]
        Z[i,0]=float(np.linalg.norm(x.mean(0)-centre))
        Z[i,1]=-float(pdist(x).mean()) if len(w)>1 else 0.
        Z[i,2]=-float(POP[np.bitwise_or.reduce(nb[w],axis=0)].sum()/len(xy))
        fw=np.cumsum(np.bincount(lev[w],minlength=len(val)))/len(w)
        Z[i,3]=float(np.sum(np.abs(fw[:-1]-F[:-1])*np.diff(val)))  # exact Wasserstein-1 discrete weighted CDF
        Z[i,4]=float(np.abs(np.bincount(lab[w],minlength=4)/len(w)-f).sum()*.5)
        Z[i,5]=-float(pdist(mm(a[5],pitch)).min()) if a[7]>1 else 0.
    return Z,dict(fraction_points_within_0_2mm_of_capture_mask_boundary=float(np.mean(depth<=EDGE_RISK_MM+1e-12)),
                  n_boundary_spots=int(bd.sum()),geometric_equal_area_partitions_nonempty=int((f>0).sum()),
                  mask_equivalent_R_mm=float(math.sqrt(len(xy)*math.sqrt(3)/2*pitch**2/math.pi)),n_tissue=len(xy))
def tie(x):return round(float(x)/TIE_ATOL)
def candidate_hash(id,idx):return hashlib.sha256(np.asarray(idx,dtype='<i8').tobytes()).hexdigest()
def choose(C,ids,anchor,Z,P,slide,layer):
    nsc=len(SCENARIOS)-1;shape=(nsc,len(BUDGETS),N,len(METHODS))
    D=np.full(shape,-1,np.int32); T=np.full(shape,3,np.uint8)
    K=np.full(shape[:-1],-1,np.int32); Npool=np.zeros(shape[:-1],np.int32)
    prototypes=np.full((nsc,len(C)),-1,np.int32)
    canonical=[candidate_hash(i,c[1]) for i,c in enumerate(C)]
    assert P.shape==(len(C),4) and Z.shape==(len(C),6)
    whole={k:METHODS.index(k) for k in METHODS}
    allowed='Fixed-layout,Random-feasible,Max-dispersion,Maximum-coverage,Center-based,Edge-aware,Spatially balanced sampling,M3 frozen objective,M3 fixed Peng mm,M3 geometric 0.5R,M3 geometric 1mm,Oracle-best'.split(',')
    sums=[]; U=np.rint(Z/TIE_ATOL); V=np.rint(P/TIE_ATOL)
    for sc,pool in enumerate(ids):
        A=SCENARIOS[sc]; names=allowed+(['Fixed-strip'] if sc<2 else [])
        valid=defaultdict(dict)
        for i in pool:
            if not C[i][2]:continue
            k=len(C[i][1])
            c=valid[k].setdefault(canonical[i],i);prototypes[sc,i]=c
        ordered={k:sorted(x.values(),key=lambda i:(sd(RULE_VERSION,slide,layer,A,k,i),i)) for k,x in valid.items()}
        tied=Counter();pro={len(C[i][1]) for i in pool if C[i][2]}
        for e,i0 in enumerate(anchor[sc]):
            i=int(i0)
            for b,ss in enumerate(BUDGETS):
                K[sc,b,e]=len(C[i][1]);
                if not C[i][2]:
                    for m in names:T[sc,b,e,whole[m]]=2
                    continue
                x=prototypes[sc,i]
                use=[x]+[j for j in ordered[len(C[i][1])] if j!=x]
                if ss!='FULL':use=use[:int(ss[1:])]
                Npool[sc,b,e]=len(use)
                assert len(use) and len({len(C[j][1]) for j in use})==1 and len({C[j][7] for j in use})==1
                if len(use)==1:
                    for m in names:
                        D[sc,b,e,whole[m]]=x;T[sc,b,e,whole[m]]=1
                    continue
                def low(g,cols):
                    take=np.asarray(g,dtype=np.int32)
                    for s in cols:
                        values=s[take]
                        vmin=values.min()
                        take=take[values==vmin]
                        if len(take)==1:break
                    return int(take.min()),len(take)
                def install(m,j,c):
                    D[sc,b,e,whole[m]]=j;T[sc,b,e,whole[m]]=0
                    if c>1:tied[(ss,m)]+=1
                install('Fixed-layout',x,1)
                if sc<2:
                    zero=[i for i in use if C[i][0]==ZERO]
                    assert zero
                    j,t=low(zero,[U[:,0]]);install('Fixed-strip',j,t)
                rr=np.random.default_rng(sd(RULE_VERSION,'uniform-pool',slide,layer,A,ss,e,len(use)))
                install('Random-feasible',int(rr.choice(use)),1)
                for m,col in [('Maximum-coverage',2),('Center-based',0),('Edge-aware',3),(SBS,4)]:
                    j,t=low(use,[U[:,col]]);install(m,j,t)
                j,t=low(use,[U[:,5],U[:,1]]);install('Max-dispersion',j,t)
                for ii,m in enumerate(METHODS[8:12]):
                    if not np.isfinite(P[use,ii]).all(): T[sc,b,e,whole[m]]=4;continue
                    j,t=low(use,[V[:,ii]]);install(m,j,t)
                T[sc,b,e,whole['Oracle-best']]=0  # values are intentionally unread in this process; choose post hoc only
        sums.append(dict(scenario=A,n_proposed=len(pool),n_feasible=sum(C[i][2] for i in pool),n_unique_feasible=int(sum(map(len,valid.values()))),
                         n_exact_k_strata=len(pro),n_anchor_scheduled=N,n_anchor_feasible=sum(C[i][2] for i in anchor[sc]),
                         coverage_rejection_reasons=dict(Counter(C[i][8] for i in pool if not C[i][2])),
                         tie_counts=[{'budget':b,'method':m,'n_tied_first_place':t} for (b,m),t in sorted(tied.items())]))
    return D,T,K,Npool,prototypes,sums
def pack(C,SC,Ganchor,D,T,K,Npool,Canonical,geom_vals,M3):
    k=np.array([len(c[1]) for c in C],dtype=np.int32); ip=np.r_[0,np.cumsum(k,dtype=np.int64)]
    q=np.concatenate([c[1].astype(np.int32) for c in C])
    cen=np.full((len(C),3,2),-1,np.int32); angle=np.full((len(C),3),np.nan)
    for i,c in enumerate(C):
        cen[i,:len(c[5])]=c[5];angle[i,:len(c[6])]=c[6]
    reach=np.zeros((len(SC),len(C)),bool)
    for i,w in enumerate(SC):reach[i,w]=True
    return dict(indptr=ip,indices=q,candidate_id=np.arange(len(C)),centers_ij=cen,angles_degrees=angle,k_counts=k,
                designs=np.array([c[0] for c in C]),fail_reason=np.array([c[8] for c in C]),selected=D,
                scenario_membership=reach,canonical_id=Canonical,anchors=Ganchor,status=T,k=K,n_pool=Npool,
                nideal=np.array([c[3] for c in C]),cover=np.array([c[4] for c in C]),operations=np.array([c[7] for c in C]),
                valid=np.array([c[2] for c in C]),geom_values=geom_vals,prior_predictions=M3,scenarios=np.array(SCENARIOS[:-1]),
                budgets=np.array(BUDGETS),methods=np.array(METHODS),
                geometry_signature=np.array([candidate_hash(i,c[1]) for i,c in enumerate(C)]))
