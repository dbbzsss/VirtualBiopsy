"""Mask-only geometry and covariance-based design search; no expression reader."""
import numpy as np
from .geom_reference import sample_geometries
DESIGNS=('base_strip_0.8x4','slender_strip_0.4x8','short_strip_1.6x2','circle','dispersed_2','dispersed_3','axis_parallel','axis_perpendicular')
N=128
TIE_ATOL=1e-12
SEED=245701
def mm(a,p):return np.c_[a[:,1]*p/2,a[:,0]*p*np.sqrt(3)/2]
def generate(ij,mask,pitch,seed,device='auto',n=N):
 sel=np.flatnonzero(mask)
 if not len(sel):return []
 rng=np.random.default_rng(seed)
 cen=ij[rng.choice(sel,n)]; ang=rng.uniform(0,180,n)
 _,_,v=np.linalg.svd(mm(ij[sel],pitch)-mm(ij[sel],pitch).mean(0),full_matrices=False)
 axis=np.rad2deg(np.arctan2(v[0,1],v[0,0])) if len(v)>0 else 0.
 out=[]
 def go(c,a,l,w,k='rect'):return sample_geometries(ij,pitch,sel,c,a,kind=k,length_mm=l,width_mm=w,device=device)
 for design,l,w,k,angles in [(DESIGNS[0],4,.8,'rect',ang),(DESIGNS[1],8,.4,'rect',ang),(DESIGNS[2],2,1.6,'rect',ang),(DESIGNS[3],4,.8,'circle',ang),('axis_parallel',4,.8,'rect',np.full(n,axis)),('axis_perpendicular',4,.8,'rect',np.full(n,axis+90))]:
  for j,q in enumerate(go(cen,angles,l,w,k)):
   out.append((design,q['idx'],q['valid'],q['nideal'],q['coverage'],[cen[j]],[angles[j]]))
 for m in [2,3]:
  C=[ij[rng.choice(sel,n)] for _ in range(m)]; A=[rng.uniform(0,180,n) for _ in range(m)]
  W=[go(c,a,4/m,.8) for c,a in zip(C,A)]
  for j in range(n):
   pieces=[x[j] for x in W]; cc=[x[j] for x in C]; aa=[x[j] for x in A]
   # Enumerate theoretical sites uniquely across component windows, including missing tissue.
   radius=np.hypot(4/m,.8)/2+1e-9
   dr=int(np.ceil(2*radius/(pitch*np.sqrt(3))));dc=int(np.ceil(2*radius/pitch))
   r,c=np.meshgrid(np.arange(-dr,dr+1),np.arange(-dc,dc+1),indexing='ij')
   off=np.c_[r[(r-c)%2==0],c[(r-c)%2==0]]
   dx,dy=mm(off,pitch).T; sites=[]
   for centru,theta in zip(cc,aa):
    co,si=np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))
    ok=(np.abs(co*dx+si*dy)<=2/m+1e-9)&(np.abs(-si*dx+co*dy)<=.4+1e-9)
    sites.append(off[ok]+centru)
   den=len(np.unique(np.concatenate(sites),axis=0))
   Q=np.unique(np.concatenate([w['idx'] for w in pieces]))
   sep=min(np.linalg.norm(mm(np.array(cc),pitch)[a]-mm(np.array(cc),pitch)[b]) for a in range(m) for b in range(a))
   cov=len(Q)/den
   out.append((f'dispersed_{m}',Q,all(p['valid'] for p in pieces) and sep>=.8 and cov>=.7,den,cov,cc,aa))
 return out
def predict(ij,mask,pitch,ell,candidates,device='auto'):
 import torch
 dev='cuda' if device=='auto' and torch.cuda.is_available() else ('cpu' if device=='auto' else device)
 coord=torch.as_tensor(mm(ij[mask],pitch),device=dev,dtype=torch.float64)
 M=len(coord); ps=torch.empty(M,dtype=torch.float64,device=dev)
 for j in range(0,M,512):
  ps[j:j+512]=torch.exp(-torch.cdist(coord[j:j+512],coord,compute_mode="donot_use_mm_for_euclid_dist")/ell).mean(1)
 mean=ps.mean()
 inv=np.full(len(ij),-1);inv[np.flatnonzero(mask)]=np.arange(M)
 ans=np.full(len(candidates),np.nan); groups={}
 for i,q in enumerate(candidates):
  if q[2]:groups.setdefault(len(q[1]),[]).append(i)
 for k,ii in groups.items():
  batch=max(1,min(64,4000000//(k*k)))
  for j in range(0,len(ii),batch):
   inds=ii[j:j+batch]; ix=torch.as_tensor(np.stack([inv[candidates[i][1]] for i in inds]),device=dev)
   c=coord[ix]
   ans[inds]=(torch.exp(-torch.cdist(c,c,compute_mode="donot_use_mm_for_euclid_dist")/ell).mean((1,2))-2*ps[ix].mean(1)+mean).cpu().numpy()
 return ans
def pair(cands,pred):
 ks=np.array([len(c[1]) for c in cands]); base=[]; opt=[]
 for k in sorted(set(ks)):
  orig=[i for i,c in enumerate(cands) if c[0]==DESIGNS[0] and len(c[1])==k and c[2]]
  alternatives=[i for i,c in enumerate(cands) if c[0]!=DESIGNS[0] and len(c[1])==k and c[2]]
  alternatives.sort(key=lambda i:(round(pred[i]/TIE_ATOL),i))
  for a,b in zip(orig,alternatives):
   base.append(a);opt.append(b if pred[b]<pred[a]-TIE_ATOL else a)
 return np.array(base,dtype=np.int64),np.array(opt,dtype=np.int64)


