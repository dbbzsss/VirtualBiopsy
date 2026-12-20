"""VB1 production hex-grid masks. Global 0-based indices and full ideal denominators."""
import numpy as np

def _get_ij(value,name):
    x=np.asarray(value)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or x.dtype.kind not in 'iu':
        raise ValueError(f'{name}: expected nonempty Nx2 integer array [row,col]')
    x=x.astype(np.int64,copy=False)
    if not np.all((x[:,0]-x[:,1])%2==0):
        raise ValueError(f'{name}: Visium row/col parity mismatch')
    return x

def sample_geometries(ij,pitch_mm,selected_indices,centers_ij=None,angles_deg=None,*,kind='rect',length_mm=4.0,width_mm=.8,min_coverage=.70,device='auto',chunk_size=128,seed=0,n=500):
    grid=_get_ij(ij,'ij')
    if len(np.unique(grid,axis=0))!=len(grid): raise ValueError('duplicate ij')
    raw=np.asarray(selected_indices)
    if raw.dtype.kind=='b':
        if raw.shape!=(len(grid),): raise ValueError('mask length')
        raw=np.flatnonzero(raw)
    if raw.ndim!=1 or raw.dtype.kind not in 'iu' or len(np.unique(raw))!=len(raw) or np.any((raw<0)|(raw>=len(grid))):raise ValueError('invalid selected_indices')
    sel=raw.astype(np.int64)
    if kind=='strip':kind='rect'
    if kind not in ('rect','circle') or not np.isfinite([pitch_mm,length_mm,width_mm,min_coverage]).all() or min(pitch_mm,length_mm,width_mm)<=0 or not 0<min_coverage<=1 or chunk_size<1: raise ValueError('invalid geometry')
    draw=np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
    if centers_ij is None:
        if not len(sel):return []
        centers_ij=grid[sel[draw.integers(len(sel),size=n)]]
    centers=_get_ij(centers_ij,'centers_ij')
    if angles_deg is None:angles_deg=draw.uniform(0,np.pi,len(centers))*180/np.pi
    ang=np.asarray(angles_deg,float)
    if ang.shape!=(len(centers),) or not np.isfinite(ang).all():raise ValueError('one finite angle per center')
    rad=np.hypot(length_mm,width_mm)/2 if kind=='rect' else np.sqrt(length_mm*width_mm/np.pi)
    eps=1e-9
    sx=pitch_mm/2; sy=np.sqrt(3)*pitch_mm/2
    nr=int(np.ceil((rad+eps)/sy)); nc=int(np.ceil((rad+eps)/sx))
    rr,cc=np.meshgrid(np.arange(-nr,nr+1),np.arange(-nc,nc+1),indexing='ij')
    keep=(rr-cc)%2==0
    ideal_x=(cc[keep]*sx)[None,:]; ideal_y=(rr[keep]*sy)[None,:]
    selected=grid[sel]
    cuda=None
    if device!='cpu':
      try:
        import torch
        if torch.cuda.is_available(): cuda=torch.device('cuda' if device in ('auto','cuda') else device)
      except ImportError:
        pass
    if device not in ('auto','cpu') and cuda is None: raise RuntimeError('requested CUDA unavailable')
    def evaluate(use_cuda):
        if use_cuda:
            def tensor(x):return torch.as_tensor(x,device=cuda)
        else:
            def tensor(x):return x
        def inside(dx,dy,c,s):
            if kind=='circle':return dx*dx+dy*dy<=(rad+eps)**2
            return (abs(c*dx+s*dy)<=length_mm/2+eps)&(abs(-s*dx+c*dy)<=width_mm/2+eps)
        out=[]
        ix=tensor(ideal_x); iy=tensor(ideal_y)
        for j in range(0,len(centers),chunk_size):
            rc=centers[j:j+chunk_size]
            a=np.deg2rad(ang[j:j+len(rc)])[:,None]
            c=tensor(np.cos(a)); s=tensor(np.sin(a))
            dx=tensor((selected[None,:,1]-rc[:,None,1])*sx); dy=tensor((selected[None,:,0]-rc[:,None,0])*sy)
            aok=inside(dx,dy,c,s)
            ni=inside(ix,iy,c,s).sum(axis=1)
            if use_cuda:aok=aok.cpu().numpy(); ni=ni.cpu().numpy()
            if kind=='circle':ni=np.repeat(ni[0],len(rc))
            for row,denom in zip(aok,ni):
                idx=sel[np.flatnonzero(row)]; k=len(idx); nideal=int(denom)
                if nideal<=0 or k>nideal:raise RuntimeError('invalid denominator/axis')
                cov=k/nideal
                out.append({'idx':idx,'k':k,'nideal':nideal,'coverage':cov,'valid':bool(cov>=min_coverage)})
        return out
    if cuda is None:return evaluate(False)
    try:return evaluate(True)
    except RuntimeError as exc:
        if device!='auto' or ('CUDA' not in str(exc).upper() and 'MEMORY' not in str(exc).upper()): raise
        import warnings
        warnings.warn(f'VB1 CUDA failed; CPU fallback: {exc}',RuntimeWarning)
        return evaluate(False)

