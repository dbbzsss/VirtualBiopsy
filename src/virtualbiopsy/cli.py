import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np
from .engine import read_mask,operation_plan,frozen_plan,summarize
from .assessment import oracle49,loss49
def main(argv=None):
    p=argparse.ArgumentParser(prog='virtualbiopsy')
    q=p.add_subparsers(required=True,dest='cmd')
    a=q.add_parser('plan',help='strict geometry-only input; never reads counts')
    a.add_argument('--mask',type=Path,required=True);a.add_argument('--slide',required=True);a.add_argument('--layer',default='whole')
    a.add_argument('--pool',choices=('1x','4x'),default='1x');a.add_argument('--cores',type=int,choices=(1,2,3),default=2)
    a.add_argument('--shape',choices=('circle','strip'),default='circle');a.add_argument('--area-mm2',type=float,default=3.2)
    a.add_argument('--device',choices=('cpu','cuda'),default='cpu');a.add_argument('--output',type=Path,required=True)
    b=q.add_parser('report',help='evaluate pre-locked signed signature score vectors, not a layer selector')
    b.add_argument('--scored',type=Path,required=True);b.add_argument('--scale',type=Path,required=True);b.add_argument('--expected-scale-sha256',required=True)
    b.add_argument('--output',type=Path,required=True)
    z=p.parse_args(argv)
    if z.cmd=='plan':
        ij,m,p=read_mask(z.mask)
        if z.area_mm2==3.2 and z.shape=='circle':
            d=summarize(frozen_plan(ij,m,p,z.slide,z.layer,device=z.device,expanded=z.pool=='4x'),z.pool,z.cores)
        else:
            if z.pool!='1x':raise ValueError('user-defined area/shape is outside the locked nested pool')
            d=operation_plan(ij,m,p,z.slide,z.layer,z.cores,z.area_mm2,z.shape,z.device)
    else:
        if hashlib.sha256(z.scale.read_bytes()).hexdigest()!=z.expected_scale_sha256:raise ValueError('scale hash mismatch')
        u=json.loads(z.scored.read_text(encoding='utf-8-sig'));k=json.loads(z.scale.read_text(encoding='utf-8-sig'))
        if u.get('locked_before_expression') is not True:raise ValueError('post-lock score receipt required')
        args=(u['signed_window'],u['signed_whole'],k['sd'],u['names'],k['ordered_hallmark49'])
        e=loss49(*args);d=dict(loss49=[None if not np.isfinite(float(x)) else float(x) for x in e],oracle49=oracle49(*args,u['candidate_ids']))
        d['stage']='Post-lock assay report; Oracle is not a geometry method'
    with z.output.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
if __name__=='__main__':main()
