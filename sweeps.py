"""Run the population protocols and retain per-cycle measurements plus source traces."""
import argparse
import csv
import tempfile
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
from simulation import Condition, run

BASE=Condition()
# The released speed study uses mbar_gc=10, A=3 at baseline, and a linear input slope of 1.
SPEED=replace(BASE,gc_adaptation=10.,gc_input_base=2.,gc_input_slope=1.,theta_gc=.5)


def protocols():
    yield 'straight',BASE
    for path in ['random','turn','v','u','circle','accelerate','decelerate']:
        yield path,replace(BASE,path=path)
    for rate in [-180,-90,-45,0,45,90,180]:
        yield f'turn-rate-{rate}',replace(BASE,path='turn',turn_rate=rate)
    for i,speed in enumerate(np.linspace(.3,1.5,10)):
        yield f'speed-{i}',replace(SPEED,speed=float(speed))
    for i,spacing in enumerate(np.arange(.3,1.51,.1)):
        yield f'spacing-{i}',replace(BASE,ratio=1/spacing,gc_adaptation=15,speed=.5,geometry='hex')
    for key in ['hd_adaptation','gc_adaptation']:
        for i,m in enumerate(np.linspace(7,18,13)):
            yield f'{key}-{i}',replace(BASE,**{key:float(m)})
    yield 'adaptation-off',replace(BASE,gc_adaptation=0,hd_adaptation=0)
    for name,strength in [('smooth',7),('strong',20)]:
        yield name,replace(BASE,theta_hd=0,theta_gc=0,gc_adaptation=strength,
                           speed=.01,gc_input_base=1.,gc_input_slope=0)
    for key in ['hd_adaptation','gc_adaptation','theta_hd','theta_gc','speed',
                'phase_offset','hd_connection_noise','gc_connection_noise']:
        # S7 does not specify an absolute synaptic-noise SD in Table S1.
        # Explicit reconstruction convention: 1% of the peak kernel weight.
        ref={'hd_connection_noise':.01*.8/(2*np.pi*.4**2),
             'gc_connection_noise':.01*.005/(np.sqrt(2*np.pi)*.8)}.get(key,getattr(BASE,key))
        for i,factor in enumerate(np.linspace(.1,2,11)):
            yield f'sensitivity-{key}-{i}',replace(BASE,**{key:float(ref*factor)})


def cycles(data):
    rows=[]
    for start in range(2000,len(data['xy'])-99,100):
        s=slice(start,start+100)
        xy=data['xy'][s]
        angle=data['heading'][s][0]
        forward=np.array([np.cos(angle),np.sin(angle)])
        left=np.array([-forward[1],forward[0]])
        loc=data['decoded'][s]
        hd_i=np.argmax(data['hd_rates'][s].max(axis=1))
        hd=data['internal_hd'][start+hd_i]-data['heading'][start+hd_i]
        delta=loc-loc[0]
        tip=np.argmax(delta@forward)
        displacement=delta[tip]
        gc=np.arctan2(displacement@left,displacement@forward)
        rate=data['gc_peak'][s]
        rel=np.linalg.norm(loc-xy,axis=1)
        outward=np.gradient(rel)>0
        phase=np.unwrap(data['phase'][s],axis=0)
        rows.append([start,np.degrees(np.angle(np.exp(1j*hd))),np.degrees(gc),
                     np.linalg.norm(displacement),np.linalg.norm(phase[tip]-phase[0]),
                     np.mean(rate[outward]) if outward.any() else np.nan,
                     np.mean(rate[~outward]) if not outward.all() else np.nan])
    return np.asarray(rows)


def metrics(rows):
    hd,gc=rows[:,1:3].T
    d=np.angle(np.exp(1j*np.diff(np.deg2rad(gc))))
    denom=2*np.maximum(abs(d[:-1]),abs(d[1:]))
    scores=np.divide(abs(np.diff(d)),denom,out=np.full_like(denom,np.nan),where=denom>0)
    return dict(hd_deg=float(abs(hd).mean()),gc_deg=float(abs(gc).mean()),
                gc_variance=float(abs(gc).var()),reach=float(rows[:,3].mean()),
                phase_reach=float(rows[:,4].mean()),same_side=float(np.mean(hd*gc>0)),
                alternation=float(np.nanmean(scores)),outward_rate=float(np.nanmean(rows[:,5])),
                inward_rate=float(np.nanmean(rows[:,6])))


def reproduce(name, condition, seed, directory):
    directory.parent.mkdir(parents=True,exist_ok=True)
    if (directory/'summary.json').is_file():
        return
    with tempfile.TemporaryDirectory(prefix='.run-',dir=directory.parent) as temporary:
        work=Path(temporary)/'complete'
        work.mkdir()
        export(name,condition,seed,work)
        try:
            work.rename(directory)
        except OSError:
            if not (directory/'summary.json').is_file():
                raise


def export(name,condition,seed,directory):
    data=run(condition,seed=seed)
    np.savez_compressed(directory/'traces.npz',**data)
    rows=cycles(data)
    np.savetxt(directory/'cycles.csv',rows,delimiter=',',comments='',
               header='start_ms,hd_deg,gc_deg,length,phase_length,outward_rate,inward_rate')
    record=dict(protocol=name,seed=seed,parameters=asdict(condition),metrics=metrics(rows))
    (directory/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol',choices=['list','all',*dict(protocols())])
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    for name,condition in protocols():
        if args.protocol=='list':
            print(name)
        elif args.protocol in ['all',name]:
            reproduce(name,condition,args.seed,args.out/f'{name}_seed{args.seed}')
