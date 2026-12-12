"""Re-measure archived trajectories without re-integrating the neural model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from analysis.measurements import measure, TRACE_SIGMA_MS

# The source samples at 1 ms. The lattice basis has an angle of 60 degrees.
HEX_BASIS = np.array([[1, .5], [0, np.sqrt(3)/2]])
IMAGES = np.stack(np.meshgrid([-1,0,1], [-1,0,1]), axis=-1).reshape(-1,2)
PERIOD = 100


def lattice_delta(phase, xy, ratio, geometry):
    """Shortest phase displacement in an orthonormal frame, before dividing by ratio."""
    if geometry not in ('hex','square') or ratio <= 0:
        raise ValueError('Unknown lattice or nonpositive inverse spacing')
    basis = HEX_BASIS if geometry == 'hex' else np.eye(2)
    residual = phase - xy @ np.linalg.inv(basis).T * ratio
    wrapped = (residual + np.pi) % (2*np.pi) - np.pi
    # Component-wise wrapping alone can select a longer image on a hexagonal lattice.
    images = (wrapped[:, None, :] + 2*np.pi*IMAGES) @ basis.T
    return images[np.arange(len(images)), np.argmin(np.sum(images**2, axis=-1),axis=1)]


def polar(v, heading):
    return np.angle((v[...,0]+1j*v[...,1])*np.exp(-1j*heading))


def paired(t, params):
    xy, loc, hd, phase = (t[x] for x in ('xy','decoded','heading','phase'))
    if not (len(xy)==len(loc)==len(hd)==len(phase)) or not all(
        np.isfinite(a).all() for a in (xy,loc,hd,phase)):
        raise ValueError('Invalid trajectory')
    start = len(xy)//2
    xy, loc, hd, phase = (x[start:] for x in (xy,loc,hd,phase))
    rel = loc-xy
    shortest = lattice_delta(phase,xy,params['ratio'],params['geometry'])
    error = np.linalg.norm(shortest/params['ratio']-rel, axis=1)
    projection = np.sum(rel*np.column_stack([np.cos(hd),np.sin(hd)]),axis=1)
    filtered = gaussian_filter1d(projection, TRACE_SIGMA_MS)
    peaks = find_peaks(filtered)[0]
    # Keep every positive forward peak. Use the strongest one within each
    # complete analysis window. Record empty and ambiguous windows separately.
    count = len(xy)//PERIOD
    peaks = peaks[(projection[peaks]>0) & (peaks<count*PERIOD)]
    multiplicity = np.bincount(peaks//PERIOD,minlength=count)
    tip = np.array([p[np.argmax(filtered[p])] for i in np.flatnonzero(multiplicity)
                    for p in [peaks[peaks//PERIOD==i]]],dtype=int)
    initial = tip//PERIOD*PERIOD
    delta = loc[tip]-loc[initial]
    valid = np.linalg.norm(delta,axis=1)>0
    animal = polar(rel[tip],hd[tip])
    origin = polar(delta,hd[tip])
    def mean_angle(x):
        return np.degrees(abs(x[valid])).mean() if valid.any() else None
    # Never bridge a missing cycle when counting side changes.
    adjacent = (np.diff(initial)==PERIOD)&valid[1:]&valid[:-1]
    winding = np.unwrap(np.arctan2(rel[:,1],rel[:,0]))
    changes = np.diff(winding)
    return dict(windows=count, empty=int(sum(multiplicity==0)), multiple=int(sum(multiplicity>1)),
                paired=int(valid.sum()), animal_deg=mean_angle(animal), start_deg=mean_angle(origin),
                adjacent=int(adjacent.sum()), switches=int(sum(adjacent & (animal[1:]*animal[:-1]<0))),
                physical_span=np.ptp(np.linalg.norm(rel,axis=1)),
                lattice_span=np.ptp(np.linalg.norm(shortest,axis=1)),
                decode_max_error=error.max(), mean_radius=np.linalg.norm(rel,axis=1).mean(),
                min_radius=np.linalg.norm(rel,axis=1).min(),
                net_turns=changes.sum()/(2*np.pi), absolute_turns=abs(changes).sum()/(2*np.pi))


def analyze(root, out):
    rows=[]
    for meta in sorted(root.glob('*_seed*/summary.json')):
        if meta.parent.name=='steady-exploration_seed0':
            continue
        info=json.loads(meta.read_text())
        path=meta.with_name('traces.npz')
        with np.load(path) as trace:
            result=paired(trace,info['parameters'])
        rows.append(dict(protocol=info['protocol'], seed=info['seed'],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            spacing=1/info['parameters']['ratio'], speed=info['parameters']['speed'],
            **result, **measure(meta.parent)))
    if not rows:
        raise ValueError('No simulation records')
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    analyze(args.root,args.out)
