"""Reuse unchanged planar cache entries; directly integrate every new contact branch."""
import numpy as np
from scipy import sparse

from simulation.mom_device import EPS0,MU0
from simulation.panel_integrals import inverse_distance
from simulation.bv_peec import contact_injection
from simulation.multi_bv_pngf import mutual_inductance


def potential_between(first,second,height,eps_r,loss,images=80):
    er=eps_r*(1-1j*loss)
    reflection=(er-1)/(er+1)
    result=np.empty((len(first),len(second)),complex)
    for start in range(0,len(first),128):
        rows=slice(start,start+128)
        block=inverse_distance(first[rows],second).astype(complex)
        coefficient=-(1+reflection)
        for k in range(1,images+1):
            block+=coefficient*inverse_distance(first[rows],second,2*k*height)
            coefficient*=-reflection
            if abs(coefficient)<1e-12:
                break
        result[rows]=block
    return result/(2*np.pi*EPS0*(1+er))


def _keys(layout):
    rect=[tuple(np.round(r,15)) for r in layout.rectangles_m]
    return [(rect[a],rect[b],int(axis),round(float(width),15))
            for (a,b),axis,width in zip(layout.ends,layout.axes,layout.widths_m)]


def assemble_cached(out,layout,g,settings,source,spec):
    """No new approximation: common entries copied, changed entries re-integrated."""
    from pathlib import Path
    out=Path(out)
    old={key:i+2 for i,key in enumerate(_keys(source.layout))}
    mapping=np.array([0,1]+[old.get(key,-1) for key in _keys(layout)])
    common=np.flatnonzero(mapping>=0)
    changed=np.flatnonzero(mapping<0)
    m,k=len(mapping),len(settings['centres_mm'])
    ends=layout.ends
    rows,cols,values=[],[],[]
    for port,panels in enumerate(layout.port_nodes):
        widths=layout.rectangles_m[panels,3]-layout.rectangles_m[panels,2]
        rows.extend(panels);cols.extend([port]*len(panels));values.extend(widths/widths.sum())
    rows.extend(ends.ravel());cols.extend(np.repeat(np.arange(2,m),2));values.extend(np.tile([1.,-1.],len(ends)))
    d=sparse.csc_matrix((values,(rows,cols)),shape=(len(layout.owners),m))
    w=np.column_stack([contact_injection(layout,spec,c) for c in settings['centres_mm']])
    support=np.union1d(d[:,changed].nonzero()[0],np.flatnonzero(np.any(w>0,axis=1)))
    sub=g['substrate'];height=sub['thickness']*1e-3
    p=potential_between(layout.rectangles_m[support],layout.rectangles_m,height,
                        sub['relative_permittivity'],sub['loss_tangent_reference'])
    pd=p@d
    new_e=d[support][:,changed].T@pd
    cross=(w[support].T@pd).T
    via_e=w[support].T@(p@w)
    e=np.lib.format.open_memmap(out/'elastance.tmp',mode='w+',dtype=complex,shape=(m+k,m+k))
    for start in range(0,len(common),64):
        r=common[start:start+64]
        e[np.ix_(r,common)]=source.e[np.ix_(mapping[r],mapping[common])]
    e[changed,:m]=new_e;e[:m,changed]=new_e.T
    e[:m,m:]=cross;e[m:,:m]=cross.T;e[m:,m:]=via_e
    e.flush();e._mmap.close();(out/'elastance.tmp').replace(out/'elastance.npy')
    # Identical finite-width strip formula to assemble_terms for the new branches.
    rect=layout.rectangles_m
    centres=(rect[:,::2]+rect[:,1::2])/2
    a,b=centres[ends].transpose(1,0,2)
    axes=layout.axes
    lengths=(b-a)[np.arange(len(ends)),axes]
    widths=layout.widths_m
    mid=(a+b)/2
    strips=np.empty((len(ends),4));strips[:,::2]=mid;strips[:,1::2]=mid
    strips[np.arange(len(ends)),2*axes]-=lengths/2
    strips[np.arange(len(ends)),2*axes+1]+=lengths/2
    transverse=1-axes
    lo=np.maximum(rect[ends[:,0],2*transverse],rect[ends[:,1],2*transverse])
    strips[np.arange(len(ends)),2*transverse]=lo
    strips[np.arange(len(ends)),2*transverse+1]=lo+widths
    inductance=np.lib.format.open_memmap(out/'inductance.tmp',mode='w+',dtype=float,shape=(m+k-2,m+k-2))
    inductance[:]=0
    shared=common[common>=2]-2
    for start in range(0,len(shared),64):
        r=shared[start:start+64]
        inductance[np.ix_(r,shared)]=source.l[np.ix_(mapping[r+2]-2,mapping[shared+2]-2)]
    new=changed-2
    new_l=MU0/(4*np.pi)*lengths[new,None]*lengths*(axes[new,None]==axes)*(
        inverse_distance(strips[new],strips)-inverse_distance(strips[new],strips,2*height))
    inductance[new,:m-2]=new_l;inductance[:m-2,new]=new_l.T
    for i,a in enumerate(settings['centres_mm']):
        for j in range(i,k):
            value=mutual_inductance(spec,height,a,settings['centres_mm'][j])
            inductance[m-2+i,m-2+j]=inductance[m-2+j,m-2+i]=value
    inductance.flush();inductance._mmap.close();(out/'inductance.tmp').replace(out/'inductance.npy')
    metal=g['metal_layer']
    resistance=np.r_[source.ref,source.ref,
        lengths/(metal['conductivity']*metal['thickness']*1e-3*widths),
        np.full(k,height/(settings['conductivity_S_m']*spec.area_m2))]
    with (out/'resistance.tmp').open('wb') as f:
        np.save(f,resistance,allow_pickle=False)
    (out/'resistance.tmp').replace(out/'resistance.npy')
    return dict(reused_planar_identity=source.manifest['identity'],
                reused_planar_branches=len(common),reintegrated_planar_branches=len(changed),
                coordinate_key_rounding_m=1e-15)
