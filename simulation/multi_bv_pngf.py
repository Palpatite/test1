"""Position-specific 1/2/4-BV PEEC cache, including mutual BV electrostatic/L terms.

This extends the existing quasi-static prototype, not a 3D or ADS solver.
The original single-BV cache format and running processes are untouched.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve
from scipy.stats import qmc

from geometry.backside_via import Stadium, _from_rectangles
from geometry.mom_layout import build_layout
from geometry.pixel_design import ROOT, geometry_tag
from simulation.bv_peec import contact_injection, external_inductance, via_impedance
from simulation.mom_device import MU0, assemble_terms, impedance_at
from simulation.mom_global_pngf import FrequencyTable
from simulation.panel_integrals import conductor_impedance

VERSION = 'test1 position-specific multi-BV quasi-static PEEC v1'
FEATURES = ('backside_via','non_grid_M1_contact','positioned_bv_layout')


def settings_from_seed(data, evidence):
    source = data['model_settings']
    if source['kind'] != 'positioned_stadium_bv_seed':
        raise ValueError('Expected a positioned BV seed')
    spec = Stadium(**source['via_dimensions'])
    vias = source['vias']
    if len(vias) not in (1,2,4) or source['via_count'] != len(vias):
        raise ValueError('Invalid BV count')
    centres = [v['centre_mm'] for v in vias]
    region = data['geometry']['optimization_region']
    for point in centres:
        x0,x1,y0,y1 = spec.contact_mm(point)
        if not (region['x_min']<=x0<x1<=region['x_max'] and region['y_min']<=y0<y1<=region['y_max']):
            raise ValueError('BV contact outside design region')
    for i,a in enumerate(centres):
        for b in centres[i+1:]:
            if abs(a[0]-b[0])<spec.contact_x_um/1000 and abs(a[1]-b[1])<spec.contact_y_um/1000:
                raise ValueError('Overlapping BV contacts are not supported')
    g = data['geometry']
    if evidence['separate_wall_plating_enabled'] or not np.isclose(
            evidence['substrate_thickness_um'],g['substrate']['thickness']*1000):
        raise ValueError('PDK BV geometry/material unsupported')
    return dict(kind='positioned_stadium_bv',via_dimensions=source['via_dimensions'],
                centres_mm=centres,via_count=len(centres),features=list(FEATURES),
                conductivity_S_m=evidence['conductivity_S_m'],pdk_source_files=evidence['source_files'],
                formulation=VERSION,ground_policy='allow_signal_ground',ads_validated=False,
                extrusion='constant_cross_section_ADS_via_layer')


def candidate_layout(g,spec,centres,subdivision=1):
    """Mask-independent contact partitions with fixed metal ownership."""
    layout = build_layout(g,subdivision)
    rectangles,owners = layout.rectangles_m*1000,layout.owners
    for centre in centres:
        contact = spec.contact_mm(centre)
        new_rect,new_owners = [],[]
        for rect,owner in zip(rectangles,owners):
            if (min(rect[1],contact[1])<=max(rect[0],contact[0])+1e-12 or
                    min(rect[3],contact[3])<=max(rect[2],contact[2])+1e-12):
                new_rect.append(rect);new_owners.append(owner)
                continue
            xs = sorted(set([rect[0],rect[1]]+[x for x in contact[:2] if rect[0]<x<rect[1]]))
            ys = sorted(set([rect[2],rect[3]]+[y for y in contact[2:] if rect[2]<y<rect[3]]))
            for y0,y1 in zip(ys[:-1],ys[1:]):
                for x0,x1 in zip(xs[:-1],xs[1:]):
                    fixed = contact[0]<(x0+x1)/2<contact[1] and contact[2]<(y0+y1)/2<contact[3]
                    new_rect.append((x0,x1,y0,y1));new_owners.append(-1 if fixed else owner)
        rectangles,owners = np.asarray(new_rect),np.asarray(new_owners)
    return _from_rectangles(rectangles,owners,layout.shape,g)


def mutual_inductance(spec,height,first_mm,second_mm,power=16):
    """Vertical prism-pair kernel with the same normal-current PEC image as self L."""
    if np.array_equal(first_mm,second_mm):
        return external_inductance(spec,height,power)
    uv = qmc.Sobol(4,scramble=True,seed=20261201).random_base2(power)
    a,b = spec.sample_xy_m(uv[:,:2]),spec.sample_xy_m(uv[:,2:])
    rho = np.linalg.norm(a-b+(np.asarray(first_mm)-second_mm)*1e-3,axis=1)
    h2 = 2*height
    # Rationalized expression avoids cancellation for far separated BVs.
    kernel = h2*np.arcsinh(h2/rho)-h2*h2/(np.sqrt(h2*h2+rho*rho)+rho)
    return float(MU0/(4*np.pi)*kernel.mean())


class MultiBVNetwork:
    def __init__(self,layout,g,settings,quadrature_power=16,*,workers=1):
        self.layout,self.geometry,self.settings = layout,g,settings
        self.spec = Stadium(**settings['via_dimensions'])
        self.centres = settings['centres_mm']
        self.height = g['substrate']['thickness']*1e-3
        self.base,p,incidence,nodes = assemble_terms(layout,g,np.ones(len(layout.ends),bool),return_panel_terms=True,workers=workers)
        injection = np.column_stack([contact_injection(layout,self.spec,c,quadrature_power) for c in self.centres])
        unused = np.setdiff1d(np.arange(len(layout.owners)),nodes)
        if np.any(injection[unused]>0):
            raise ValueError('BV electrode requires planar current basis')
        weights = injection[nodes]
        pw = p@weights
        self.cross = incidence.T@pw
        self.via_e = weights.T@pw
        count = len(self.centres)
        self.via_l = np.empty((count,count))
        for i,a in enumerate(self.centres):
            for j in range(i,count):
                self.via_l[i,j] = self.via_l[j,i] = mutual_inductance(self.spec,self.height,a,self.centres[j],quadrature_power)

    def impedance(self,frequency):
        base = impedance_at(self.base,frequency)
        n,k = len(base),len(self.centres)
        jw = 2j*np.pi*frequency
        z = np.empty((n+k,n+k),complex)
        z[:n,:n] = base
        z[:n,n:] = self.cross/jw
        z[n:,:n] = self.cross.T/jw
        z[n:,n:] = self.via_e/jw+jw*self.via_l
        z[np.arange(n,n+k),np.arange(n,n+k)] += via_impedance(self.spec,self.height,self.settings['conductivity_S_m'],frequency)
        return z

    def solve(self,frequency):
        z = self.impedance(frequency)
        ref = self.geometry['feed']['reference_impedance_ohm']
        rhs = np.zeros((len(z),2),complex)
        rhs[:2] = 2*np.sqrt(ref)*np.eye(2)
        currents = solve(z,rhs,assume_a='sym')
        return np.eye(2)-np.sqrt(ref)*currents[:2]


def fingerprint(g,settings,subdivision=1):
    return hashlib.sha256(json.dumps(dict(geometry=g,settings=settings,subdivision=subdivision,
                                        version=VERSION),sort_keys=True).encode()).hexdigest()


def table_directory(g,settings):
    return ROOT/'output'/f'multi_bv_pngf_{geometry_tag(g)}_{len(settings["centres_mm"])}bv_{fingerprint(g,settings)[:12]}'


def build(out,g,settings,*,reuse_planar=True,force=False):
    out = Path(out)
    if force:
        if (out/'verification.json').is_file():
            raise ValueError('Refusing to overwrite a verified BV cache')
        (out/'manifest.json').unlink(missing_ok=True)
    if (out/'manifest.json').is_file():
        with MultiBVStore(out,g,settings) as store:
            return store.manifest
    started = time.monotonic()
    spec = Stadium(**settings['via_dimensions'])
    layout = candidate_layout(g,spec,settings['centres_mm'])
    from simulation.mom_global_pngf import Store,table_directory as planar_directory
    source=None
    if reuse_planar and (planar_directory(g)/'manifest.json').is_file():
        try:
            source=Store(planar_directory(g),g)
        except ValueError:
            source=None
    if source is not None:
        from simulation.bv_cached_assembly import assemble_cached
        out.mkdir(parents=True,exist_ok=True)
        try:
            reuse=assemble_cached(out,layout,g,settings,source,spec)
        finally:
            for name in ('e','l','r'):
                getattr(source,name)._mmap.close()
        return save_manifest(out,g,settings,started,reuse)
    network = MultiBVNetwork(layout,g,settings)
    e,l,r = network.base
    n,k = len(e),len(settings['centres_mm'])
    out.mkdir(parents=True,exist_ok=True)
    # Memmaps avoid keeping two complete augmented matrices in RAM.
    for name,shape,dtype in (('elastance',(n+k,n+k),complex),('inductance',(n+k-2,n+k-2),float)):
        value = np.lib.format.open_memmap(out/(name+'.tmp'),mode='w+',dtype=dtype,shape=shape)
        value[:] = 0
        if name=='elastance':
            value[:n,:n]=e;value[:n,n:]=network.cross;value[n:,:n]=network.cross.T;value[n:,n:]=network.via_e
        else:
            value[:n-2,:n-2]=l;value[n-2:,n-2:]=network.via_l
        value.flush();value._mmap.close()
        (out/(name+'.tmp')).replace(out/(name+'.npy'))
    resistance = np.r_[np.asarray(r),np.full(k,network.height/(settings['conductivity_S_m']*spec.area_m2))]
    with (out/'resistance.tmp').open('wb') as f:
        np.save(f,resistance,allow_pickle=False)
    (out/'resistance.tmp').replace(out/'resistance.npy')
    return save_manifest(out,g,settings,started,{})


def save_manifest(out,g,settings,started,reuse):
    manifest = dict(identity=fingerprint(g,settings),formulation=VERSION,geometry=g,
        model_settings=settings,subdivision=1,via_count=len(settings['centres_mm']),full_area=True,frequency_independent_terms=True,
        includes_via_mutual_elastance=True,includes_via_mutual_inductance=True,
        candidate_pixels=g['rows_y']*g['columns_x'],build_seconds=time.monotonic()-started,
        table_bytes=sum((out/(name+'.npy')).stat().st_size for name in ('elastance','inductance','resistance')),
        limitation='Quasi-static prototype; sidewall charge/current crowding and ADS calibration remain unvalidated')
    manifest.update(reuse)
    tmp = out/'manifest.tmp'
    tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(out/'manifest.json')
    return manifest


class MultiBVStore:
    def __init__(self,out,g,settings):
        out = Path(out)
        self.manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['identity']!=fingerprint(g,settings) or self.manifest['formulation']!=VERSION:
            raise ValueError('Multi-BV cache fingerprint mismatch')
        self.geometry,self.settings = g,settings
        self.spec = Stadium(**settings['via_dimensions'])
        self.layout = candidate_layout(g,self.spec,settings['centres_mm'])
        self.count = len(settings['centres_mm'])
        self.e,self.l,self.r = (np.load(out/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                                for name in ('elastance','inductance','resistance'))
        n = len(self.layout.ends)+2+self.count
        if self.e.shape!=(n,n) or self.l.shape!=(n-2,n-2) or self.r.shape!=(n,):
            self.close()
            raise ValueError('Invalid multi-BV cache matrix shapes')
        self.fixed = np.flatnonzero(np.r_[True,True,self.layout.branches(np.zeros(self.layout.shape,bool)),np.ones(self.count,bool)])
        self.variable = np.ones(n,bool);self.variable[self.fixed]=False
        self.ref = g['feed']['reference_impedance_ohm']
        self.checkpoint_geometry = dict(g,model_features=list(FEATURES),model_settings=settings)

    def resistance_at(self,frequency):
        metal = self.geometry['metal_layer']
        planar = conductor_impedance(self.r[:-self.count],frequency,metal['conductivity'],metal['thickness']*1e-3)
        via = via_impedance(self.spec,self.geometry['substrate']['thickness']*1e-3,self.settings['conductivity_S_m'],frequency)
        return np.r_[planar,np.full(self.count,via)]

    def ids(self,mask):
        return np.flatnonzero(np.r_[True,True,self.layout.branches(mask),np.ones(self.count,bool)] & self.variable)

    def port_table(self,frequency):
        return FrequencyTable(self,frequency)

    def close(self):
        for name in ('e','l','r'):
            value = getattr(self,name,None)
            if value is not None and getattr(value,'_mmap',None) is not None:
                value._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
