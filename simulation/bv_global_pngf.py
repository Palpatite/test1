"""Full-area fixed-BV PNGF; signal-to-ground conduction is explicitly permitted."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from geometry.pixel_design import ROOT, geometry_tag
from geometry.backside_via import Stadium, candidate_layout
from simulation.bv_peec import BVNetwork, VERSION as BV_VERSION, via_impedance
from simulation.mom_global_pngf import FrequencyTable
from simulation.panel_integrals import conductor_impedance

VERSION = BV_VERSION+' / fixed-basis full-area shunt BV / v1'
FEATURES = ('backside_via', 'non_grid_M1_contact')


def model_settings(g, via):
    row, col = via['anchor_row'], via['anchor_column']
    r, p = g['optimization_region'], g['pixel_size']
    return dict(kind='fixed_stadium_bv', via=via, centre_mm=[r['x_min']+(col+.5)*p, r['y_min']+(row+.5)*p],
                conductivity_S_m=4.1e7, ground_policy='allow_signal_ground', features=list(FEATURES),
                approximation=BV_VERSION, ads_validated=False)


def spec_from(settings):
    v = settings['via']
    return Stadium(v['semicircle_radius_um'], v['straight_length_um'], v['long_axis'],
                   v['M1_contact_x_um'], v['M1_contact_y_um'])


def fingerprint(g, settings, subdivision):
    return hashlib.sha256(json.dumps(dict(g=g, model=settings, subdivision=subdivision,
                                         version=VERSION), sort_keys=True).encode()).hexdigest()


def table_directory(g, settings):
    return ROOT/'output'/f'bv_global_pngf_{geometry_tag(g)}_{fingerprint(g, settings, 1)[:12]}'


def build(out, g, settings, subdivision=1):
    out = Path(out)
    if (out/'manifest.json').is_file():
        with BVStore(out,g,settings) as store:
            return store.manifest
    if settings['ground_policy'] != 'allow_signal_ground':
        raise ValueError('This table is specifically for the explicitly enabled shunt-BV experiment')
    start = time.monotonic()
    spec = spec_from(settings)
    layout = candidate_layout(g, spec, settings['centre_mm'], subdivision)
    print('Building fixed-basis full-area BV PEEC terms', flush=True)
    network = BVNetwork(layout, g, spec, settings['centre_mm'], settings['conductivity_S_m'],
                        allow_signal_ground=True)
    e, l, r = network.base
    size = len(e)
    augmented = np.empty((size+1, size+1), complex)
    augmented[:size, :size] = e
    augmented[:size, size] = augmented[size, :size] = network.cross
    augmented[size, size] = network.self_e
    inductance = np.zeros((len(l)+1, len(l)+1))
    inductance[:-1, :-1] = l
    inductance[-1, -1] = network.external_l
    resistance = np.r_[np.asarray(r), network.height/(settings['conductivity_S_m']*spec.area_m2)]
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (('elastance', augmented), ('inductance', inductance), ('resistance', resistance)):
        tmp = out/(name+'.tmp')
        with tmp.open('wb') as f:
            np.save(f, value, allow_pickle=False)
        tmp.replace(out/(name+'.npy'))
    manifest = dict(identity=fingerprint(g, settings, subdivision), formulation=VERSION,
                    geometry=g, model_settings=settings, subdivision=subdivision,
                    build_seconds=time.monotonic()-start,
                    table_bytes=sum((out/(n+'.npy')).stat().st_size for n in ('elastance','inductance','resistance')),
                    fixed_BV_location=True, candidate_region='all configured pixels except fully fixed contact',
                    limitation='Quasi-static BV engineering prototype; no ADS/full-3D validation; finite BV R/L.')
    tmp = out/'manifest.tmp'
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(out/'manifest.json')
    return manifest


class BVStore:
    def close(self):
        for name in ('e','l','r'):
            value=getattr(self,name,None)
            if value is not None and getattr(value,'_mmap',None) is not None:
                value._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()

    def __init__(self, out, g, settings):
        out = Path(out)
        self.manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        n = self.manifest['subdivision']
        if self.manifest['formulation'] != VERSION or self.manifest['identity'] != fingerprint(g, settings, n):
            raise ValueError('BV PNGF geometry/material/contact/model fingerprint mismatch')
        self.geometry, self.settings, self.spec = g, settings, spec_from(settings)
        self.layout = candidate_layout(g, self.spec, settings['centre_mm'], n)
        self.e, self.l, self.r = (np.load(out/(name+'.npy'), mmap_mode='r', allow_pickle=False)
                                  for name in ('elastance','inductance','resistance'))
        size = len(self.layout.ends)+3
        if self.e.shape != (size,size) or self.l.shape != (size-2,size-2) or self.r.shape != (size,):
            raise ValueError('BV table arrays do not match the declared basis')
        self.fixed = np.flatnonzero(np.r_[True, True, self.layout.branches(np.zeros(self.layout.shape,bool)), True])
        self.variable = np.ones(size,bool)
        self.variable[self.fixed] = False
        self.ref = g['feed']['reference_impedance_ohm']
        self.checkpoint_geometry = dict(g, model_features=list(FEATURES), model_settings=settings)

    def resistance_at(self, frequency):
        metal = self.geometry['metal_layer']
        planar = conductor_impedance(self.r[:-1], frequency, metal['conductivity'], metal['thickness']*1e-3)
        return np.r_[planar, via_impedance(self.spec, self.geometry['substrate']['thickness']*1e-3,
                                         self.settings['conductivity_S_m'], frequency)]

    def ids(self, mask):
        return np.flatnonzero(np.r_[True, True, self.layout.branches(mask), True] & self.variable)

    def port_table(self, frequency):
        return FrequencyTable(self, frequency)
