"""Build and load the frequency-separated PNGF for all configured M1 pixels."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from geometry.mom_layout import build_layout, pad_port_points_mm
from geometry.pixel_design import load_geometry, geometry_tag
from simulation.mom_device import ROOT, assemble_terms
from simulation.panel_integrals import conductor_impedance

def table_directory(g=None):
    return ROOT/'output'/f'mom_global_pngf_v2_pad_center_{geometry_tag(g)}'


DEFAULT = table_directory()
VERSION = 'grounded slab Galerkin branch PEEC / slab impedance / v2'
TWO_LAYER_VERSION = 'two-layer grounded dielectric Galerkin branch PEEC / slab impedance / v2'
TERMS = ('elastance', 'inductance', 'resistance')


def formulation_for(g):
    layers = (g.get('substrate') or {}).get('layers') or ()
    return TWO_LAYER_VERSION if len(layers) == 2 else VERSION


def identity(g, layout, subdivision):
    info = dict(geometry=g, subdivision=subdivision, formulation=formulation_for(g))
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode())
    for data in (layout.rectangles_m, layout.owners, layout.ends, layout.widths_m,
                 layout.axes, *layout.port_nodes):
        digest.update(np.ascontiguousarray(data).tobytes())
    return digest.hexdigest()


def build(out, g, subdivision=1, *, workers=1):
    out = Path(out)
    layout = build_layout(g, subdivision)
    if (out / 'manifest.json').exists():
        data = Store(out, g)
        if data.manifest['subdivision'] != subdivision:
            raise ValueError('Existing table has a different subdivision; select another output directory')
        return data.manifest
    start = time.perf_counter()
    terms = assemble_terms(layout, g, np.ones(len(layout.ends), bool), workers=workers)
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in zip(TERMS, terms):
        path = out / (name + '.npy')
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f, arr, allow_pickle=False)
        tmp.replace(path)
    fixed = layout.branches(np.zeros(layout.shape, bool)).sum() + 2
    formulation = formulation_for(g)
    manifest = dict(identity=identity(g, layout, subdivision), formulation=formulation,
                    geometry=g,
                    subdivision=subdivision, columns=layout.shape[1], rows=layout.shape[0],
                    switchable_pixels=int(np.prod(layout.shape)), fixed_branches=int(fixed),
                    candidate_branches=len(layout.ends)+2-int(fixed),
                    reference_ohm=g['feed']['reference_impedance_ohm'],
                    port_location=g['feed'].get('port_location', 'pad_outer_edge'),
                    port_positions_mm=[list(p) for p in pad_port_points_mm(g)],
                    table_bytes=sum((out/(name+'.npy')).stat().st_size for name in TERMS),
                    build_seconds=time.perf_counter()-start,
                    frequency_scope='positive configured-model frequencies; no DC',
                    storage='one shared double-precision set; Schur blocks evaluated at requested frequency',
                    limitation='Quasi-static uniform pulse/strip prototype; one-sided slab impedance. Single-panel isolated pixel has no branch polarization; ADS port calibration not established.')
    tmp = out / 'manifest.tmp'
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    tmp.replace(out / 'manifest.json')
    return manifest


class Store:
    def __init__(self, out, g):
        out = Path(out)
        self.directory = out.resolve()
        self.geometry = g
        self.manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        n = self.manifest['subdivision']
        self.layout = build_layout(g, n)
        if (self.manifest.get('formulation') != formulation_for(g)
                or self.manifest['identity'] != identity(g, self.layout, n)):
            raise ValueError('PNGF table does not match model geometry, material, or implementation')
        self.e, self.l, self.r = (np.load(out/(name+'.npy'), mmap_mode='r', allow_pickle=False)
                                  for name in TERMS)
        size = len(self.layout.ends)
        if (self.e.shape != (size+2, size+2) or self.l.shape != (size, size)
                or self.r.shape != (size+2,)
                or (self.e.dtype, self.l.dtype, self.r.dtype) != (np.complex128, np.float64, np.float64)):
            raise ValueError('PNGF table arrays do not match its manifest')
        self.fixed = np.flatnonzero(np.r_[True, True, self.layout.branches(np.zeros(self.layout.shape, bool))])
        self.variable = np.ones(size+2, bool)
        self.variable[self.fixed] = False
        self.ref = g['feed']['reference_impedance_ohm']

    def resistance_at(self, frequency):
        metal = self.geometry['metal_layer']
        return conductor_impedance(self.r, frequency, metal['conductivity'], metal['thickness']*1e-3)

    def ids(self, mask):
        return np.flatnonzero(np.r_[True, True, self.layout.branches(mask)] & self.variable)

    def port_table(self, frequency_hz):
        return FrequencyTable(self, frequency_hz)


class FrequencyTable:
    """Frequency-specific Schur view of the global table; gathers only requested blocks."""
    def __init__(self, store, frequency):
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError('Expected a positive finite frequency')
        self.store, self.frequency = store, frequency
        self.resistance = store.resistance_at(frequency)
        f = store.fixed
        d = np.flatnonzero(store.variable)
        zff = self.raw(f, f)
        drive = np.zeros((len(f), 2), complex)
        drive[:2] = 2*np.sqrt(store.ref)*np.eye(2)
        zfd = self.raw(f, d)
        x = solve(zff, np.column_stack((drive, zfd)), assume_a='sym')
        self.response = np.zeros((len(f), len(store.r)), complex)
        self.response[:, d] = x[:, 2:]
        self.incident = np.zeros((len(store.r), 2), complex)
        self.incident[d] = -zfd.T @ x[:, :2]
        self.observe = np.sqrt(store.ref) * self.response[:2]
        self.background = np.eye(2) - np.sqrt(store.ref)*x[:2, :2]

    def raw(self, rows, cols):
        rows, cols = np.asarray(rows, int), np.asarray(cols, int)
        jw = 2j*np.pi*self.frequency
        s = self.store
        z = s.e[np.ix_(rows, cols)] / jw
        a, b = np.flatnonzero(rows >= 2), np.flatnonzero(cols >= 2)
        z[np.ix_(a, b)] += jw*s.l[np.ix_(rows[a]-2, cols[b]-2)]
        shared, i, j = np.intersect1d(rows, cols, assume_unique=True, return_indices=True)
        z[i, j] += self.resistance[shared]
        return z

    def block(self, rows, cols):
        return self.raw(rows, cols) - self.raw(rows, self.store.fixed) @ self.response[:, cols]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--subdivision', type=int, choices=[1], default=1)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    geometry = load_geometry(args.geometry) if args.geometry else load_geometry()
    print(json.dumps(build(args.output or table_directory(geometry), geometry, args.subdivision,
                           workers=args.workers), indent=2))
