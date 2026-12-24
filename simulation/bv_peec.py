"""Finite-conductivity stadium-via branch coupled to planar quasi-static PEEC.

This is an explicit nonideal engineering prototype, not a full 3D field solver.
The column is prismatic. Its external partial inductance is a deterministic
area-pair quadrature of the vertical volume kernel and its same-direction PEC
image. Skin impedance uses a perimeter-matched coth approximation; sidewall
charge and local 3D current crowding are not separately resolved.
"""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc

from simulation.mom_device import MU0, assemble_terms, impedance_at, potential, precompute, evaluate

VERSION = 'stadium-BV nonideal branch + grounded-slab planar PEEC / prototype v1'


@lru_cache(maxsize=32)
def external_inductance(spec, height_m, power=16):
    if height_m <= 0 or not 8 <= power <= 22:
        raise ValueError('Invalid BV height or quadrature power')
    uv = qmc.Sobol(4, scramble=True, seed=20261201).random_base2(power)
    a, b = spec.sample_xy_m(uv[:, :2]), spec.sample_xy_m(uv[:, 2:])
    rho = np.linalg.norm(a-b, axis=1)
    if np.any(rho == 0):
        raise ValueError('Degenerate quadrature points')
    # Self and normal-current PEC image integrated analytically over both z's.
    h2 = 2*height_m
    kernel = h2*np.arcsinh(h2/rho)-np.sqrt(h2*h2+rho*rho)+rho
    return float(MU0/(4*np.pi)*kernel.mean())


def via_impedance(spec, height_m, conductivity, frequency_hz):
    if height_m <= 0 or conductivity <= 0 or frequency_hz <= 0:
        raise ValueError('Positive height, conductivity and frequency required')
    rdc = height_m/(conductivity*spec.area_m2)
    depth = spec.area_m2/spec.perimeter_m
    u = depth*np.sqrt(2j*np.pi*frequency_hz*MU0*conductivity)
    return complex(rdc*u/np.tanh(u))


def contact_injection(layout, spec, centre_mm, power=16):
    uv = qmc.Sobol(2, scramble=True, seed=20261202).random_base2(power)
    points = spec.sample_xy_m(uv)+np.asarray(centre_mm)*1e-3
    weights, hits = np.zeros(len(layout.rectangles_m)), np.zeros(len(points), int)
    for i, (x0, x1, y0, y1) in enumerate(layout.rectangles_m):
        on = ((points[:, 0] >= x0) & (points[:, 0] < x1)
              & (points[:, 1] >= y0) & (points[:, 1] < y1))
        weights[i] = on.mean()
        hits += on
    if not np.all(hits == 1):
        raise ValueError('BV footprint is not covered exactly once by the M1 union mesh')
    return weights


def signal_ground_connected(layout, injection):
    ends = layout.ends
    adjacency = sparse.coo_matrix((np.ones(2*len(ends)),
        (np.r_[ends[:, 0], ends[:, 1]], np.r_[ends[:, 1], ends[:, 0]])),
        shape=(len(injection), len(injection))).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    signal = set(labels[np.concatenate(layout.port_nodes)])
    return bool(signal & set(labels[injection > 0]))


def assert_no_signal_ground_short(layout, injection):
    if signal_ground_connected(layout, injection):
        raise ValueError('Exact M1 contact creates a DC signal-to-BV short')


class BVNetwork:
    def __init__(self, layout, g, spec, centre_mm, conductivity, *, quadrature_power=16,
                 allow_signal_ground=False):
        self.layout, self.g, self.spec = layout, g, spec
        self.height = g['substrate']['thickness']*1e-3
        self.conductivity = conductivity
        self.injection = contact_injection(layout, spec, centre_mm, quadrature_power)
        self.signal_ground_connected = signal_ground_connected(layout, self.injection)
        if not allow_signal_ground:
            assert_no_signal_ground_short(layout, self.injection)
        self.base = assemble_terms(layout, g, np.ones(len(layout.ends), bool))
        nodes = np.unique(np.r_[layout.ends.ravel(), *layout.port_nodes])
        if np.any(self.injection[np.setdiff1d(np.arange(len(self.injection)), nodes)] > 0):
            raise ValueError('BV electrode requires additional planar current basis functions')
        d = np.zeros((len(nodes), len(layout.ends)+2))
        for port, panel in enumerate(layout.port_nodes):
            rects = layout.rectangles_m[panel]
            widths = rects[:, 3]-rects[:, 2]
            d[np.searchsorted(nodes, panel), port] = widths/widths.sum()
        for branch, (a, b) in enumerate(layout.ends, 2):
            d[np.searchsorted(nodes, a), branch] = 1
            d[np.searchsorted(nodes, b), branch] = -1
        sub = g['substrate']
        p = potential(layout.rectangles_m[nodes], self.height, sub['relative_permittivity'],
                      sub['loss_tangent_reference'])
        w = self.injection[nodes]
        self.cross = d.T @ (p @ w)
        self.self_e = w @ p @ w
        self.external_l = external_inductance(spec, self.height, quadrature_power)

    def impedance(self, frequency_hz):
        base = impedance_at(self.base, frequency_hz)
        n = len(base)
        z = np.empty((n+1, n+1), complex)
        z[:n, :n] = base
        jw = 2j*np.pi*frequency_hz
        z[:n, n] = z[n, :n] = self.cross/jw
        z[n, n] = self.self_e/jw+jw*self.external_l+via_impedance(
            self.spec, self.height, self.conductivity, frequency_hz)
        return z

    def solve(self, frequency_hz, bv_present=True, *, check_schur=False):
        z = self.impedance(frequency_hz)
        if not bv_present:
            z = z[:-1, :-1]
        ref = self.g['feed']['reference_impedance_ohm']
        drive = np.zeros((len(z), 2), complex)
        drive[:2] = 2*np.sqrt(ref)*np.eye(2)
        current = solve(z, drive, assume_a='sym')
        scattering = np.eye(2)-np.sqrt(ref)*current[:2]
        error = None
        if check_schur:
            fixed = np.zeros(len(z), bool)
            fixed[:2] = True
            if bv_present:
                fixed[-1] = True
            table = precompute(z, fixed, ref)
            schur = evaluate(table, np.ones(np.count_nonzero(~fixed), bool))
            error = float(abs(scattering-schur).max())
        return scattering, error
