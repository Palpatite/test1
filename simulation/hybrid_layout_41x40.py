"""Combine f19c47cd with the two fixed 4 GHz M1/BV resonators, not the test line."""
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.backside_via import Stadium, _from_rectangles, selected_layout
from geometry.pixel_design import ROOT, load_geometry
from geometry.stacked_lc_41x40 import clearance
from simulation.corner_lc_pair_41x40 import mirror
from simulation.corner_lc_twoport_41x40 import build
from simulation.multi_bv_pngf import candidate_layout

PAIR = ROOT/'output/corner_balance_41x40_20261212/pair_upright91_700'
BEST = ROOT/'optimization_results_41x40_BV/2026-12-03_21-40-05/7.125-8.4GHz带通/NSGAII_精修_实算4000_预算4000/随机初始版图_006_2个BV__f19c47cd/最优版图及S参数/best.npz'


if not BEST.exists():
    BEST = next((ROOT/'optimization_results').glob('*/*/2026-12-03_21-40-05/*/*f19c47cd/*/best.npz'), BEST)


def load_inputs():
    manifest = json.loads((BEST.parents[1]/'manifest.json').read_text(encoding='utf-8'))
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    if manifest['geometry'] != g or manifest['run_id'] != '20261203-214005-f19c47cd':
        raise ValueError('Unexpected source run or geometry')
    with np.load(BEST) as d:
        mask, freq, response = d['mask'].astype(bool), d['frequencies_ghz'], d['scattering']
    reserved = np.load(PAIR/'reserved_mask.npy').astype(bool)
    if reserved.sum() != 182 or (mask & reserved).sum() != 70:
        raise ValueError('Unexpected occupied corner cells')
    wired = mask & ~reserved
    wired[20:28, [0, -1]] = True
    return g, manifest['model_settings'], mask, wired, freq, response


def connected(layout, body_count, spec, centres):
    graph = coo_matrix((np.ones(len(layout.ends)), layout.ends.T), shape=(len(layout.owners),)*2)
    _, group = connected_components(graph, directed=False)
    port, = set(group[np.concatenate(layout.port_nodes)])
    r = layout.rectangles_m*1000
    nets = []
    for centre in centres:
        x0, x1, y0, y1 = spec.contact_mm(centre)
        pad = ((r[:, 0] >= x0-1e-9) & (r[:, 1] <= x1+1e-9)
               & (r[:, 2] >= y0-1e-9) & (r[:, 3] <= y1+1e-9))
        net, = set(group[pad])
        nets.append(net)
    if len({port, *nets[:2]}) != 3 or any(v != port for v in nets[2:]):
        raise ValueError('Broken branch or short from IDC to a new ground')
    # Exactly three components among the resonator panels: signal and two isolated coils.
    if set(group[body_count:]) != {port, *nets[:2]}:
        raise ValueError('Disconnected finger, missing tap, or ground short')
    for side in np.array_split(group[body_count:], 2):
        if port not in side:
            raise ValueError('A tap does not connect to the signal')


def hybrid(g, original, wired, fine=2):
    base = selected_layout(candidate_layout(g, Stadium(**original['via_dimensions']),
                                            original['centres_mm']), wired)
    body = np.round(base.rectangles_m*1e6, 8)
    lc, draw, settings, info = build(g, 'upright91', fine)
    for key in ('conductivity_S_m', 'via_dimensions'):
        if settings[key] != original[key]:
            raise ValueError('BV model mismatch')
    x, y = settings['centres_mm'][0]
    centres = [[x, y], [14-x, y]] + original['centres_mm']
    settings.update(centres_mm=centres, via_count=4)
    # The lower lead in the test coupon is replaced by the union of full edge pixels.
    cut = info['input_edge_um'][2]
    left = lc.rectangles_m[lc.rectangles_m[:, 2]*1e6 >= cut-1e-7]*1e6
    detail = np.vstack([left, mirror(left, 14000.)])
    polygons = draw[draw[:, 2] >= cut-1e-7]
    m1 = np.vstack([polygons, mirror(polygons, 14000.)])
    saved = np.loadtxt(PAIR/'M1_rectangles_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
    np.testing.assert_allclose(m1, saved[saved[:, 2] >= cut-1e-7], atol=1e-7)
    # Remove only landing extensions outside the historical mask for the two-via variant.
    mid = (body[:, ::2]+body[:, 1::2])/2
    col = np.floor((mid[:, 0]-6000)/50).astype(int)
    row = np.floor((mid[:, 1]+1025)/50).astype(int)
    in_grid = (col >= 0) & (col < 40) & (row >= 0) & (row < 41)
    keep = np.ones(len(body), bool)
    keep[in_grid] = wired[row[in_grid], col[in_grid]]
    spec = Stadium(**settings['via_dimensions'])
    cases = {}
    for name, active, count in [('four_bv', np.ones(len(body), bool), 4), ('two_bv', keep, 2)]:
        metal = np.vstack([body[active], m1])
        gap = clearance(metal)
        if gap < 3-1e-6:
            raise ValueError(f'Minimum spacing {gap} um')
        rect = np.vstack([body[active], detail])
        np.testing.assert_allclose(np.prod(rect[:, 1::2]-rect[:, ::2], axis=1).sum(),
                                   np.prod(metal[:, 1::2]-metal[:, ::2], axis=1).sum())
        layout = _from_rectangles(rect/1000, np.full(len(rect), -1), wired.shape, g)
        connected(layout, active.sum(), spec, centres[:count])
        cases[name] = layout, metal, dict(settings, centres_mm=centres[:count], via_count=count)
    full = cases['four_bv'][0]
    on = np.r_[keep, np.ones(len(detail), bool)]
    retained = on[full.ends].all(axis=1)
    # Check correspondence of the retained current basis to the second geometry.
    filtered = (on.cumsum()-1)[full.ends[retained]]
    reduced = cases['two_bv'][0]
    np.testing.assert_array_equal(np.sort(filtered[:, 0]*len(on)+filtered[:, 1]),
                                  np.sort(reduced.ends[:, 0]*len(on)+reduced.ends[:, 1]))
    return cases, np.r_[np.flatnonzero(~retained)+2, len(full.ends)+4, len(full.ends)+5]
