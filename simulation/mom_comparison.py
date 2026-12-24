"""Generate random or symmetric stepped M1 layouts and compute direct MoM sweeps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from geometry.mom_layout import build_layout, pad_port_points_mm
from geometry.pixel_design import export, load_geometry, geometry_tag
from simulation.mom_device import ROOT, assemble_terms, impedance_at
from simulation.plot_mom_comparison import plot_layout, plot_sweep


def random_mask(g, seed):
    rng = np.random.default_rng(seed)
    ny, nx = g['rows_y'], g['columns_x']
    if nx < 30 or ny < 35:
        raise ValueError('The random layout recipe needs at least 30 columns and 35 rows')
    mid = ny // 2
    knots = np.linspace(3, nx-4, 8).round().astype(int)
    y = np.r_[mid, mid + rng.integers(-11, 12, len(knots)-2), mid]
    route = np.rint(np.interp(np.arange(nx), knots, y)).astype(int)
    mask = np.zeros((ny, nx), dtype=int)
    for x, y in enumerate(route):
        prev = route[max(0, x-1)]
        mask[min(y, prev):max(y, prev)+1, x] = 1
    for x in rng.choice(np.arange(5, nx-7), size=7, replace=False):
        dy = rng.choice((-1, 1)) * rng.integers(3, 8)
        width = rng.integers(2, 5)
        anchor = route[x]
        mask[min(anchor, anchor+dy):max(anchor, anchor+dy)+1, x:x+width] = 1
    return mask


def drawing_rectangles(g, mask):
    r, f, p = g['optimization_region'], g['feed'], g['pixel_size']
    x0, x1, y0 = r['x_min'], r['x_max'], r['y_min']
    fl, fw, pad = f['length'], f['width_nominal'], f['pad_size']
    rects = [('pad', x0-fl-pad, x0-fl, -pad/2, pad/2),
             ('feed', x0-fl, x0, -fw/2, fw/2),
             ('feed', x1, x1+fl, -fw/2, fw/2),
             ('pad', x1+fl, x1+fl+pad, -pad/2, pad/2)]
    rects = [rect for rect in rects if rect[2] > rect[1] and rect[4] > rect[3]]
    for y, row in enumerate(mask):
        transitions = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        rects.extend(('pixels', x0+a*p, x0+b*p, y0+y*p, y0+(y+1)*p)
                     for a, b in transitions.reshape(-1, 2))
    return rects


def stepped_case(g):
    """Five symmetric, centered rectangular sections; width in whole pixels."""
    nx, ny, p = g['columns_x'], g['rows_y'], g['pixel_size']
    if (nx, ny) != (50, 51):
        raise ValueError('The symmetric stepped comparison case uses a 50 × 51 grid')
    r = g['optimization_region']
    mask = np.zeros((ny, nx), dtype=int)
    sections = []
    for a, b, width in ((0, 8, 1), (8, 16, 5), (16, 34, 1), (34, 42, 5), (42, 50, 1)):
        row = (ny - width) // 2
        mask[row:row+width, a:b] = 1
        y = width * p / 2
        sections.append(('pixels', r['x_min']+a*p, r['x_min']+b*p, -y, y))
    return mask, drawing_rectangles(g, mask)[:4] + sections


def sweep(g, mask, ghz, subdivision):
    layout = build_layout(g, subdivision)
    terms = assemble_terms(layout, g, layout.branches(mask))
    ref = g['feed']['reference_impedance_ohm']
    drive = np.zeros((len(terms[2]), 2), complex)
    drive[:2] = 2*np.sqrt(ref)*np.eye(2)
    result = []
    for f in ghz:
        z = impedance_at(terms, f*1e9)
        current = solve(z, drive, assume_a='sym')
        result.append(np.eye(2) - np.sqrt(ref)*current[:2])
    return np.asarray(result), len(drive)


def write_sweep(out, ghz, s, ref, basename, port_location=None):
    with (out/f'{basename}.s2p').open('w', encoding='ascii') as f:
        if port_location:
            f.write(f'! Port placement: {port_location}\n')
        f.write(f'# GHz S RI R {ref:g}\n')
        for freq, sample in zip(ghz, s):
            values = [v for z in sample.ravel(order='F') for v in (z.real, z.imag)]
            f.write(f'{freq:.8g} ' + ' '.join(f'{v:.12e}' for v in values) + '\n')


def run(out, seed, regular=False):
    g = load_geometry()
    if regular:
        mask, rectangles = stepped_case(g)
        title, basename = 'Symmetric stepped M1 layout', 'stepped_mom'
    else:
        mask = random_mask(g, seed)
        rectangles = drawing_rectangles(g, mask)
        title, basename = 'Random M1 layout', 'random_mom'
    ghz = np.unique(np.round(np.r_[np.linspace(.1, 20, 101), 5.8, 8, 12], 8))
    check_ghz = np.array([5.8, 8., 12., 20.])
    s, branches = sweep(g, mask, ghz, 2)
    check, refined_branches = sweep(g, mask, check_ghz, 3)
    step = s[np.searchsorted(ghz, check_ghz)]
    sv = np.linalg.svd(s, compute_uv=False)
    db = lambda z: 20*np.log10(np.maximum(abs(z), 1e-12))
    out.mkdir(parents=True, exist_ok=True)
    export(g, mask.tolist(), out)
    with (out/'ads_rectangles_mm.csv').open('w', newline='', encoding='ascii') as f:
        writer = csv.writer(f)
        writer.writerow(['type', 'xmin_mm', 'xmax_mm', 'ymin_mm', 'ymax_mm'])
        writer.writerows([name, *(f'{v:.5f}' for v in coords)] for name, *coords in rectangles)
    ref = g['feed']['reference_impedance_ohm']
    write_sweep(out, ghz, s, ref, basename, g['feed'].get('port_location'))
    plot_layout(g, mask, rectangles, title, None if regular else seed, out)
    plot_sweep(ghz, s, check_ghz, check, title, out)
    summary = dict(
        case=title, seed=None if regular else seed,
        dimensions_columns_rows=list(mask.shape[::-1]), metal_pixels=int(mask.sum()),
        geometry=g, layout_rectangles=len(rectangles), solve_points=len(ghz), dc_solved=False,
        subdivision=2, solve_branches=branches, check_subdivision=3, check_branches=refined_branches,
        max_singular_value=float(sv.max()), max_reciprocity_error=float(abs(s[:, 1, 0]-s[:, 0, 1]).max()),
        port_positions_mm=[list(p) for p in pad_port_points_mm(g)],
        checks=[dict(frequency_ghz=float(f), s11_db=float(db(a[0, 0])),
                     s21_db=float(db(a[1, 0])), s21_refined_db=float(db(b[1, 0])),
                     s21_phase_deg=float(np.angle(a[1, 0], deg=True)),
                     s21_phase_delta_deg=float(np.angle(b[1, 0]/a[1, 0], deg=True)),
                     max_complex_s_delta=float(abs(a-b).max()))
                for f, a, b in zip(check_ghz, step, check)],
        model='Direct quasi-static planar MoM/PEEC; grounded SiC slab; finite M1 sheet resistance.',
        port=g['feed'].get('port_location', 'pad_outer_edge'),
        limitation='No ADS port calibration, full-wave retardation or DC result; not an optimized layout.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261117)
    parser.add_argument('--regular', action='store_true', help='Use the five-section symmetric case.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/'output'/(
        ('stepped_mom_pad_center' if args.regular else f'random_mom_pad_center_{args.seed}') + f'_{geometry_tag()}')
    print(json.dumps(run(output, args.seed, args.regular), indent=2))
