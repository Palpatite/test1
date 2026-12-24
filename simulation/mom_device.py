"""Independent planar quasi-static MoM/PEEC prototype on the test1 geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import solve

from geometry.mom_layout import build_layout
from geometry.pixel_design import load_geometry, initial_grid, geometry_tag, baseline_directory
from simulation.panel_integrals import inverse_distance, ConductorResistance, conductor_impedance
ROOT = Path(__file__).resolve().parent.parent
EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi


def potential(rectangles, height, eps_r, loss, images=80, *, sources=None, workers=1):
    """Galerkin area averages of the grounded dielectric image series."""
    if sources is None:
        sources = rectangles
    er = eps_r * (1 - 1j * loss)
    refl = (er - 1) / (er + 1)
    result = np.empty((len(rectangles), len(sources)), complex)
    if workers > 1 and sources is rectangles:
        from concurrent.futures import ThreadPoolExecutor
        def fill(start):
            stop = min(start+128, len(rectangles))
            part = potential(rectangles[start:stop], height, eps_r, loss, images,
                             sources=sources[start:])
            result[start:stop,start:] = part
            result[stop:,start:stop] = part[:,stop-start:].T
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill, range(0,len(rectangles),128)))
        return result
    for start in range(0, len(rectangles), 128):
        sl = slice(start, start+128)
        block = inverse_distance(rectangles[sl], sources).astype(complex)
        coeff = -(1 + refl)
        for k in range(1, images + 1):
            block += coeff*inverse_distance(rectangles[sl], sources, 2*k*height)
            coeff *= -refl
            if abs(coeff) < 1e-12:
                break
        result[sl] = block
    return result / (2 * np.pi * EPS0 * (1 + er))


def assemble_terms(layout, g, allowed_branches, *, return_panel_terms=False, workers=1):
    """Assemble frequency-independent terms for the quasi-static impedance."""
    allowed_branches = np.asarray(allowed_branches, dtype=bool)
    if allowed_branches.shape != (len(layout.ends),):
        raise ValueError('Invalid branch mask')
    ends = layout.ends[allowed_branches]
    nodes = np.unique(np.r_[ends.ravel(), *layout.port_nodes])
    rect = layout.rectangles_m[nodes]
    size = len(ends) + 2
    rows, cols, values = [], [], []
    for port, pad in enumerate(layout.port_nodes):
        pr = layout.rectangles_m[pad]
        w = pr[:, 3] - pr[:, 2]
        rows.extend(np.searchsorted(nodes, pad))
        cols.extend([port] * len(pad))
        values.extend(w / w.sum())
    local_ends = np.searchsorted(nodes, ends)
    rows.extend(local_ends.ravel())
    cols.extend(np.repeat(np.arange(2, size), 2))
    values.extend(np.tile([1., -1.], len(ends)))
    d = sparse.csc_matrix((values, (rows, cols)), shape=(len(nodes), size))
    sub, metal = g['substrate'], g['metal_layer']
    h = sub['thickness'] * 1e-3
    p = potential(rect, h, sub['relative_permittivity'], sub['loss_tangent_reference'], workers=workers)
    elastance = (d.T @ (d.T @ p).T).T
    if not return_panel_terms:
        del p

    # Uniform finite-width current strips and their PEC images, without softening.
    axes = layout.axes[allowed_branches]
    width = layout.widths_m[allowed_branches]
    strips, lengths = current_strips(rect, local_ends, axes, width)
    inductance = np.empty((len(ends), len(ends)))
    for start in range(0, len(ends), 256):
        sl = slice(start, start+256)
        inductance[sl] = (MU0 / (4 * np.pi) * lengths[sl, None] * lengths
                          * (axes[sl, None] == axes)
                          * (inverse_distance(strips[sl], strips)
                             - inverse_distance(strips[sl], strips, 2*h)))
    ref = g['feed']['reference_impedance_ohm']
    resistance = ConductorResistance(
        np.r_[ref, ref, lengths / (metal['conductivity'] * metal['thickness'] * 1e-3 * width)],
        metal['conductivity'], metal['thickness']*1e-3)
    terms = (elastance, inductance, resistance)
    return (terms, p, d, nodes) if return_panel_terms else terms


def current_strips(rect, ends, axes, width):
    """Current support and directed length for each adjacent panel pair."""
    centres = (rect[:, ::2] + rect[:, 1::2]) / 2
    a, b = centres[ends].transpose(1, 0, 2)
    ids = np.arange(len(ends))
    lengths = (b - a)[ids, axes]
    mid = (a + b) / 2
    strips = np.repeat(mid, 2, axis=1)
    strips[ids, 2*axes] -= lengths/2
    strips[ids, 2*axes+1] += lengths/2
    transverse = 1-axes
    lo = np.maximum(rect[ends[:, 0], 2*transverse], rect[ends[:, 1], 2*transverse])
    strips[ids, 2*transverse] = lo
    strips[ids, 2*transverse+1] = lo+width
    return strips, lengths


def impedance_at(terms, frequency):
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('This formulation requires positive finite frequency')
    elastance, inductance, resistance = terms
    jw = 2j * np.pi * frequency
    z = elastance / jw
    z[2:, 2:] += jw * inductance
    if isinstance(resistance, ConductorResistance):
        resistance = conductor_impedance(resistance, frequency, resistance.conductivity, resistance.thickness)
    z.flat[::len(z)+1] += resistance
    return z


def assemble(layout, g, frequency, allowed_branches):
    """Return reciprocal branch impedance with reference terminations first."""
    return impedance_at(assemble_terms(layout, g, allowed_branches), frequency)


def precompute(z, always, reference):
    """Eliminate fixed branches, keeping one reusable table for the allowed domain."""
    f, d = np.flatnonzero(always), np.flatnonzero(~np.asarray(always))
    drive = np.zeros((len(f), 2), complex)
    drive[:2] = 2 * np.sqrt(reference) * np.eye(2)
    block = z[np.ix_(f, d)]
    fixed = solve(z[np.ix_(f, f)], np.column_stack((block, drive)), assume_a='sym')
    return dict(coupling=z[np.ix_(d, d)] - block.T @ fixed[:, :len(d)],
                incident=-block.T @ fixed[:, len(d):],
                observe=np.sqrt(reference) * fixed[:2, :len(d)],
                background=np.eye(2) - np.sqrt(reference) * fixed[:2, len(d):])


def evaluate(table, active):
    active = np.flatnonzero(active)
    if not len(active):
        return table['background'].copy()
    i = solve(table['coupling'][np.ix_(active, active)], table['incident'][active],
              assume_a='sym')
    return table['background'] + table['observe'][:, active] @ i


def evaluate_saved(path, fingerprint, layout, mask):
    """Evaluate a mask using a table whose expected identity comes from its manifest."""
    selected = layout.branches(mask)
    with np.load(path, allow_pickle=False) as data:
        identity = str(data['identity'])
        if (str(data['fingerprint']) != fingerprint
                or hashlib.sha256(identity.encode()).hexdigest() != fingerprint):
            raise ValueError('PNGF model or frequency identity mismatch')
        if (not np.array_equal(data['branch_ends'], layout.ends)
                or not np.array_equal(data['rectangles_m'], layout.rectangles_m)):
            raise ValueError('PNGF layout discretization mismatch')
        scope = json.loads(identity)
        mask = np.asarray(mask, bool)
        if (np.any(np.asarray(scope['fixed_pixels'], bool) & ~mask)
                or np.any(mask & ~np.asarray(scope['allowed_pixels'], bool))):
            raise ValueError('Pixel pattern outside this local PNGF table')
        active = np.r_[True, True, selected[data['kept_branch_ids']]]
        return evaluate(data, active[~data['fixed_branches']])


def direct(z, active, reference):
    ids = np.flatnonzero(active)
    rhs = np.zeros((len(ids), 2), complex)
    rhs[:2] = 2 * np.sqrt(reference) * np.eye(2)
    current = solve(z[np.ix_(ids, ids)], rhs, assume_a='gen')
    return np.eye(2) - np.sqrt(reference) * current[:2]


def run(output, grid_path, subdivision=1, narrow=False):
    g = load_geometry()
    layout = build_layout(g, subdivision)
    mask = np.asarray(initial_grid(g) if narrow else json.loads(grid_path.read_text(encoding='utf-8'))['grid'])
    layout.branches(mask)  # Validate input before creating the local candidate region.
    # Exercise additions and removals around the middle of the line.
    y, x = np.array(layout.shape) // 2
    switchable = [(y, x), (y - 1 if narrow else np.flatnonzero(mask[:, x])[0], x)]
    fixed = mask.copy()
    allowed = mask.copy()
    for cell in switchable:
        fixed[cell], allowed[cell] = 0, 1
    keep = layout.branches(allowed)
    fixed_branches = np.r_[True, True, layout.branches(fixed)[keep]]
    ref = g['feed']['reference_impedance_ohm']
    output.mkdir(parents=True, exist_ok=True)
    scope = dict(geometry=g, subdivision=subdivision, fixed_pixels=fixed.tolist(),
                 allowed_pixels=allowed.tolist(), port=g['feed'].get('port_location', 'pad_outer_edge'),
                 formulation='test1 Galerkin planar branch PEEC v2')
    results = []
    for freq in (0.5e9, 5.8e9, 8e9, 12e9, 20e9):
        z = assemble(layout, g, freq, keep)
        table = precompute(z, fixed_branches, ref)
        meta = json.dumps(dict(scope, frequency_hz=freq), sort_keys=True)
        fingerprint = hashlib.sha256(meta.encode()).hexdigest()
        name = f'pngf_{freq / 1e9:g}ghz.npz'
        np.savez_compressed(output / name, **table, identity=meta, fingerprint=fingerprint,
                            kept_branch_ids=np.flatnonzero(keep), fixed_branches=fixed_branches,
                            rectangles_m=layout.rectangles_m, branch_ends=layout.ends)
        errors, sv, reciprocity = [], [], []
        for n in range(4):
            pattern = fixed.copy()
            for j, cell in enumerate(switchable):
                pattern[cell] = (n >> j) & 1
            active = np.r_[True, True, layout.branches(pattern)[keep]]
            s = evaluate(table, active[~fixed_branches])
            errors.append(float(np.max(np.abs(s - direct(z, active, ref)))))
            sv.append(float(np.linalg.norm(s, ord=2)))
            reciprocity.append(float(abs(s[0, 1] - s[1, 0])))
        baseline = evaluate(table, np.r_[True, True, layout.branches(mask)[keep]][~fixed_branches])
        reloaded = evaluate_saved(output / name, fingerprint, layout, mask)
        results.append(dict(frequency_hz=freq, data=name, fingerprint=fingerprint,
                            max_direct_error=max(errors), max_singular_value=max(sv),
                            max_reciprocity_error=max(reciprocity),
                            baseline_reload_error=float(np.max(np.abs(baseline - reloaded))),
                            baseline_s_real=baseline.real.tolist(), baseline_s_imag=baseline.imag.tolist()))
    summary = dict(layout_columns=layout.shape[1], layout_rows=layout.shape[0],
                   baseline_pixels=int(mask.sum()), full_layout_panels=len(layout.owners),
                   full_layout_metal_branches=len(layout.ends), assembled_branches=int(keep.sum())+2,
                   switchable_pixels_row_col=[[int(v) for v in ij] for ij in switchable],
                   candidate_branches=int((~fixed_branches).sum()), subdivision=subdivision,
                   patterns_per_frequency=4, results=results,
                   limitation='Local patch table only. Approximate quasi-static PEEC; no calibrated ADS ports or mesh accuracy claim.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / f'mom_device_pad_center_{geometry_tag()}')
    parser.add_argument('--grid', type=Path, default=baseline_directory()/'grid.json')
    parser.add_argument('--subdivision', type=int, default=1)
    parser.add_argument('--narrow', action='store_true', help='Use the generated 1-pixel-wide straight control.')
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.grid, args.subdivision, args.narrow), indent=2))
