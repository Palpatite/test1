"""Compact, sub-pixel M1 interdigital capacitors for the fixed-BV 41x40 trial."""
import numpy as np

from geometry.backside_via import _from_rectangles, active_layout
from geometry.grounded_lc_41x40 import VIA, spiral_shunt, through_control


def tile(x0, x1, y0, y1, limit, *, across=None):
    xs = np.linspace(x0, x1, int(np.ceil(round((x1-x0)/limit, 10)))+1)
    ys = np.linspace(y0, y1, int(np.ceil(round((y1-y0)/(across or limit), 10)))+1)
    return [(a, b, c, d) for a, b in zip(xs[:-1], xs[1:]) for c, d in zip(ys[:-1], ys[1:])]


def capacitor(g, outer, fingers, width_um, gap_um, overlap_um, fine=1):
    """Return separate electrode tiles plus the access rail on the signal side."""
    w, gap, overlap = np.array((width_um, gap_um, overlap_um))*1e-3
    r, pixel = g['optimization_region'], g['pixel_size']
    bus = .020
    limit = .050/fine
    x0 = r['x_min']+19*pixel
    y = r['y_min']+(VIA[0]-outer+.5)*pixel
    height = fingers*w+(fingers-1)*gap
    bottom, top = y-height/2, y+height/2
    right = x0+bus+2*gap+overlap
    if right+bus >= r['x_max']-3*pixel or bottom <= r['y_min']+9*pixel:
        raise ValueError('Compact IDC does not fit in the reserved region')
    electrodes = ([], [])
    for i in range(fingers):
        y0 = bottom+i*(w+gap)
        for j, x in enumerate((x0, right)):
            electrodes[j].extend(tile(x, x+bus, y0, y0+w, limit))
            if i+1 < fingers:
                electrodes[j].extend(tile(x, x+bus, y0+w, y0+w+gap, limit))
        a, b = (x0+bus, right-gap) if i % 2 == 0 else (x0+bus+gap, right)
        electrodes[i % 2].extend(tile(a, b, y0, y0+w, limit, across=w/fine))
    rail = tile(right, right+bus, r['y_min']+9*pixel, bottom, limit)
    return electrodes, rail, (x0, right+bus, bottom, top)


def coil_mask(outer, turns):
    control = through_control()
    mask, _ = spiral_shunt(control, 1, 8, 1, 35, outer=outer, left_bus=18, turns=turns)
    coil = mask & ~control
    coil[:, 19:] = False
    coil[:, 18] = False
    coil[VIA[0]-outer, 18] = True
    coil[30:33, 7:10] |= control[30:33, 7:10]
    return coil


def trial_layout(g, mask, contact, electrodes=(), rail=(), *, isolated=False, fine=1):
    base = active_layout(g, mask if isolated else mask | through_control(), contact, fine)
    rect = base.rectangles_m*1e3
    bounds = g['optimization_region']
    if isolated:
        x = rect[:, :2].mean(axis=1)
        rect = rect[(bounds['x_min'] <= x) & (x <= bounds['x_max'])]
    stack = np.vstack([rect, *electrodes, rail]) if rail else rect
    points = None
    if isolated:
        # Two identical port columns satisfy the layout interface. The solver
        # uses only the first column, as a single-ended port against the PEC.
        first = rail[0]
        terminal = ((first[0]+first[1])/2, (first[2]+first[3])/2)
        points = (terminal, terminal)
    return _from_rectangles(stack, np.full(len(stack), -1), mask.shape, g, port_points=points)
