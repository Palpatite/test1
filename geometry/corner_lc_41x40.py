"""Reserve an upper-left pixel window for a single M1 resonator with one tap."""
from copy import deepcopy

import numpy as np

from geometry.stacked_lc_41x40 import Shape, artwork, clearance, footprint


MODULES = {
    'edge': (Shape(6, 3, 37, 3, 135, bus=3), 'vertical'),
    'eight': (Shape(6, 3, 36, 3, 130, bus=4), 'vertical'),
    'nine': (Shape(6, 3, 44, 3, 112, bus=8), 'vertical'),
    'short': (Shape(5, 4, 53, 3, 132, bus=3), 'vertical'),
    'tiny': (Shape(5, 3, 63, 3, 116, bus=8), 'vertical'),
    'narrow': (Shape(4, 12, 58, 3, 173, bus=7), 'vertical'),
    'four': (Shape(4, 12, 60, 3, 174, bus=7), 'vertical'),
    'side': (Shape(3, 37, 54, 3, 325, bus=18), 'side'),
    'wide': (Shape(3, 37, 54, 3, 296, bus=16), 'side'),
    'horizontal': (Shape(3, 37, 54, 3, 294, bus=16), 'side'),
    'slim78': (Shape(3, 30, 49, 3, 307, bus=21), 'side'),
    'upright91': (Shape(3, 36, 51, 3, 305, bus=18), 'vertical'),
    'short84': (Shape(3, 34, 54, 3, 261, bus=16), 'side'),
    'compact': (Shape(4, 14, 61, 3, 162, bus=12), 'vertical'),
}


def place(g, settings, name):
    shape, mode = MODULES[name]
    parts = artwork(g, settings, shape)
    coil = np.asarray(parts['coil'])
    x, y = coil[-1, 1], coil[-1, 2]
    if mode == 'side':
        # Reflect the IDC so its grounded bus is next to the spiral exit.
        end = x+shape.gap
        lift = y+5-parts['signal'][-1][2]
        for kind in ('signal', 'ground'):
            rect = np.asarray(parts[kind])
            rect[:, :2] = x+end-rect[:, 1::-1]
            rect[:, 2:] += lift
            parts[kind] = rect.tolist()
        tap = parts['signal'][-1]
        parts['leads'] = [(tap[0], tap[1], tap[2]-5, tap[2]), (x, end, y+5, y+5+shape.bus)]
    else:
        xa, xb, _, high = parts['leads'][0]
        parts['leads'][0] = (xa, xb, high-shape.gap, high)
    bounds = footprint(parts)
    pitch = g['pixel_size']*1000
    margin = shape.gap
    # No neighbouring pixels beyond the top and left design boundaries.
    nx = int(np.ceil((bounds['width_um']+margin)/pitch))
    ny = int(np.ceil(bounds['height_um']/pitch))
    r = g['optimization_region']
    left, top = r['x_min']*1000, r['y_max']*1000
    all_rect = np.vstack(list(parts.values()))
    dx = left+min((nx*pitch-bounds['width_um'])/2, nx*pitch-bounds['width_um']-margin)-all_rect[:, 0].min()
    # The 296 um side trial used a half-micron longer input stub.
    extension = 0.5 if mode == 'vertical' or name == 'wide' else 0.
    dy = top-max((ny*pitch-bounds['height_um'])/2-extension, 0)-all_rect[:, 3].max()
    offset = np.array([dx, dx, dy, dy])
    parts = {k: (np.asarray(v)+offset).tolist() for k, v in parts.items()}
    parts['leads'][0][2] = top-ny*pitch
    shifted = deepcopy(settings)
    shifted['centres_mm'] = (np.asarray(settings['centres_mm'])+np.array([dx, dy])/1000).tolist()
    m1 = np.vstack(list(parts.values()))
    gap = clearance(m1)
    if gap < margin-1e-7 or nx > g['columns_x'] or ny > g['rows_y']:
        raise ValueError('Branch exceeds grid or violates spacing')
    tap = parts['leads'][0]
    info = dict(footprint(parts), columns=nx, rows=ny, reserved_pixels=nx*ny, minimum_gap_um=gap,
                slot_um=[left, left+nx*pitch, top-ny*pitch, top],
                input_edge_um=[tap[0], tap[1], tap[2]], placement=mode)
    return shape, parts, shifted, info
