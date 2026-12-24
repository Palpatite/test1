"""Rectangular panels and shared-edge current branches for the planar MoM model."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def pad_port_points_mm(g):
    r, f = g['optimization_region'], g['feed']
    location = f.get('port_location', 'pad_outer_edge')
    if location not in ('pad_center', 'pad_outer_edge'):
        raise ValueError(f'Unknown port placement: {location}')
    reach = f['length'] + f['pad_size']*(.5 if location == 'pad_center' else 1.)
    return ((r['x_min']-reach, 0.), (r['x_max']+reach, 0.))


@dataclass(frozen=True)
class Layout:
    rectangles_m: np.ndarray
    owners: np.ndarray
    ends: np.ndarray
    widths_m: np.ndarray
    axes: np.ndarray
    port_nodes: tuple
    shape: tuple

    def branches(self, mask):
        mask = np.asarray(mask)
        if mask.shape != self.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError('Expected a binary row-by-column pixel mask')
        on = np.r_[mask.ravel().astype(bool), True]
        return np.all(on[self.owners[self.ends]], axis=1)


def build_layout(g, subdivision=1):
    if subdivision < 1 or int(subdivision) != subdivision:
        raise ValueError('subdivision must be a positive integer')
    r, f = g['optimization_region'], g['feed']
    nx, ny = g['columns_x'], g['rows_y']
    pitch, length, width, pad = (g['pixel_size'], f['length'],
                                  f['width_nominal'], f['pad_size'])
    if length < 0 or min(width, pitch) <= 0 or pad < width:
        raise ValueError('Expected nonnegative feed length, positive widths, and pad at least as wide as feed')
    rectangles, owners, ports = [], [], [[], []]
    points = pad_port_points_mm(g)
    centered = f.get('port_location') == 'pad_center'

    def tile(xs, ys, owner, port=None):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            for x0, x1 in zip(xs[:-1], xs[1:]):
                if port is not None:
                    if centered:
                        px, py = points[port]
                        hit = x0-1e-10 <= px <= x1+1e-10 and y0-1e-10 <= py <= y1+1e-10
                    else:
                        hit = x0 == xs[0] if port == 0 else x1 == xs[-1]
                    if hit:
                        ports[port].append(len(rectangles))
                rectangles.append((x0, x1, y0, y1))
                owners.append(owner)

    n = int(subdivision)
    for iy in range(ny):
        y = r['y_min'] + iy * pitch
        for ix in range(nx):
            x = r['x_min'] + ix * pitch
            tile(np.linspace(x, x + pitch, n + 1), np.linspace(y, y + pitch, n + 1),
                 iy * nx + ix)
    ys = np.linspace(-width / 2, width / 2, n + 1)
    pad_ys = np.unique(np.r_[-pad / 2, ys, pad / 2])
    x0, x1 = r['x_min'], r['x_max']
    for side, (a, b) in enumerate(((x0 - length, x0), (x1, x1 + length))):
        if length > 0:
            tile(np.linspace(a, b, n + 1), ys, -1)
        c = a - pad if side == 0 else b
        tile(np.linspace(c, c + pad, n + 1), pad_ys, -1, side)

    # Match collinear opposite faces by positive overlap; a corner is not a contact.
    faces = defaultdict(lambda: ([], []))
    for i, (x0, x1, y0, y1) in enumerate(rectangles):
        for axis, a, b, low, high in ((0, x0, x1, y0, y1), (1, y0, y1, x0, x1)):
            faces[axis, round(a, 10)][0].append((low, high, i))
            faces[axis, round(b, 10)][1].append((low, high, i))
    ends, widths, axes = [], [], []
    for (axis, _), (negative, positive) in faces.items():
        for a, b, i in positive:
            for c, d, j in negative:
                shared = min(b, d) - max(a, c)
                if shared > 1e-9:
                    ends.append((i, j))
                    widths.append(shared)
                    axes.append(axis)
    return Layout(np.asarray(rectangles) * 1e-3, np.asarray(owners),
                  np.asarray(ends, dtype=int).reshape(-1, 2), np.asarray(widths) * 1e-3,
                  np.asarray(axes, dtype=int), tuple(np.array(p) for p in ports), (ny, nx))
