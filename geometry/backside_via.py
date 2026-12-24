"""Exact stadium BV footprint and non-grid M1 contact for the 41x40 trial."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from geometry.mom_layout import Layout, build_layout, pad_port_points_mm
from geometry.sir_lowpass import make_draft


def candidate_layout(g, spec, centre, subdivision=1):
    """Fixed, mask-independent basis: contact pieces are fixed; other pieces own pixels."""
    base = build_layout(g, subdivision)
    contact = np.asarray(spec.contact_mm(centre))
    rects, owners = [], []
    for rect, owner in zip(base.rectangles_m*1000, base.owners):
        if (min(rect[1], contact[1]) <= max(rect[0], contact[0])+1e-12
                or min(rect[3], contact[3]) <= max(rect[2], contact[2])+1e-12):
            rects.append(rect); owners.append(owner)
            continue
        xs = sorted(set([rect[0], rect[1]]+[v for v in contact[:2] if rect[0] < v < rect[1]]))
        ys = sorted(set([rect[2], rect[3]]+[v for v in contact[2:] if rect[2] < v < rect[3]]))
        for y0, y1 in zip(ys[:-1], ys[1:]):
            for x0, x1 in zip(xs[:-1], xs[1:]):
                fixed = contact[0] < (x0+x1)/2 < contact[1] and contact[2] < (y0+y1)/2 < contact[3]
                rects.append((x0, x1, y0, y1)); owners.append(-1 if fixed else owner)
    # Reuse the exact union mesher's shared-edge construction on the fixed tiling.
    return _from_rectangles(np.asarray(rects), np.asarray(owners), base.shape, g)


def _from_rectangles(rect, owners, shape, g, *, port_points=None):
    from collections import defaultdict
    faces = defaultdict(lambda: ([], []))
    for i, (x0, x1, y0, y1) in enumerate(rect):
        for axis, lo, hi, a, b in ((0, x0, x1, y0, y1), (1, y0, y1, x0, x1)):
            faces[axis, round(lo, 10)][0].append((a, b, i))
            faces[axis, round(hi, 10)][1].append((a, b, i))
    ends, widths, axes = [], [], []
    for (axis, _), (negative, positive) in faces.items():
        for a, b, i in positive:
            for c, d, j in negative:
                width = min(b, d)-max(a, c)
                if width > 1e-9:
                    ends.append((i, j)); widths.append(width); axes.append(axis)
    ports = []
    for x, y in pad_port_points_mm(g) if port_points is None else port_points:
        ports.append(np.flatnonzero((rect[:, 0]-1e-10 <= x) & (x <= rect[:, 1]+1e-10)
                                    & (rect[:, 2]-1e-10 <= y) & (y <= rect[:, 3]+1e-10)))
    if not all(len(p) for p in ports):
        raise ValueError('Active M1 geometry does not include both ports')
    return Layout(rect*1e-3, owners, np.asarray(ends, int).reshape(-1, 2),
                  np.asarray(widths)*1e-3, np.asarray(axes, int), tuple(ports), shape)


def selected_layout(layout, mask):
    """Independent direct solve on the same fixed pulse basis as the PNGF."""
    on = np.r_[np.asarray(mask, bool).ravel(), True]
    nodes = np.flatnonzero(on[layout.owners])
    mapping = -np.ones(len(layout.owners), int)
    mapping[nodes] = np.arange(len(nodes))
    branches = layout.branches(mask)
    return Layout(layout.rectangles_m[nodes], -np.ones(len(nodes), int),
                  mapping[layout.ends[branches]], layout.widths_m[branches], layout.axes[branches],
                  tuple(mapping[p] for p in layout.port_nodes), layout.shape)


@dataclass(frozen=True)
class Stadium:
    radius_um: float = 15.
    straight_um: float = 30.
    axis: str = 'y'
    contact_x_um: float = 72.
    contact_y_um: float = 102.

    def __post_init__(self):
        values = (self.radius_um, self.straight_um, self.contact_x_um, self.contact_y_um)
        if not all(math.isfinite(v) for v in values) or min(values) <= 0 or self.axis not in ('x', 'y'):
            raise ValueError('Invalid BV dimensions or orientation')
        width, length = 2*self.radius_um, self.straight_um+2*self.radius_um
        hole = (width, length) if self.axis == 'y' else (length, width)
        if self.contact_x_um < hole[0] or self.contact_y_um < hole[1]:
            raise ValueError('M1 contact does not enclose the BV footprint')

    @property
    def area_m2(self):
        return (2*self.radius_um*self.straight_um+math.pi*self.radius_um**2)*1e-12

    @property
    def perimeter_m(self):
        return (2*self.straight_um+2*math.pi*self.radius_um)*1e-6

    def sample_xy_m(self, uv):
        """Map a uniform unit square to uniform stadium area, without rejection."""
        uv = np.asarray(uv, float)
        r, s = self.radius_um*1e-6, self.straight_um*1e-6
        alpha = 2*r*s/self.area_m2
        rectangle = uv[:, 0] < alpha
        x, y = np.empty(len(uv)), np.empty(len(uv))
        x[rectangle] = 2*r*(uv[rectangle, 0]/alpha-.5)
        y[rectangle] = s*(uv[rectangle, 1]-.5)
        v = uv[~rectangle]
        rho, angle = r*np.sqrt((v[:, 0]-alpha)/(1-alpha)), 2*np.pi*v[:, 1]
        x[~rectangle] = rho*np.cos(angle)
        y[~rectangle] = rho*np.sin(angle)+np.where(np.sin(angle) >= 0, s/2, -s/2)
        return np.column_stack((x, y) if self.axis == 'y' else (y, x))

    def contact_mm(self, centre):
        x, y = centre
        return (x-self.contact_x_um/2000, x+self.contact_x_um/2000,
                y-self.contact_y_um/2000, y+self.contact_y_um/2000)

    def outline_mm(self, centre, arc_points=65):
        angle = np.linspace(0, np.pi, arc_points)
        x = self.radius_um*np.r_[np.cos(angle), np.cos(angle+np.pi)]
        y = np.r_[self.straight_um/2+self.radius_um*np.sin(angle),
                  -self.straight_um/2+self.radius_um*np.sin(angle+np.pi)]
        xy = np.column_stack((x, y) if self.axis == 'y' else (y, x))/1000
        return xy+centre


def load_spec(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data['shape'] != 'stadium' or data['extrusion'] != 'constant_cross_section_ADS_via_layer':
        raise ValueError('Only the explicitly declared constant-section stadium is implemented')
    return Stadium(data['semicircle_radius_um'], data['straight_length_um'], data['long_axis'],
                   data['M1_contact_x_um'], data['M1_contact_y_um']), data


def actual_draft(g, spec, gap_cells=1):
    mask, main, info = make_draft(g, gap_cells)
    # Remove the earlier provisional 150um landing, retain the narrow feed stem.
    mask[35:38, 19:22] = False
    mask[32:37, 20] = True
    info.update(status='actual_dimensions_quasistatic_prototype', via_opening=dict(
        shape='stadium', radius_um=spec.radius_um, straight_um=spec.straight_um, axis=spec.axis),
        M1_contact_size_um=[spec.contact_x_um, spec.contact_y_um],
        landing_is_process_verified=False)
    info.pop('proposed_M1_landing_size_um')
    anchor = info['via_anchor']
    centre = np.array([anchor['x_mm'], anchor['y_mm']])
    return mask, main, centre, info


def active_layout(g, mask, contact_mm=None, subdivision=1):
    """Union active pixels and exact contact, partitioning overlaps into rectangles."""
    full = build_layout(g, subdivision)
    owners = full.owners
    keep = (owners == -1) | np.asarray(mask, bool).ravel()[np.maximum(owners, 0)]
    rect = full.rectangles_m[keep]*1000
    if contact_mm is not None:
        pad = np.asarray(contact_mm)
        affected = ((np.minimum(rect[:, 1], pad[1])-np.maximum(rect[:, 0], pad[0]) > 1e-12)
                    & (np.minimum(rect[:, 3], pad[3])-np.maximum(rect[:, 2], pad[2]) > 1e-12))
        local = rect[affected]
        xs = np.unique(np.round(np.r_[pad[:2], local[:, :2].ravel()], 12))
        ys = np.unique(np.round(np.r_[pad[2:], local[:, 2:].ravel()], 12))
        source = np.vstack((local, pad))
        pieces = []
        for y0, y1 in zip(ys[:-1], ys[1:]):
            for x0, x1 in zip(xs[:-1], xs[1:]):
                x, y = (x0+x1)/2, (y0+y1)/2
                if np.any((source[:, 0] < x) & (x < source[:, 1]) & (source[:, 2] < y) & (y < source[:, 3])):
                    pieces.append((x0, x1, y0, y1))
        rect = np.vstack((rect[~affected], np.asarray(pieces).reshape(-1, 4)))
    return _from_rectangles(rect, -np.ones(len(rect), int), mask.shape, g)
