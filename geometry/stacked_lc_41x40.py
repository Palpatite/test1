"""Single-layer spiral above a horizontal IDC and a straight through line."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.backside_via import Stadium, _from_rectangles
from geometry.compact_idc_41x40 import tile
from geometry.mom_layout import build_layout


@dataclass(frozen=True)
class Shape:
    turns: int
    trace: int
    fingers: int
    width: int
    overlap: int
    gap: int = 3
    bus: int = 18
    main: int = 100


def artwork(g, settings, shape):
    """Return disjoint M1 rectangles in μm, grouped by functionality."""
    via = Stadium(**settings['via_dimensions'])
    centre, = settings['centres_mm']
    cy = round(centre[1]*1000, 8)
    w, gap = shape.trace, shape.gap
    if gap < 3 or min(w, shape.width, shape.bus, shape.overlap) < 3:
        raise ValueError('Expected positive widths and at least 3 um clearance')
    x0, x1, y0, y1 = np.round(np.asarray(via.contact_mm(centre))*1000, 8)
    coil = [(x0, x1, y0, y1)]
    start_x, start_y = x1, cy-w/2
    for turn in range(shape.turns):
        delta = gap+turn*(gap+w)
        left, right = x0-delta-w, x1+delta+w
        bottom, top = y0-delta-w, y1+delta+w
        coil.extend(((start_x, right, start_y, start_y+w),
                     (right-w, right, start_y+w, top-w),
                     (left, right, top-w, top),
                     (left, left+w, bottom+w, top-w)))
        start_x, start_y = left, bottom
    bus = shape.bus
    coil.append((left, right, bottom, bottom+w))
    end = right-bus
    height = shape.fingers*(shape.width+gap)-gap
    high = bottom-gap
    low = high-height
    first = end-shape.overlap-2*gap-bus
    if first < 1000*g['optimization_region']['x_min'] or low < shape.main/2+gap:
        raise ValueError('Capacitor exceeds the available space')
    fingers = [[], []]
    for i in range(shape.fingers):
        a = low+i*(shape.width+gap)
        xa, xb = (first+bus, end-gap) if i % 2 == 0 else (first+bus+gap, end)
        fingers[i % 2].append((xa, xb, a, a+shape.width))
    fingers[0].append((first, first+bus, low, high))
    fingers[1].append((end, right, low, high))
    leads = [(first, first+bus, shape.main/2, low), (end, right, high, bottom)]
    return dict(coil=coil, signal=fingers[0], ground=fingers[1], leads=leads)


def footprint(parts):
    rect = np.vstack(list(parts.values()))
    w = float(rect[:, 1].max()-rect[:, 0].min())
    h = float(rect[:, 3].max()-rect[:, 2].min())
    return dict(width_um=w, height_um=h, area_mm2=w*h/1e6)


def clearance(rect):
    """Measure air slots in the rectangle union, including same-net notches."""
    r = np.round(np.asarray(rect), 6)
    minimum = np.inf
    for axis in (0, 2):
        edges = np.unique(r[:, axis:axis+2])
        for a, b in zip(edges, edges[1:]):
            cut = r[(r[:, axis] < b) & (r[:, axis+1] > a), 2-axis:4-axis]
            if len(cut) < 2:
                continue
            ordered = cut[cut[:, 0].argsort()]
            slots = ordered[1:, 0]-ordered[:-1, 1]
            if np.any(slots < -1e-7):
                raise ValueError('Overlapping M1 tiles')
            minimum = min(minimum, slots[slots > 1e-7].min(initial=np.inf))
    # Also check diagonally separated corners of distinct routing rectangles.
    dx = np.maximum(r[:, None, 0]-r[:, 1], r[:, 0]-r[:, None, 1])
    dy = np.maximum(r[:, None, 2]-r[:, 3], r[:, 2]-r[:, None, 3])
    corners = (dx > 0) & (dy > 0)
    return float(min(minimum, np.hypot(dx[corners], dy[corners]).min(initial=np.inf)))


def mesh(g, settings, shape, *, isolated, fine=1, parts=None):
    if parts is None:
        parts = artwork(g, settings, shape)
    limit = 50/fine
    tap = parts['leads'][0]
    panels = []
    for kind, rects in parts.items():
        for i, bounds in enumerate(rects):
            x0, x1, y0, y1 = bounds
            across = None
            if kind in ('signal', 'ground') and i < len(rects)-1:
                across = shape.width/fine
            if kind == 'coil' and i and fine > 1:
                across = min((y1-y0)/fine, limit) if x1-x0 >= y1-y0 else limit
                step_x = min((x1-x0)/fine, limit) if x1-x0 < y1-y0 else limit
            else:
                step_x = limit
            panels.extend(tile(*bounds, step_x, across=across))
    points = None
    if isolated:
        # oneport() removes the second drive column of the two-port assembler.
        terminal = ((tap[0]+tap[1])/2000, (tap[2]+.01)/1000)
        points = (terminal, terminal)
    else:
        base = build_layout(g, fine)
        feeds = base.rectangles_m[base.owners == -1]*1e6
        panels.extend(feeds)
        area = g['optimization_region']
        line = (area['x_min']*1000, area['x_max']*1000, -shape.main/2, shape.main/2)
        panels.extend(tile(*line, limit))
        if clearance(np.vstack([*parts.values(), feeds, line])) < 3-1e-7:
            raise ValueError('M1 spacing below 3 um')
    rect = np.asarray(panels)*1e-3
    layout = _from_rectangles(rect, np.full(len(rect), -1), (41, 40), g, port_points=points)
    graph = coo_matrix((np.ones(len(layout.ends)), layout.ends.T), shape=(len(rect),)*2)
    count, groups = connected_components(graph, directed=False)
    signal = set(groups[np.concatenate(layout.port_nodes)])
    if count != 2 or len(signal) != 1 or groups[0] in signal:
        raise ValueError('Broken through path, floating metal, or short to BV')
    return layout
