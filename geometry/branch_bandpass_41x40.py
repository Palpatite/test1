"""Structured M1 masks for a 41-row by 40-column bandpass branch experiment."""
import numpy as np
from scipy.ndimage import label


VIA = (31, 8)  # 6.425 mm, 0.550 mm, existing single-BV PNGF.
NEIGHBORS = ((0, 1, 0), (1, 1, 1), (0, 1, 0))


def trace(mask, points):
    """Draw a single-pixel-wide Manhattan path with shared edges."""
    for (y0, x0), (y1, x1) in zip(points, points[1:]):
        if y0 != y1 and x0 != x1:
            raise ValueError('Expected horizontal or vertical trace segments')
        mask[min(y0, y1):max(y0, y1)+1, min(x0, x1):max(x0, x1)+1] = True


def main_path(finger_reach, finger_pairs, feed_bend):
    """Two feed components with interdigitated coupling and no DC through path."""
    m = np.zeros((41, 40), bool)
    trace(m, [(20, 0), (20, 2), (20-feed_bend, 2), (20-feed_bend, 9), (20, 9), (20, 23)])
    trace(m, [(20, 39), (20, 37), (20-feed_bend, 37), (20-feed_bend, 30), (20, 30), (20, 27)])
    for pair in range(finger_pairs):
        left_row, right_row = 18-4*pair, 16-4*pair
        m[left_row:21, 12:14] = True
        m[right_row:21, 26:28] = True
        m[left_row, 13:14+finger_reach] = True
        m[right_row, 26-finger_reach:27] = True
    m[30:33, 7:10] = True  # Same M1 landing in all controls.
    return m


def branch(kind, gap, tip_width, variant):
    """Return the extra M1 connected to the same BV landing in each variant."""
    m = np.zeros((41, 40), bool)
    tip = 21+gap
    if kind == 'meander':
        if variant == 'short':
            path = [VIA, (31, 3), (36, 3), (36, 17), (tip, 17)]
        else:
            path = [VIA, (34, 8), (34, 3), (38, 3), (38, 17), (34, 17),
                    (34, 12), (29, 12), (29, 17), (tip, 17)]
    elif kind == 'spiral':
        path = [VIA, (31, 11), (35, 11), (35, 5), (27, 5), (27, 14)]
        if variant == 'long':
            path += [(38, 14), (38, 2), (25, 2), (25, 17), (tip, 17)]
        else:
            path += [(27, 17), (tip, 17)]
    else:
        raise ValueError('Unknown branch shape')
    trace(m, path)
    m[tip, 18-tip_width:18] = True
    return m


def series_spiral_right_feed(baseline, side_cells, gap_cells):
    """Replace the P2 bend with a square winding and an in-plane return path."""
    width = 1
    return_spacing = gap_cells+width
    winding_pitch = 2*return_spacing  # Route the inner lead between consecutive turns.
    if not 2*winding_pitch+2 <= side_cells <= 17 or gap_cells not in (1, 2):
        raise ValueError('The winding and its return must fit above the 41×40 main path')
    bottom, right = 24, 38
    top, left = bottom+side_cells-1, right-side_cells+1
    inner_left = left+winding_pitch
    return_col = right-return_spacing
    points = [(20, right), (top, right), (top, left), (bottom, left),
              (bottom, right-winding_pitch), (top-winding_pitch, right-winding_pitch),
              (top-winding_pitch, inner_left), (top-return_spacing, inner_left),
              (top-return_spacing, return_col), (22, return_col), (22, 30), (20, 30)]
    winding = np.zeros_like(baseline)
    trace(winding, points)
    if int(winding.sum()) != 1+sum(abs(y0-y1)+abs(x0-x1) for (y0,x0),(y1,x1) in zip(points, points[1:])):
        raise ValueError('Spiral route overlaps itself')
    links = int((winding[:-1] & winding[1:]).sum() + (winding[:, :-1] & winding[:, 1:]).sum())
    if links != int(winding.sum())-1:
        raise ValueError('Spiral route has an unintended shared-edge shortcut')
    result = baseline.copy()
    result[:21, 30:39] = False  # Remove the old P2 bend, retaining the port and coupler spine.
    result |= winding
    return result, dict(outer_side_um=side_cells*50, outer_half_side_um=side_cells*25,
                        return_clearance_um=gap_cells*50, line_width_um=50,
                        route_length_um=links*50)


def validate(mask, contact_cells):
    """Check ports and BV are separate and all branch pixels reach the landing."""
    labs, count = label(mask, structure=NEIGHBORS)
    p1, p2, via = labs[20, 0], labs[20, -1], labs[VIA]
    if count != 3 or {p1, p2, via} != {1, 2, 3}:
        raise ValueError('Expected exactly two isolated signal components and one grounded branch')
    if set(labs.ravel()[list(contact_cells)])-{0} != {via}:
        raise ValueError('The physical BV contact touches a signal component')
    return dict(port_to_port_dc=False, ground_to_ports_dc=False,
                ground_pixels=int((labs == via).sum()))
