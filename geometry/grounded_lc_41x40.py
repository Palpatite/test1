"""Pixel interdigital capacitor in series with a BV-grounded M1 trace."""
import numpy as np
from scipy.ndimage import label

from geometry.branch_bandpass_41x40 import NEIGHBORS, VIA, trace


PATHS = {
    'short': [VIA, (23, 8), (23, 13)],
    'folded': [VIA, (31, 4), (26, 4), (26, 10), (23, 10), (23, 13)],
    'long': [VIA, (34, 8), (34, 3), (37, 3), (37, 11), (39, 11), (39, 1),
             (24, 1), (24, 5), (27, 5), (27, 10), (23, 10), (23, 13)],
}


def lc_mask(baseline, path_name, fingers, gap_cells):
    """Keep the original two ports, then add a capacitively fed grounded branch."""
    mask = baseline.copy()
    left, right, bottom = 13, 23, 23
    if gap_cells not in (1, 2) or fingers < 2 or bottom+(fingers-1)*(gap_cells+1) >= mask.shape[0]:
        raise ValueError('Interdigital capacitor does not fit in the reserved region')
    path = PATHS[path_name]
    winding = np.zeros_like(mask)
    trace(winding, path)
    links = int((winding[:-1] & winding[1:]).sum() + (winding[:, :-1] & winding[:, 1:]).sum())
    if links != int(winding.sum())-1:
        raise ValueError('Inductive trace has an unintended shortcut')
    mask |= winding
    top = bottom+(fingers-1)*(gap_cells+1)
    mask[bottom:top+1, left] = True
    mask[20:top+1, right] = True
    for i in range(fingers):
        row = bottom+i*(gap_cells+1)
        if i % 2:
            mask[row, left+gap_cells+1:right+1] = True
        else:
            mask[row, left:right-gap_cells] = True
    return mask, dict(path=path_name, trace_length_um=links*50, fingers=fingers,
                      gap_um=gap_cells*50, finger_overlap_um=(right-left-2*gap_cells-1)*50)


def through_control():
    """A DC-connected through line reserved below the branch capacitor."""
    mask = np.zeros((41, 40), bool)
    trace(mask, [(20, 0), (20, 2), (8, 2), (8, 37), (20, 37), (20, 39)])
    mask[7, 2:38] = True
    mask[30:33, 7:10] = True
    return mask


def spiral_shunt(control, turn_gap, fingers, capacitor_gap, right_bus, *, outer=7, left_bus=17, turns=2):
    """Route from central BV out through a square spiral and one pixel capacitor."""
    row, col = VIA
    pitch = turn_gap+1
    inner = outer-(turns-1)*pitch
    if (turn_gap not in (1, 2, 3) or turns < 2 or inner < 3
            or outer > min(col, row, control.shape[0]-1-row)):
        raise ValueError('Spiral does not fit around the fixed BV')
    bottom = 25-((fingers-1)*(capacitor_gap+1))//2
    top = bottom+(fingers-1)*(capacitor_gap+1)
    if (not 10 <= bottom <= row-outer <= top < control.shape[0]
            or left_bus < col+outer+2 or not left_bus+2*capacitor_gap+1 < right_bus < 37):
        raise ValueError('The interdigital capacitor does not fit in the reserved area')
    winding = np.zeros_like(control)
    path = [VIA]
    for radius in range(inner, outer+1, pitch):
        path.extend(((path[-1][0], col+radius), (row+radius, col+radius),
                     (row+radius, col-radius), (row-radius, col-radius)))
    path.append((row-outer, left_bus))
    trace(winding, path)
    links = int((winding[:-1] & winding[1:]).sum() + (winding[:, :-1] & winding[:, 1:]).sum())
    if links != int(winding.sum())-1:
        raise ValueError('Spiral has an unintended shared-edge shortcut')
    mask = control | winding
    mask[bottom:top+1, left_bus] = True
    mask[8:top+1, right_bus] = True
    for i in range(fingers):
        y = bottom+i*(capacitor_gap+1)
        if i % 2:
            mask[y, left_bus+capacitor_gap+1:right_bus+1] = True
        else:
            mask[y, left_bus:right_bus-capacitor_gap] = True
    return mask, dict(turns=turns, turn_gap_um=turn_gap*50, coil_outer_side_um=(2*outer+1)*50,
                      coil_length_with_lead_um=links*50, fingers=fingers,
                      capacitor_gap_um=capacitor_gap*50,
                      finger_overlap_um=(right_bus-left_bus-2*capacitor_gap-1)*50)


def validate_through_shunt(mask, contact_cells):
    labels, count = label(mask, structure=NEIGHBORS)
    left, right, via = labels[20, 0], labels[20, -1], labels[VIA]
    if count != 2 or left != right or {left, via} != {1, 2}:
        raise ValueError('Expected one port-to-port signal component and one isolated BV component')
    if set(labels.ravel()[list(contact_cells)])-{0} != {via}:
        raise ValueError('Ground contact would short the through line')
