"""41x40 M1 drafts and DC isolation checks for a future actual-BV SIR trial."""
import numpy as np
from scipy.ndimage import label

from geometry.mom_layout import build_layout
from optimization.pixel_topology import PixelTopology


def check_bv_isolation(mask, via_cells, topology):
    """Require a through main path and keep all BV anchors off its component."""
    mask = np.asarray(mask)
    result = topology.inspect(mask)
    if not result.connected or not result.ports_attached:
        raise ValueError('The lowpass main path must connect P1 and P2')
    if not via_cells or len(set(via_cells)) != len(via_cells):
        raise ValueError('BV anchors must be nonempty and distinct')
    labels, _ = label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    flat = labels.ravel()
    signal = (set(flat[list(topology.left)]) | set(flat[list(topology.right)]))-{0}
    grounded = set()
    for row, col in via_cells:
        if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]) or not mask[row, col]:
            raise ValueError('BV anchor must lie on an existing M1 pixel')
        component = int(labels[row, col])
        if component in signal:
            raise ValueError('BV would create a DC short from the signal main path to ground')
        grounded.add(component)
    return dict(main_path_connected=True, signal_to_ground_short=False,
                planned_grounded_components=len(grounded))


def make_draft(g, gap_cells=1):
    if (g['rows_y'], g['columns_x']) != (41, 40) or not np.isclose(g['pixel_size'], .05, rtol=0, atol=1e-12):
        raise ValueError('This draft is specifically for 41x40, 50um pixels')
    if type(gap_cells) is not int or not 1 <= gap_cells <= 3:
        raise ValueError('Coupling gap must be 1 to 3 whole pixels')
    main = np.zeros((41, 40), bool)
    main[20, :] = True
    # Three capacitive sections joined by narrow, DC-continuous line sections.
    for start, end in ((5, 11), (17, 23), (29, 35)):
        main[17:24, start:end] = True
    branch = np.zeros_like(main)
    first_row = 24+gap_cells
    branch[first_row:32, 18:24] = True
    branch[32:37, 20] = True
    branch[35:38, 19:22] = True  # Proposed M1 landing, not an assumed BV opening.
    mask = main | branch
    anchor = (36, 20)
    topology = PixelTopology.from_layout(build_layout(g), require_connected=True)
    isolation = check_bv_isolation(mask, (anchor,), topology)
    region, pitch = g['optimization_region'], g['pixel_size']
    row, col = anchor
    info = dict(status='M1_draft_awaiting_actual_BV', gap_cells=gap_cells, gap_um=gap_cells*pitch*1000,
                via_anchor=dict(row=row, column=col, x_mm=region['x_min']+(col+.5)*pitch,
                                y_mm=region['y_min']+(row+.5)*pitch),
                proposed_M1_landing_size_um=[150, 150],
                landing_is_process_verified=False, via_opening=None,
                main_pixels=int(main.sum()), branch_pixels=int(branch.sum()), **isolation)
    return mask, main, info
