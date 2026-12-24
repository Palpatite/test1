"""Generate a reproducible, connected starting mask without running the solver."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from geometry.mom_layout import build_layout
from geometry.pixel_design import ROOT, export, load_geometry, geometry_tag
from geometry.seed_files import compact_seed_files
from optimization.pixel_topology import PixelTopology


def make_seed(layout, seed):
    rows, cols = layout.shape
    if rows < 24 or cols < 32:
        raise ValueError('The seed recipe requires at least 24 rows and 32 columns')
    topology = PixelTopology.from_layout(layout)
    left_y, left_x = divmod(topology.left[0], cols)
    right_y, right_x = divmod(topology.right[0], cols)
    if (left_x, right_x) != (0, cols-1):
        raise ValueError('Expected the two feed contacts on the extreme columns')

    rng = np.random.default_rng(seed)
    centre = rows // 2
    mask = np.zeros(layout.shape, dtype=bool)
    # A slightly varying conductive backbone joins the actual feed contacts.
    xs = np.round(np.linspace(3, cols-4, 8)).astype(int)
    ys = np.r_[left_y, centre + rng.integers(-3, 4, len(xs)-2), right_y]
    route = np.rint(np.interp(np.arange(cols), xs, ys)).astype(int)
    for x, y in enumerate(route):
        prev = route[max(0, x-1)]
        mask[min(y, prev):max(y, prev)+1, x] = True

    # Two branches reach each outer third. Every new segment shares an edge
    # with the previous one, so no isolated or corner-only pixels are needed.
    directions = rng.permutation([-1, -1, 1, 1])
    anchor_edges = np.linspace(5, cols-6, 5, dtype=int)
    anchors = [int(rng.integers(a, b)) for a, b in zip(anchor_edges[:-1], anchor_edges[1:])]
    third = rows // 3
    for x, direction in zip(anchors, directions):
        target = (int(rng.integers(3, third-1)) if direction < 0
                  else int(rng.integers(rows-third+1, rows-3)))
        y = route[x]
        for new_y in range(y + direction, target + direction, direction):
            next_x = int(np.clip(x + rng.choice((-1, 0, 0, 1)), 3, cols-4))
            mask[new_y, min(x, next_x):max(x, next_x)+1] = True
            x = next_x
        if rng.random() < .6:
            mask[target-1:target+2, x-1:x+2] = True

    result = topology.inspect(mask)
    if not result.valid or result.floating_islands:
        raise ValueError('Generated seed failed topology validation')
    return mask, result


def make_distributed_seed(layout, seed, bent=False):
    """A feed path plus a sparse, randomized spanning route over 25 tiles."""
    rows, cols = layout.shape
    if min(rows, cols) < 25:
        raise ValueError('Distributed recipe requires at least 25 rows and columns')
    topology = PixelTopology.from_layout(layout)
    rng = np.random.default_rng(seed)
    mask = np.zeros(layout.shape, dtype=bool)
    y_edges = [(rows*i+4)//5 for i in range(6)]
    x_edges = [(cols*i+4)//5 for i in range(6)]
    anchors = []
    for iy in range(5):
        row = []
        for ix in range(5):
            y = int(rng.integers(y_edges[iy]+1, y_edges[iy+1]-1))
            x = int(rng.integers(x_edges[ix]+1, x_edges[ix+1]-1))
            mask[y-1:y+2, x] = True
            mask[y, x-1:x+2] = True
            row.append((y, x))
        anchors.extend(row if iy % 2 == 0 else reversed(row))

    def join(a, b):
        if rng.integers(2):
            a, b = b, a
        y, x = a
        u, v = b
        mask[y, min(x, v):max(x, v)+1] = True
        mask[min(y, u):max(y, u)+1, v] = True

    for a, b in zip(anchors, anchors[1:]):
        join(a, b)
    left = divmod(topology.left[0], cols)
    right = divmod(topology.right[0], cols)
    nearest = min(anchors, key=lambda p: (p[0]-left[0])**2+(p[1]-cols//2)**2)
    if bent:
        direction = int(rng.choice((-1, 1)))
        y = int(np.clip(left[0]+direction*rng.integers(3, 8), 1, rows-2))
        waypoints = ((left[0], cols//5), (y, cols//3), (y, 2*cols//3),
                     (right[0], 4*cols//5))
        for a, b in zip((left, *waypoints), (*waypoints, right)):
            join(a, b)
        join((y, cols//2), nearest)
    else:
        join(left, right)
        join((left[0], nearest[1]) if left[0] == right[0] else left, nearest)
    result = topology.inspect(mask)
    if not result.valid or result.floating_islands:
        raise ValueError('Distributed seed failed topology validation')
    return mask, result


def make_independent_seed(layout, seed, density=.58, max_attempts=512, require_connected=True):
    """Keep the independent draw, including floating single-pixel islands."""
    if not 0 < density < 1 or max_attempts < 1:
        raise ValueError('Expected a density in (0, 1) and a positive draw limit')
    topology = PixelTopology.from_layout(layout, require_connected)
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_attempts+1):
        drawn = rng.random(layout.shape) < density
        labels, _ = label(drawn)  # Four-neighbor connectivity.
        flat = labels.ravel()
        common = (set(flat[list(topology.left)]) & set(flat[list(topology.right)])) - {0}
        attached = all(set(flat[list(side)]) - {0} for side in (topology.left, topology.right))
        if (require_connected is None or bool(common) == require_connected) and attached:
            mask = drawn.copy()
            result = topology.inspect(mask)
            if result.valid:
                return mask, result, attempt, int(drawn.sum())
    raise ValueError('No random draw satisfied the feed topology; try a different seed or density')


def generate(g, seed, out, distributed=False, bent=False, independent=False, density=.58,
             bandpass=False, *, require_connected=True, unrestricted=False):
    from simulation.mom_comparison import drawing_rectangles
    from simulation.plot_mom_comparison import plot_layout

    layout = build_layout(g)
    requirement = None if bandpass or unrestricted else require_connected
    if requirement is False and not independent:
        raise ValueError('Explicitly disconnected seeds require independent random draws')
    draw = original_pixels = None
    if independent:
        mask, result, draw, original_pixels = make_independent_seed(
            layout, seed, density, require_connected=requirement)
    else:
        mask, result = make_distributed_seed(layout, seed, bent=bent) if distributed else make_seed(layout, seed)
        if requirement is None:
            from dataclasses import replace
            result = replace(result, require_connected=None)
    rows, cols = layout.shape
    third = rows//3
    out.mkdir(parents=True, exist_ok=False)
    export(g, mask.astype(int).tolist(), out)
    plot_layout(g, mask, drawing_rectangles(g, mask.astype(int)),
                ('Independent random seed' if independent else 'Distributed optimization seed'
                 if distributed else 'Connected random optimization seed'),
                seed, out)
    zones = [[int(tile.sum()) for tile in np.array_split(band, 5, axis=1)]
             for band in np.array_split(mask, 5, axis=0)[::-1]]
    report = dict(seed=seed, grid_columns_rows=[cols, rows], metal_pixels=int(mask.sum()),
                  pixel_size_um=g['pixel_size']*1000,
                  dc_path_policy=('unrestricted' if requirement is None else
                                  'connected' if requirement else 'disconnected'),
                  upper_third_pixels=int(mask[-third:].sum()), lower_third_pixels=int(mask[:third].sum()),
                  middle_pixels=int(mask[third:-third].sum()), topology=dict(asdict(result), valid=result.valid),
                  profile=('independent random' if independent else 'distributed bent' if bent
                           else 'distributed' if distributed else 'connected branches'),
                  draw_probability=density if independent else None, accepted_draw=draw,
                  drawn_metal_pixels=original_pixels,
                  added_to_fix_singletons=int(mask.sum())-original_pixels if independent else None,
                  removed_drawn_pixels=0 if independent else None,
                  region_counts_top_to_bottom=zones,
                  regions_with_at_least_four=sum(n >= 4 for band in zones for n in band),
                  simulated=False, optimized=False)
    (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    compact_seed_files(out)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261118)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--bent', action='store_true', help='Use a bent feed path with distributed seeds')
    parser.add_argument('--independent', action='store_true', help='Draw cells independently on the whole grid')
    parser.add_argument('--density', type=float, default=.58, help='Metal probability per draw for --independent')
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument('--bandpass', action='store_true', help='Bandpass permits either feed connectivity')
    policy.add_argument('--unrestricted', action='store_true', help='Do not constrain P1-P2 continuity')
    policy.add_argument('--disconnected', action='store_true', help='Explicit disconnected library category; use --independent')
    args = parser.parse_args()
    if args.bent and not args.distributed:
        parser.error('--bent requires --distributed')
    if args.independent and args.distributed:
        parser.error('--independent and --distributed are separate seed methods')
    if args.disconnected and not args.independent:
        parser.error('--disconnected requires --independent')
    kind = ('independent_keep_islands' if args.independent else 'bent_distributed' if args.bent
            else 'distributed' if args.distributed else 'connected')
    kind = ('bandpass_' if args.bandpass else 'unrestricted_' if args.unrestricted else
            'disconnected_' if args.disconnected else '') + kind
    path = args.output or ROOT/'output'/f'{geometry_tag()}_{kind}_seed_{args.seed}'
    print(json.dumps(generate(load_geometry(), args.seed, path, args.distributed, args.bent,
                              args.independent, args.density, args.bandpass,
                              require_connected=not args.disconnected, unrestricted=args.unrestricted), indent=2))
