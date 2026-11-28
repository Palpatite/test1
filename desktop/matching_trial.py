"""Manually run a small guarded S11 experiment, without changing regular runs."""
import argparse
from pathlib import Path
import signal

import numpy as np
from scipy.ndimage import binary_dilation, label

from desktop.session import DEFAULT_FREQS, RunControl, load_mask, run_task
from geometry.mom_layout import build_layout
from geometry.pixel_design import load_geometry
from optimization.mom_search import SearchConfig
from optimization.pixel_topology import PixelTopology


MATCH_FREQS = tuple(sorted((*DEFAULT_FREQS, 3.5, 4.5, 5.5, 7.5)))
ORTHOGONAL = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]


def matching_cells(g, mask):
    topo = PixelTopology.from_layout(build_layout(g))
    if not topo.inspect(mask).valid:
        raise ValueError('The seed must provide a valid P1–P2 path')
    labs, _ = label(mask, structure=ORTHOGONAL)
    common = (set(labs.flat[i] for i in topo.left) & set(labs.flat[i] for i in topo.right)) - {0}
    driven = np.isin(labs, list(common))
    candidates = binary_dilation(driven, structure=ORTHOGONAL, iterations=2)
    for i in topo.left + topo.right:
        y, x = divmod(i, mask.shape[1])
        candidates[max(0, y-3):y+4, max(0, x-7):x+8] = True
    return tuple(tuple(map(int, cell)) for cell in np.argwhere(candidates))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--standard-score', action='store_true',
                        help='Control run: identical region and frequencies, standard scoring')
    parser.add_argument('--genetic-on-stall', action='store_true')
    args = parser.parse_args()
    g = load_geometry()
    seed = load_mask(args.grid, (g['rows_y'], g['columns_x']), g)
    cells = matching_cells(g, seed)
    config = SearchConfig(evaluation_budget=args.budget, enhancement='tabu',
                          regional_groups=True, matching_focus=not args.standard_score,
                          genetic_on_stall=args.genetic_on_stall)
    frequencies = tuple(sorted((*MATCH_FREQS, 4.25))) if config.genetic_on_stall else MATCH_FREQS
    control = RunControl()
    signal.signal(signal.SIGINT, lambda *_: control.stop())

    def report(event):
        if event['kind'] == 'created':
            print(event['directory'], flush=True)
        if event['kind'] == 'snapshot' and (event['accepted_moves'] < 2 or event['accepted_moves'] % 20 == 0):
            m = event['snapshot'].metrics
            suffix = f'; 3–6 GHz = {m["midband_worst_s11_db"]:.2f} dB' if config.matching_focus else ''
            print(f'{event["evaluations"]} trials; S11 worst = {m["worst_s11_db"]:.2f} dB{suffix}', flush=True)

    print(f'{len(cells)} eligible cells, {len(frequencies)} points', flush=True)
    run, summary = run_task(args.grid, frequencies, config, control, report,
                            output_root=args.output, geometry=g, cells=cells)
    print(f'{run / "summary.json"}: {summary["stop_reason"]}', flush=True)
