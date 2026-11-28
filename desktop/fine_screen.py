"""PNGF shortlist followed by guarded direct fine-mesh screening of fixed candidates."""
import argparse
import json
from pathlib import Path

import numpy as np

from desktop.matching_trial import matching_cells
from desktop.matching_validation import FREQUENCIES
from desktop.session import extrema, load_mask, load_touchstone, traces
from geometry.pixel_design import load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from optimization.pixel_topology import PixelTopology
from optimization.regional_moves import RegionalMoves
from simulation.mom_comparison import sweep, write_sweep
from simulation.mom_global_pngf import DEFAULT, Store


SPOTS = np.array([4.25, 8., 10.])
MIN_GAIN_DB = .02
PASS_ALLOWANCE_DB = .25
EPS_DB = 1e-6


def spot_gains(reference, candidate):
    """Positive values are improvements in both reflection and stopband leakage."""
    return (reference-candidate)[(0, 1, 2), (0, 0, 1)]


def spot_pass(reference, candidate):
    gain = spot_gains(reference, candidate)
    return bool(min(gain[:2]) >= MIN_GAIN_DB and gain[2] >= -EPS_DB
                and np.min(candidate[:2, 1]-reference[:2, 1]) >= -PASS_ALLOWANCE_DB)


def dense_pass(reference, candidate, f):
    old, new = traces(reference), traces(candidate)
    pb, stop, mid = (f <= 8), (f >= 10), (3 <= f) & (f <= 6)
    return (new[pb, 0].max() <= old[pb, 0].max() - MIN_GAIN_DB
            and new[mid, 0].max() <= old[mid, 0].max() - MIN_GAIN_DB
            and new[stop, 1].max() <= old[stop, 1].max() + EPS_DB
            and new[pb, 1].min() >= old[pb, 1].min() - PASS_ALLOWANCE_DB)


def _preview(store, topo, initial, moves, budget):
    network = PixelNetwork(store, SPOTS*1e9, initial)
    reference = traces(network.current_result())
    values = []
    for move in moves:
        if len(move) > 1 and any(initial[p] != initial[move[0]] for p in move[1:]):
            continue
        mask = initial.copy()
        idx = tuple(zip(*move))
        mask[idx] = ~mask[idx]
        topology = topo.inspect(mask)
        if not topology.valid:
            continue
        proposal = network.propose_group(move)
        gain = spot_gains(reference, traces(network.result(proposal)))
        values.append((move, mask, gain))
        if len(values) >= budget:
            break
    return values


def _shortlist(values, limit):
    bins = (
        sorted(values, key=lambda x: (min(x[2][:2]), x[2].sum()), reverse=True),
        sorted(values, key=lambda x: (min(x[2]), x[2][:2].sum()), reverse=True),
        sorted(values, key=lambda x: (x[2][2], min(x[2][:2])), reverse=True),
        sorted(values, key=lambda x: (x[2][0], x[2][2]), reverse=True),
    )
    picked = {}
    for choices in zip(*bins):
        for record in choices:
            picked.setdefault(record[0], record)
            if len(picked) == limit:
                return list(picked.values())
    return list(picked.values())


def _long_moves(mask, cells, rng, count=400):
    """Probe 5–8 adjacent cells of one state in a random connected branch."""
    allowed, seen = set(cells), set()
    for _ in range(count):
        first = cells[int(rng.integers(len(cells)))]
        selected = [first]
        for _ in range(int(rng.integers(4, 8))):
            boundary = sorted({(r+dr, c+dc) for r, c in selected
                               for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))}
                              & allowed - set(selected))
            choices = [p for p in boundary if mask[p] == mask[first]]
            if not choices:
                break
            selected.append(choices[int(rng.integers(len(choices)))])
        move = tuple(sorted(selected))
        if len(move) >= 5 and move not in seen:
            seen.add(move)
            yield move


def screen(seed_path, reference_path, out, budget, shortlist, branch_only=False):
    g = load_geometry()
    store = Store(DEFAULT, g)
    topo = PixelTopology.from_layout(store.layout)
    initial = load_mask(seed_path, topo.shape, g)
    cells = matching_cells(g, initial)
    f, reference = load_touchstone(reference_path)
    if not np.array_equal(f, FREQUENCIES):
        raise ValueError('Reference must contain the project validation frequencies')
    fixed, _ = sweep(g, initial, SPOTS, 2)
    spot_idx = np.searchsorted(f, SPOTS)
    if not np.allclose(fixed, reference[spot_idx], rtol=0, atol=1e-8):
        raise ValueError('Saved fine-mesh reference does not match the seed layout')
    start = traces(fixed)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    plan = RegionalMoves(topo.shape, cells)
    summary = dict(seed=str(seed_path), fine_reference=str(reference_path),
                   spots_ghz=SPOTS.tolist(), reference_spot_db=start.tolist(), eligible_cells=len(cells),
                   minimum_s11_gain_db=MIN_GAIN_DB, pass_s21_allowance_db=PASS_ALLOWANCE_DB,
                   stop_regression_allowance_db=0, model='2×2-panel quasi-static direct MoM; not ADS',
                   stages=[], selected=None)
    phases = (
            ('single_and_2_to_4', plan.sweep(rng), budget, shortlist),
            ('branch_mutation_5_to_8', _long_moves(initial, cells, rng, max(400, 3*budget) if branch_only else 400),
             budget if branch_only else 220, shortlist if branch_only else 10))
    for stage, moves, maximum, cap in (phases[1:] if branch_only else phases):
        values = _preview(store, topo, initial, moves, maximum)
        picked = _shortlist(values, cap)
        print(f'{stage}: {len(values)} PNGF previews; {len(picked)} fine checks', flush=True)
        record = dict(name=stage, pngf_trials=len(values), fine_checks=[])
        summary['stages'].append(record)
        finalists = []
        for i, (move, mask, coarse_gain) in enumerate(picked, 1):
            s, _ = sweep(g, mask, SPOTS, 2)
            db = traces(s)
            gain = spot_gains(start, db)
            row = dict(index=i, cells=[list(p) for p in move], spot_db=db.tolist(),
                       pngf_gain_db=coarse_gain.tolist(), fine_gain_db=gain.tolist(), spot_pass=spot_pass(start, db))
            record['fine_checks'].append(row)
            if row['spot_pass']:
                finalists.append((row, mask, gain))
        finalists.sort(key=lambda x: (min(x[2][:2]), sum(x[2][:2]), x[2][2]), reverse=True)
        for row, mask, _ in finalists[:3]:
            print(f'{stage}: full fine sweep of candidate {row["index"]}', flush=True)
            solved, _ = sweep(g, mask, f, 2)
            row['dense_pass'] = bool(dense_pass(reference, solved, f))
            row['dense_extrema_db_ghz'] = extrema(f, solved)
            if not row['dense_pass']:
                continue
            summary['selected'] = dict(stage=stage, index=row['index'],
                                       mask='selected.npz', trace='selected.s2p')
            np.savez_compressed(out/'selected.npz', mask=mask, frequencies_ghz=f, scattering=solved,
                                source_model=store.manifest['identity'])
            write_sweep(out, f, solved, store.ref, 'selected')
            break
        if summary['selected'] is not None:
            break
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('seed', 'reference', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--budget', type=int, default=900)
    parser.add_argument('--shortlist', type=int, default=18)
    parser.add_argument('--branch-only', action='store_true', help='Run only the 5–8 pixel mutation stage')
    args = parser.parse_args()
    if min(args.budget, args.shortlist) < 1:
        parser.error('budget and shortlist must be positive')
    result = screen(args.seed, args.reference, args.output, args.budget, args.shortlist, args.branch_only)
    print(f'Selected: {result["selected"]}', flush=True)
