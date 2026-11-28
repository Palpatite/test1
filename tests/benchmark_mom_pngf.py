"""Validate and time global PNGF pixel previews against fresh MoM solves."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from geometry.pixel_design import load_geometry, baseline_directory
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_device import ROOT, assemble_terms, impedance_at, direct
from simulation.mom_global_pngf import DEFAULT, Store


GHZ = np.array([0.5, 3.0, 5.8, 8.0, 10.0, 12.0, 20.0])


def full_solve(table, ids):
    if not len(ids):
        return table.background
    currents = solve(table.block(ids, ids), table.incident[ids], assume_a='sym')
    return table.background + table.observe[:, ids] @ currents


def independent_solve(store, g, mask):
    active = store.layout.branches(mask)
    terms = assemble_terms(store.layout, g, active)
    whole = np.ones(len(terms[2]), bool)
    return np.array([direct(impedance_at(terms, f*1e9), whole, store.ref) for f in GHZ])


def run(path, grid, attempts):
    g = load_geometry()
    store = Store(path, g)
    mask = np.asarray(json.loads(grid.read_text(encoding='utf-8'))['grid'], dtype=bool)
    start = time.perf_counter()
    net = PixelNetwork(store, GHZ*1e9, mask)
    init_time = time.perf_counter()-start
    active_start = len(net.states[0].ids)
    full_count = len(store.ids(np.ones(mask.shape, bool)))
    assert full_count == store.manifest['candidate_branches']
    first = np.array([s.scattering for s in net.states])
    independent_error = float(np.max(np.abs(first-independent_solve(store, g, mask))))

    rng = np.random.default_rng(20261117)
    cells = np.argwhere(mask)
    neighbors = np.zeros_like(mask)
    neighbors[1:] |= mask[:-1]
    neighbors[:-1] |= mask[1:]
    neighbors[:, 1:] |= mask[:, :-1]
    neighbors[:, :-1] |= mask[:, 1:]
    border = np.argwhere(neighbors & ~mask)
    preview, full, commits, errors, commit_error = [], [], [], [], []
    kinds = {}
    for k in range(attempts):
        candidates = cells if k % 2 == 0 else border
        row, col = candidates[rng.integers(len(candidates))]
        start = time.perf_counter()
        proposal = net.propose_flip(row, col)
        result = net.result(proposal)
        preview.append(time.perf_counter()-start)
        kind = proposal[1][0].kind
        kinds[kind] = kinds.get(kind, 0)+1
        ids = proposal[1][0].ids
        start = time.perf_counter()
        expected = np.array([full_solve(s.table, ids) for s in net.states])
        full.append(time.perf_counter()-start)
        errors.append(float(np.max(np.abs(expected-result))))
        if k % 3 != 2:
            start = time.perf_counter()
            net.accept(proposal)
            commits.append(time.perf_counter()-start)
            commit_error.append(float(np.max(np.abs(result-np.array([s.scattering for s in net.states])))))

    last = np.array([s.scattering for s in net.states])
    independent_error = max(independent_error, float(np.max(np.abs(last-independent_solve(store, g, net.mask)))))
    max_error = max(errors)
    if max(max_error, max(commit_error), independent_error) > 1e-8:
        raise RuntimeError('Global PNGF did not agree with direct solve within 1e-8 in complex S')
    summary = dict(table_identity=store.manifest['identity'], frequencies_ghz=GHZ.tolist(),
                   initial_metal_pixels=int(mask.sum()), initial_active_branches=active_start,
                   final_metal_pixels=int(net.mask.sum()), attempts=attempts, trial_kinds=kinds,
                   accepted_for_test=len(commits), initialization_seconds=init_time,
                   preview_median_seconds=float(np.median(preview)),
                   refactor_median_seconds=float(np.median(full)),
                   accept_median_seconds=float(np.median(commits)),
                   preview_speedup=float(np.median(full)/np.median(preview)),
                   max_trial_complex_s_error=max_error, max_post_commit_error=max(commit_error),
                   max_independent_complex_s_error=independent_error,
                   timing_scope='Per candidate for all seven frequencies; initial inverse and acceptance timed separately.')
    (path/'benchmark.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, default=DEFAULT)
    parser.add_argument('--grid', type=Path, default=baseline_directory()/'grid.json')
    parser.add_argument('--attempts', type=int, default=24)
    args = parser.parse_args()
    if args.attempts < 2:
        parser.error('--attempts must be at least 2')
    print(json.dumps(run(args.table, args.grid, args.attempts), indent=2))
