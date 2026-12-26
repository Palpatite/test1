"""Move generation and per-pixel feedback for multiscale DBS."""
from itertools import islice, zip_longest

import numpy as np

from optimization.restart_moves import perturb


def block_groups(shape, cells, size, symmetry):
    """Tile canonical orbit representatives, clipping at locks and grid edges."""
    from optimization.pngf_dbs_search import flip_groups

    tiles = {}
    for orbit in flip_groups(shape, cells, symmetry):
        r, c = orbit[0]
        tiles.setdefault((r // size, c // size), []).extend(orbit)
    return [tuple(sorted(tile)) for tile in tiles.values()]


def _ranked(cells, heat, rng):
    ordered = sorted(set(cells))
    rng.shuffle(ordered)
    return sorted(ordered, key=heat.__getitem__, reverse=True)


def pair_groups(mask, cells, heat, limit, rng):
    """Interleave edge swaps, other nearby flips, and sampled long-range flips."""
    if limit <= 0:
        return []
    ranked = _ranked(cells, heat, rng)
    if len(ranked) < 2:
        return []
    allowed = set(ranked)
    swaps, local, distant = {}, {}, {}
    offsets = [(1, 0), (0, 1), (-1, 0), (0, -1),
               (1, 1), (1, -1), (-1, 1), (-1, -1),
               (2, 0), (-2, 0), (0, 2), (0, -2)]
    rng.shuffle(offsets)
    for a in ranked:
        y, x = a
        for dy, dx in offsets:
            b = y+dy, x+dx
            if b in allowed:
                swap = abs(dy)+abs(dx) == 1 and mask[a] != mask[b]
                bucket = swaps if swap else local
                if len(bucket) < limit:
                    bucket[tuple(sorted((a, b)))] = None
        if len(distant) < limit:
            # Try the hottest partner and one uniformly sampled partner per anchor.
            for b in (ranked[0], ranked[int(rng.integers(len(ranked)))]):
                if abs(y-b[0])+abs(x-b[1]) > 2:
                    distant[tuple(sorted((a, b)))] = None
        if min(len(swaps), len(local), len(distant)) >= limit:
            break

    # Aim for two swaps and two local flips per distant pair, filling gaps
    # from the other streams when one kind of move runs out.
    swap_iter, local_iter = iter(swaps), iter(local)
    batches = zip_longest(swap_iter, local_iter, swap_iter, local_iter, distant)
    return list(islice((pair for batch in batches for pair in batch if pair), limit))


def adaptive_move(mask, cells, heat, rng, level):
    """Reserve a quarter each for hot pixels and edges, fill from clustered restart."""
    ranked = _ranked(cells, heat, rng)
    _, base = perturb(mask, ranked, rng, level)
    quota = len(base) // 4
    chosen = {p for p in ranked[:quota] if heat[p] > 0}
    edges = np.zeros_like(mask, dtype=bool)
    for grid, flags in ((mask, edges), (mask.T, edges.T)):
        transition = grid[1:] != grid[:-1]
        flags[1:] |= transition
        flags[:-1] |= transition
    candidates = [p for p in ranked if edges[p] and p not in chosen]
    rng.shuffle(candidates)
    chosen.update(candidates[:quota])
    remaining = [p for p in base if p not in chosen]
    rng.shuffle(remaining)
    chosen.update(remaining[:len(base)-len(chosen)])
    return tuple(sorted(chosen))


def update_heat(heat, group, delta, accepted):
    """Trial minus incumbent cost. Bound sensitivity and favour near-misses."""
    if accepted:
        heat *= .9
    if not group or not np.isfinite(delta):
        return
    magnitude = abs(delta)
    sensitivity = magnitude / (1 + magnitude)
    bonus = 1. if accepted or delta < 0 else 1 / (1 + 10*magnitude)
    heat[tuple(zip(*group))] += (sensitivity + bonus) / len(group)
