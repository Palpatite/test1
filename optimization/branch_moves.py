"""Structural DBS moves on terminal traces of a pure pixel layout."""
from itertools import zip_longest

import numpy as np
from scipy.ndimage import distance_transform_edt

from optimization.macro_dbs import _mirror


def _thin(mask):
    """Zhang-Suen parallel thinning with an empty border, including at ports."""
    padded = np.pad(mask.astype(bool), 1)
    mid = padded[1:-1, 1:-1]
    n, e, s, w = padded[:-2, 1:-1], padded[1:-1, 2:], padded[2:, 1:-1], padded[1:-1, :-2]
    ring = (n, padded[:-2, 2:], e, padded[2:, 2:], s, padded[2:, :-2], w, padded[:-2, :-2])
    while True:
        changed = False
        for second in (False, True):
            count = sum(ring)
            rises = sum(~a & b for a, b in zip(ring, ring[1:] + ring[:1]))
            keep = (n & w & (s | e)) if second else (s & e & (n | w))
            remove = mid & (count >= 2) & (count <= 6) & (rises == 1) & ~keep
            if remove.any():
                changed = True
                mid[remove] = False
        if not changed:
            return mid


def _terminal_paths(skeleton):
    """Trace inward to the first junction. Ignore diagonal shortcuts at corners."""
    nodes = set(map(tuple, np.argwhere(skeleton).tolist()))

    def neighbours(y, x):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            if dy and dx and ((y+dy, x) in nodes or (y, x+dx) in nodes):
                continue
            if (y+dy, x+dx) in nodes:
                yield y+dy, x+dx

    edges = {p: list(neighbours(*p)) for p in nodes}
    # Remove short side twigs before tracing, so that they don't split a long
    # run into many short segments. Keep the longer stem at a shared junction.
    twigs = []
    for tip, adjacent in edges.items():
        if len(adjacent) != 1:
            continue
        path = [tip]
        end = adjacent[0]
        if len(edges[end]) == 2:
            path.append(end)
            end = next(p for p in edges[end] if p != tip)
        if len(edges[end]) > 2:
            twigs.append((len(path), end, path))
    for _, end, path in sorted(twigs):
        if len(edges[end]) > 2:
            edges[end].remove(path[-1])
            for p in path:
                del edges[p]
    for tip in sorted(edges):
        if len(edges[tip]) != 1:
            continue
        path = [tip]
        point = edges[tip][0]
        while len(edges[point]) == 2:
            a, b = edges[point]
            path.append(point)
            point = b if a == path[-2] else a
        if len(path) >= 3:
            yield path


def _moves(mask, path, owners):
    """Recover terminal metal by nearest centerline and measure the exposed cap."""
    y, x = path[0]
    r, c = path[2]
    dy, dx = (int(np.sign(y-r)), 0) if abs(y-r) >= abs(x-c) else (0, int(np.sign(x-c)))

    def point(i, j):
        return y+i*dy+j*dx, x+i*dx-j*dy

    def inside(p):
        return 0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1]

    # A long run or a broad pad has no reliable local strip width.
    cap = next((i-1 for i in range(1, 6) if not inside(point(i, 0)) or not mask[point(i, 0)]), None)
    if cap is None:
        return
    lo = hi = 0
    while lo > -5 and inside(point(cap, lo-1)) and mask[point(cap, lo-1)]:
        lo -= 1
    while hi < 5 and inside(point(cap, hi+1)) and mask[point(cap, hi+1)]:
        hi += 1
    width = hi-lo+1
    if width > 5:
        return

    # Translate a straight arm only when its new foot lands on an existing rail.
    depth = len(path) + cap
    if depth*width <= 24 and all(p == point(-i, 0) for i, p in enumerate(path)):
        arm = [point(i, j) for i in range(1-len(path), cap+1) for j in range(lo, hi+1)]
        if all(inside(p) and mask[p] for p in arm):
            for shift in (-width-1, width+1):
                moved = [(a+dx*shift, b-dy*shift) for a, b in arm]
                foot = point(-len(path), shift)
                if inside(foot) and mask[foot] and all(inside(p) and not mask[p] for p in moved):
                    yield 'reattach', moved, arm

    section = np.zeros_like(mask)
    for length in dict.fromkeys((len(path), 5, 3)):
        section[tuple(zip(*path[:length]))] = True
        cut = np.argwhere(mask & section[owners]).tolist()
        section.fill(False)
        if 3 <= len(cut) <= 48:
            yield 'trim', [], cut

    def strip(start, stop, left, right):
        return [point(cap+i, j) for i in range(start, stop) for j in range(left, right+1)]

    for length in (4, 3, 6):
        yield 'extend', strip(1, length+1, lo, hi), []
    for side in (-1, 1):
        offset = side*(width+1)
        bend = strip(1, width+1, min(lo, lo+offset), max(hi, hi+offset))
        yield 'fold', bend + strip(-2, 1, lo+offset, hi+offset), []
    yield 'fork', (strip(1, width+1, lo-1, hi+1) +
                   strip(width+1, width+4, lo-1, lo-1) +
                   strip(width+1, width+4, hi+1, hi+1)), []


def branch_candidates(mask, space, mode):
    """Yield up to 24 distinct legal proposals, interleaved by operator family."""
    if not space.allowed or space.topology.has_bv:
        return
    mask = np.asarray(mask, dtype=bool)
    skeleton = _thin(mask)
    paths = list(_terminal_paths(skeleton))
    if not paths:
        return
    space.rng.shuffle(paths)
    owners = tuple(distance_transform_edt(~skeleton, return_distances=False, return_indices=True))
    editable = np.zeros_like(mask)
    editable[tuple(zip(*space.allowed))] = True
    groups = {key: [] for key in ('trim', 'extend', 'fold', 'fork', 'reattach')}
    extras = {key: [] for key in groups}
    seen = set()
    h, w = mask.shape
    for path in paths[:24]:
        offered = set()
        for name, add, cut in _moves(mask, path, owners):
            bucket = extras[name] if name in offered else groups[name]
            if len(bucket) >= 6 or any(not (0 <= y < h and 0 <= x < w)
                                       or mask[y, x] for y, x in add):
                continue
            delta = np.zeros_like(mask)
            delta[tuple(zip(*(add + cut)))] = True
            delta = _mirror(delta, mode)
            if np.count_nonzero(delta) > 48 or (delta & ~editable).any():
                continue
            key = np.packbits(delta).tobytes()
            if key in seen:
                continue
            seen.add(key)
            trial = mask ^ delta
            if space.topology.inspect(trial).valid:
                bucket.append((name, trial))
                offered.add(name)
    for name, batch in groups.items():
        batch.extend(extras[name][:6-len(batch)])
    count = 0
    for row in zip_longest(*groups.values()):
        for item in row:
            if item is not None:
                yield item
                count += 1
                if count == 24:
                    return
