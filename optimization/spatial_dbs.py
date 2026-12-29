"""Port-aware proposals for multiscale DBS, independent of electrical ranking."""
from collections import Counter
from itertools import zip_longest

import numpy as np
from scipy.ndimage import distance_transform_edt, label

DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _trace(start, direction, segments):
    y, x = start
    points = []
    for turn, length in segments:
        dy, dx = DIRECTIONS[(direction + turn) % 4]
        for _ in range(length):
            y, x = y + dy, x + dx
            points.append((y, x))
    return points


def _shapes(start, direction, scale, reach):
    """Translate a square along the active edge, then try smaller footprints."""
    dy, dx = DIRECTIONS[direction]
    y, x = start
    for n in (4, 2):
        if n > scale:
            continue
        for shift in dict.fromkeys((n//2, 0, n-1)):
            yield 'block'+str(n), [(y+i*dy-j*dx, x+i*dx+j*dy)
                                    for i in range(1,n+1) for j in range(-shift,n-shift)]
    yield 'edge', [(y+dy, x+dx)]
    if reach > 12:
        for size in dict.fromkeys((reach, (12+reach)//2, 13)):
            yield 'long', _trace(start, direction, [(0, size)])
            arm = max(5, size//2)
            for turn in (-1,1):
                yield 'long', _trace(start, direction, [(0, arm), (turn, size-arm)])
    for length in (12, 8, 4):
        yield 'line', _trace(start, direction, [(0, length)])
    for turn in (1, -1):
        for name, turns in (('L', (0, turn)), ('U', (0, turn, 2)), ('zigzag', (0, turn, 0))):
            yield name, _trace(start, direction, [(t, 4) for t in turns])


class SpatialExplorer:
    def __init__(self, topology, cells, rng):
        self.topology, self.rng = topology, rng
        self.allowed = set(cells)
        self.visits = np.zeros(topology.shape, dtype=np.int64)
        self.counts = Counter()
        self.round = 0

    def record(self, row):
        if 'cells' in row:
            self.visits[tuple(zip(*row['cells']))] += 1
        if 'side' in row:
            self.counts[row['side']] += 1

    def _front(self, mask, component, mode, scale, depth, reach):
        # Directed edges go from metal to empty space. Reverse for removal.
        edges = []
        for direction, (dy, dx) in enumerate(DIRECTIONS):
            frontier = component & ~np.roll(mask, (-dy, -dx), axis=(0, 1))
            for y, x in np.argwhere(frontier).tolist():
                out = y+dy, x+dx
                if out in self.allowed or ((y,x) in self.allowed and
                                           0 <= out[0] < mask.shape[0] and 0 <= out[1] < mask.shape[1]):
                    edges.append(((y,x), out, direction))
        self.rng.shuffle(edges)
        edges.sort(key=lambda e: self.visits[e[1]])
        pools = {}
        seen = set()
        for inside, outside, direction in edges[:24]:
            for removing in (False, True):
                origin, heading = (outside, (direction+2) % 4) if removing else (inside, direction)
                for kind, points in _shapes(origin, heading, scale, reach):
                    group = set(points)
                    if mode == 'ud':
                        group.update((mask.shape[0]-1-r,c) for r,c in points)
                    if not group <= self.allowed:
                        continue
                    key = tuple(sorted(group))
                    if key in seen or any(bool(mask[p]) != removing for p in key):
                        continue
                    seen.add(key)
                    pools.setdefault((kind, removing), []).append(key)

        # Spread the batch out even before the first trial. Only record actual
        # evaluations in visits. At equal cost prefer deeper empty space.
        reserved = set()

        def priority(group):
            cost = sum(int(self.visits[p]) + (p in reserved) for p in group) / len(group)
            return cost, -max(depth[p] for p in group), -len(group)

        valid = []
        for (kind, removing), options in pools.items():
            for group in sorted(options, key=priority)[:6]:
                if self._legal(mask, group):
                    valid.append((group, ('remove_' if removing else '') + kind))
                    reserved.update(group)
                    break
        if valid:
            offset = self.round % len(valid)
            valid = valid[offset:] + valid[:offset]
        return valid

    def _legal(self, mask, group):
        changed = mask.copy()
        changed[tuple(zip(*group))] ^= True
        return self.topology.inspect(changed).valid

    def proposals(self, mask, mode, scale, *, extended=False):
        reach = min(64, max(mask.shape)//2) if extended else 0
        labels, _ = label(mask)
        ports = [set(labels.ravel()[list(pin)]) - {0}
                 for pin in (self.topology.left, self.topology.right)]
        if not all(ports):
            return []
        depth = distance_transform_edt(~mask)
        if ports[0] & ports[1]:
            shared = np.isin(labels, list(ports[0] | ports[1]))
            moves = self._front(mask, shared, mode, scale, depth, reach)
            self.round += 1
            return [(group, 'shared', kind) for group, kind in moves]
        streams = [self._front(mask, np.isin(labels, list(port)), mode, scale, depth, reach) for port in ports]
        self.round += 1
        first = int(self.counts['P1'] > self.counts['P2'])
        batch = []
        for pair in zip_longest(*streams):
            for index in (first, 1-first):
                if pair[index]:
                    group, kind = pair[index]
                    batch.append((group, 'P'+str(index+1), kind))
            if len(batch) >= 16:
                break
        # Joint steps can succeed even when each individual change loses score.
        first_cells = {cell for group, _, _ in batch[:2] for cell in group}

        def fresh(pair):
            return sum(p not in first_cells for group, _ in pair for p in group)

        for a, b in sorted(zip(*streams), key=fresh, reverse=True):
            group = tuple(sorted(set(a[0]) | set(b[0])))
            if len(group) <= 32 and len(group) == len(a[0])+len(b[0]) and self._legal(mask, group):
                batch.insert(2, (group, 'both', 'joint'))
                break
        return batch
