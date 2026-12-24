"""Topology-checked evolutionary moves for the pixel optimizer."""
import numpy as np
from scipy.ndimage import binary_dilation
from optimization.filter_target import target_from


ADJACENT = ((0, 1), (1, 0), (0, -1), (-1, 0))
CROSS = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]


class BottleneckWatch:
    def __init__(self, ghz, scattering, improvement=.10, target=None, scoring_mode='all'):
        f = np.asarray(ghz, float)
        target = target_from(target)
        self.scoring_mode = scoring_mode
        self.pass_indices = np.flatnonzero([target.is_passband(x) for x in f])
        self.stop_indices = np.flatnonzero([any(a-1e-8<=x<=b+1e-8 for a,b in target.stopbands) for x in f])
        if scoring_mode == 'lower_stop_s21':
            a, b = target.stopbands[0]
            self.stop_indices = np.flatnonzero((f >= a-1e-8) & (f <= b+1e-8))
        probes, self.channels = target.probes
        self.indices = np.abs(f[:, None]-probes).argmin(axis=0)
        self.frequencies = f[self.indices if scoring_mode == 'all' else self.stop_indices if 'stop_' in scoring_mode else self.pass_indices].tolist()
        self.improvement = improvement
        self.last = 0
        self.best = self.db(scattering)

    def db(self, scattering):
        if self.scoring_mode != 'all':
            mode=self.scoring_mode
            channel = 0 if mode.endswith('s11') else 1
            indices=self.stop_indices if 'stop_' in mode else self.pass_indices
            values = 20*np.log10(np.maximum(np.abs(scattering[indices, channel, 0]), 1e-15))
            return np.array([values.max() if mode in ('pass_s11','stop_s21','lower_stop_s21') else -values.min()])
        values = scattering[self.indices, self.channels, 0]
        return 20*np.log10(np.maximum(np.abs(values), 1e-15))

    def update(self, scattering, evaluation):
        candidate = self.db(scattering)
        improved = candidate <= self.best-self.improvement
        if improved.any():
            self.last = evaluation
            self.best[improved] = candidate[improved]


class Population:
    """Elitist selection, patch crossover and contiguous branch add/remove."""
    def __init__(self, shape, cells, rng, size):
        self.allowed = np.zeros(shape, bool)
        self.allowed[tuple(zip(*cells))] = True
        self.rng = rng
        self.size = size
        self.members = []
        self.seen = set()

    def remember(self, mask):
        key = np.packbits(mask).tobytes()
        if key in self.seen:
            return False
        self.seen.add(key)
        return True

    def offer(self, mask, rank):
        mask = np.asarray(mask, bool)
        if any(np.array_equal(mask, existing) for _, existing in self.members):
            return
        pool = sorted([*self.members, (rank, mask.copy())], key=lambda ent: ent[0])
        # Preserve the best score, then retain geometrically different parents.
        selected = [pool.pop(0)]
        while pool and len(selected) < self.size:
            distances = [min(np.count_nonzero(item[1] != old[1]) for old in selected) for item in pool]
            index = max(range(len(pool)), key=lambda i: (distances[i], -i))
            selected.append(pool.pop(index))
        self.members = sorted(selected, key=lambda ent: ent[0])

    def _parent(self):
        if self.rng.random() < .4:
            return self.members[int(self.rng.integers(len(self.members)))][1]
        choices = self.rng.integers(len(self.members), size=2)
        return self.members[int(min(choices))][1]

    def replacement(self, mask):
        """Relocate a patch in one transaction: removal and addition happen together."""
        rng = self.rng
        result = mask.copy()
        possible = np.argwhere(mask & self.allowed)
        if not len(possible):
            return result
        y, x = possible[int(rng.integers(len(possible)))]
        radius = int(rng.integers(1, 4))
        r0, r1 = max(0, y-radius), min(mask.shape[0], y+radius+1)
        c0, c1 = max(0, x-radius), min(mask.shape[1], x+radius+1)
        source = np.zeros_like(mask)
        source[r0:r1, c0:c1] = mask[r0:r1, c0:c1] & self.allowed[r0:r1, c0:c1]
        dy, dx = ADJACENT[int(rng.integers(4))]
        distance = int(rng.integers(1, 4))
        targets = [(r+dy*distance, c+dx*distance) for r, c in np.argwhere(source)]
        if not all(0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and self.allowed[r, c]
                   for r, c in targets):
            return result
        result[source] = False
        for p in targets:
            result[p] = True
        return result

    def child(self):
        rng = self.rng
        mask = self._parent().copy()
        if rng.random() < .35:
            result = self.replacement(mask)
            changed = np.argwhere(result != mask)
            return result, dict(operator='patch_relocation', mutation_cells=changed.tolist())
        crossed = False
        if len(self.members) > 1 and rng.random() < .65:
            donor = self.members[int(rng.integers(len(self.members)))][1]
            locus = np.argwhere((mask != donor) & self.allowed)
            if len(locus):
                r, c = locus[int(rng.integers(len(locus)))]
                radius = int(rng.integers(2, 6))
                sl = np.s_[max(0, r-radius):r+radius+1, max(0, c-radius):c+radius+1]
                mask[sl] = np.where(self.allowed[sl], donor[sl], mask[sl])
                crossed = True
        adding = bool(rng.integers(2))
        frontier = ~mask & binary_dilation(mask, structure=CROSS) if adding else mask
        possible = np.argwhere(frontier & self.allowed)
        changed = []
        if len(possible):
            selected = {tuple(map(int, possible[int(rng.integers(len(possible)))]))}
            for _ in range(int(rng.integers(4, 12))):
                boundary = sorted({(r+dr, c+dc) for r, c in selected for dr, dc in ADJACENT
                                   if 0 <= r+dr < mask.shape[0] and 0 <= c+dc < mask.shape[1]}
                                  - selected)
                eligible = [p for p in boundary if self.allowed[p] and mask[p] != adding]
                if not eligible:
                    break
                selected.add(eligible[int(rng.integers(len(eligible)))])
            if len(selected) >= 2:
                changed = sorted(selected)
                for p in changed:
                    mask[p] = adding
        return mask, dict(operator='crossover+mutation' if crossed and changed else (
            'crossover' if crossed else 'mutation'), mutation_cells=[list(p) for p in changed])
