"""Geometry-diverse MAP-Elites archive with multi-scale binary structure moves."""
import numpy as np

from optimization.genetic import Population


class MapElites(Population):
    """One original-score elite per metal-density / vertical-spread bin."""
    def __init__(self, shape, cells, rng, bins=6):
        super().__init__(shape, cells, rng, bins*bins)
        self.bins = bins
        self.archive = {}

    def descriptor(self, mask):
        metal = np.asarray(mask, bool) & self.allowed
        density = float(metal.sum()/self.allowed.sum())
        rows = np.argwhere(metal)[:, 0]
        spread = float(2*np.std(rows)/max(1, mask.shape[0]-1)) if len(rows) else 0.
        return density, spread

    def bin_key(self, descriptor):
        return tuple(min(self.bins-1, max(0, int(v*self.bins))) for v in descriptor)

    def offer(self, mask, metrics, scattering):
        descriptor = self.descriptor(mask)
        key = self.bin_key(descriptor)
        old = self.archive.get(key)
        if old is None or tuple(metrics['rank']) < tuple(old['metrics']['rank']):
            self.archive[key] = dict(mask=np.array(mask, bool, copy=True), metrics=dict(metrics),
                                     scattering=np.array(scattering, copy=True),
                                     descriptor=descriptor, bin=key)
            self.members = [(tuple(r['metrics']['rank']), r['mask'])
                            for _, r in sorted(self.archive.items())]

    def _parent(self):
        # Uniform occupied-bin sampling gives unusual structures a chance to reproduce.
        return self.members[int(self.rng.integers(len(self.members)))][1]

    def front(self):
        return [dict(r, mask=r['mask'].copy()) for _, r in sorted(self.archive.items())]

    def child(self):
        if self.rng.random() < .25:
            return super().child()
        rng = self.rng
        parent = self._parent()
        result = parent.copy()
        h, w = result.shape
        r, c = np.argwhere(self.allowed)[int(rng.integers(self.allowed.sum()))]
        size = int(rng.choice((5, 10, 15)))
        r0, c0 = max(0, int(r)-size//2), max(0, int(c)-size//2)
        sl = np.s_[r0:min(h, r0+size), c0:min(w, c0+size)]
        operator = str(rng.choice(('patch_redraw', 'slot_cut', 'long_branch',
                                   'patch_shift', 'patch_exchange')))
        if operator == 'patch_redraw':
            result[sl] = rng.random(result[sl].shape) < rng.uniform(.2, .8)
        elif operator in ('slot_cut', 'long_branch'):
            # Long strips alter slots or resonating branches in one transaction.
            length = int(rng.integers(5, max(6, max(h, w)+1)))
            width = int(rng.integers(1, 4))
            strip = (np.s_[int(r):min(h, r+length), int(c):min(w, c+width)]
                     if rng.random() < .5 else
                     np.s_[int(r):min(h, r+width), int(c):min(w, c+length)])
            result[strip] = operator == 'long_branch'
        elif operator == 'patch_shift':
            patch = np.zeros_like(result)
            patch[sl] = parent[sl] & self.allowed[sl]
            coords = np.argwhere(patch)
            dy, dx = rng.integers(-size, size+1, size=2)
            targets = coords + (dy, dx)
            if len(coords) and all(0 <= y < h and 0 <= x < w and self.allowed[y, x]
                                   for y, x in targets):
                result[patch] = False
                result[tuple(targets.T)] = True
        else:
            result[sl] = self._parent()[sl]
        result = np.where(self.allowed, result, parent)
        changed = np.argwhere(result != parent).tolist()
        return result, dict(operator='map_'+operator, mutation_cells=changed, scale=size)
