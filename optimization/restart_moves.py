"""Reproducible clustered/global perturbations; no solver or GUI dependencies."""
import numpy as np


RANGES = ((4, 8), (12, 20), (24, 40))


def perturb(mask, cells, rng, level, style='clustered'):
    """Flip distinct allowed cells: about 70% in small patches, 30% anywhere."""
    allowed = set(cells)
    if style != 'clustered':
        result = np.array(mask, dtype=bool, copy=True)
        ordered = sorted(allowed)
        r, c = ordered[int(rng.integers(len(ordered)))]
        if style == 'local':
            for i in rng.choice(len(ordered), min(len(ordered), int(rng.integers(1, 4))), replace=False):
                result[ordered[i]] ^= True
        elif style == 'relocate':
            sources = [(y, x) for y in range(r, r+3) for x in range(c, c+3)
                       if (y, x) in allowed and mask[y, x]]
            dr, dc = ((1, 0), (-1, 0), (0, 1), (0, -1))[int(rng.integers(4))]
            targets = [(y+dr, x+dc) for y, x in sources]
            if all(p in allowed for p in targets):
                for p in sources:
                    result[p] = False
                for p in targets:
                    result[p] = True
        elif style == 'reseed_patch':
            for y in range(r, r+int(rng.integers(3, 6))):
                for x in range(c, c+3):
                    if (y, x) in allowed:
                        result[y, x] = rng.random() < .5
        else:
            raise ValueError('Unknown restart operator')
        return result, tuple(tuple(map(int, p)) for p in np.argwhere(result != mask))
    low, high = RANGES[min(level, len(RANGES)-1)]
    count = min(len(allowed), int(rng.integers(low, high+1)))
    clustered = round(.7*count)
    chosen = set()
    while len(chosen) < clustered:
        available = sorted(allowed-chosen)
        r, c = available[int(rng.integers(len(available)))]
        size = int(rng.integers(2, 4))
        patch = sorted({(y, x) for y in range(r, r+size) for x in range(c, c+size)}
                       & allowed - chosen)
        for i in rng.permutation(len(patch)):
            chosen.add(patch[i])
            if len(chosen) == clustered:
                break
    remaining = sorted(allowed-chosen)
    if count > len(chosen):
        chosen.update(remaining[i] for i in rng.choice(len(remaining), count-len(chosen), replace=False))
    move = tuple(sorted(chosen))
    result = np.array(mask, dtype=bool, copy=True)
    if move:
        index = tuple(zip(*move))
        result[index] = ~result[index]
    return result, move
