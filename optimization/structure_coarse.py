"""Build a bounded set of legal coarse moves for a frozen incumbent."""
from itertools import islice

import numpy as np
from scipy.ndimage import binary_dilation

from optimization.branch_moves import branch_candidates
from optimization.physics_maps import maps
from optimization.physics_moves import proposals


def candidates(mask, space, mode, scale, blocks, oracle, ghz, target):
    if scale == 4:
        stream = branch_candidates(mask, space, mode)
    else:
        fields = maps(oracle, ghz, target, space.visits, base=mask, topology=space.topology)
        stream = proposals(mask, space, mode, fields, coupling_only=True)
    unique = set()
    moves = []
    for name, trial in islice(stream, 24):
        key = np.packbits(trial).tobytes()
        if key not in unique:
            unique.add(key)
            moves.append((name,trial))
    # Prefer low-rank forks while retaining large moves from distinct families.
    moves.sort(key=lambda item: np.count_nonzero(item[1] != mask) > 48)
    first = {}
    for name,trial in moves:
        first.setdefault(name,trial)
    rest = [(name,m) for name,m in moves if first[name] is not m]
    moves = (list(first.items()) + rest)[:6]
    if not moves:
        return []
    # One block per six structured moves. Fill unused slots on dense layouts.
    for i in space.rng.permutation(len(blocks)):
        trial = mask.copy()
        trial[tuple(zip(*blocks[i]))] ^= True
        if np.packbits(trial).tobytes() not in unique and space.topology.inspect(trial).valid:
            moves.append(('block',trial))
            if len(moves) == 7:
                break
    return moves


def neighbourhood(base, trial, groups):
    zone = binary_dilation(base != trial, iterations=3)
    return [group for group in groups if any(zone[p] for p in group)]
