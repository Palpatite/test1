"""Coupling-first initial masks for ordinary two-port pixel grids."""
import numpy as np

from optimization.growth import dual_candidates

TREE_STYLES = ('长短混合树一', '长短混合树二', '叉指交错树一', '叉指交错树二', '折返嵌套树', '自由生长树')


def _arms(half, rng, style, a, b, banks):
    """Draw from the outside toward the feed row. Return the root of each comb."""
    gap = rng.integers(1, 3) if len(half) >= 15 else 1
    fingers = (2, 2, 3, 4, 4, 2)[style]
    thick = rng.integers(1, 3) if len(half) >= 20 else 1
    extent = fingers * thick + (fingers-1) * gap
    y = rng.integers(1, len(half)-extent-2)
    rows = y + np.arange(fingers) * (thick+gap)
    lo, hi = banks
    if style == 4:
        # Outer U opens right. Inner return joins the right bank on one leg only.
        half[rows[0]:rows[0]+thick, lo:b] = True
        half[rows[3]:rows[3]+thick, lo:b] = True
        half[rows[1]:rows[1]+thick, a:hi+1] = True
        half[rows[2]:rows[2]+thick, a:b] = True
        half[rows[1]:rows[2]+thick, a:a+thick] = True
        return rows[0], rows[1]
    first = style % 2 if style != 5 else rng.integers(2)
    for i, row in enumerate(rows):
        if (i+first) % 2:
            half[row:row+thick, a:hi+1] = True
        else:
            half[row:row+thick, lo:b] = True
    return rows[first], rows[1-first]


def _branches(side, bank, rng, style):
    """Local x increases away from a port, local y increases toward the feed."""
    if style == 5:
        # Walk outward in random runs. Occasional offshoots stop before the bank.
        for x in rng.choice(np.arange(2, bank-1), size=2, replace=False):
            y = len(side)-1
            for _ in range(rng.integers(2, 6)):
                tip = max(1, y-rng.integers(2, 7))
                side[tip:y+1, x] = True
                end = np.clip(x+rng.integers(-5, 6), 1, bank-2)
                side[tip, min(x, end):max(x, end)+1] = True
                if rng.random() < .7:
                    x = end
                y = tip
                if y == 1:
                    break
        return
    if bank < 9:
        # Compact boards only fit one fork on each side of the feed row.
        tip = rng.integers(1, len(side)-3)
        side[tip:, 2] = True
        side[tip, 2:bank-1] = True
        return
    near = rng.integers(2, max(3, bank//3))
    far = rng.integers(max(near+3, bank//2), bank-2)
    short = rng.integers(len(side)//2, len(side)-3)
    long = rng.integers(1, len(side)//2-1)
    if style % 2:
        long, short = short, long
    for x, tip, direction in ((near, long, 1), (far, short, -1)):
        width = rng.integers(1, 3)
        side[tip:, x:x+width] = True
        # Turn or fork toward the open lane, keeping clearance to the next limb.
        room = far-near-2
        reach = rng.integers(1, room+1)
        fork = tip if rng.random() < .55 else rng.integers(tip, len(side)-2)
        end = x + direction*reach
        side[fork, min(x, end):max(x, end)+1] = True
        if reach >= 3 and rng.random() < .55:
            side[fork:min(fork+rng.integers(2, 6), len(side)-2), end] = True


def _tree(topology, rng, mode, style):
    h, w = topology.shape
    mask = np.zeros((h, w), bool)
    mid = h//2
    halves = [mask[:mid]]
    if mode != 'ud':
        halves.append(mask[::-1][:mid])
    widths = rng.integers(2, 4, size=2)
    plans = []
    for half in halves:
        overlap = rng.integers(6, min(12, w-19)+1)
        a = np.clip(w//2 - overlap//2 + rng.integers(-1, 2), 9, w-9-overlap)
        b = a + overlap
        banks = (max(7, a-rng.integers(2, 5)), min(w-8, b-1+rng.integers(2, 5)))
        roots = _arms(half, rng, style, a, b, banks)
        plans.append((half, banks, roots))

    for half, banks, roots in plans:
        for view, x, root, width in zip((half, half[:, ::-1]),
                                         (banks[0], w-1-banks[1]), roots, widths):
            view[root:, x-width+1:x+1] = True
            view[-1, :x+1] = True
            _branches(view, x-width+1, rng, style)
        if topology.require_connected is True:
            half[-2, banks[0]:banks[1]+1] = True
    if mode == 'ud':
        mask |= mask[::-1]
    if h % 2:
        mask[mid] = mask[mid-1] | mask[mid+1]
    return mask


def supports_tree(topology):
    """Check grid size and edge access before assigning tree style labels."""
    h, w = topology.shape
    midrows = {(h-1)//2, h//2}
    return (not topology.has_bv and h >= 25 and w >= 25 and
            any(r*w in topology.left for r in midrows) and
            any(r*w+w-1 in topology.right for r in midrows))


def tree_candidates(topology, rng, mode, count, running, *, start_style=0):
    """Cycle styles on accepted draws, leaving extra attempts for caller filtering."""
    if mode not in ('none', 'ud') or not supports_tree(topology):
        yield from dual_candidates(topology, rng, mode, count, running, start_style=start_style)
        return
    seen = set()
    for _ in range(20*count):
        if running and not running():
            return
        style = (start_style+len(seen)) % len(TREE_STYLES)
        mask = _tree(topology, rng, mode, style)
        key = np.packbits(mask).tobytes()
        if key not in seen and topology.inspect(mask).valid:
            seen.add(key)
            yield mask
