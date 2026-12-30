"""Port-rooted random masks for multiscale DBS."""
import numpy as np

GROWTH_STYLES = ('稀疏短支节', '宽带', '块状', '折叠', '不规则团块', '混合')
_STYLE_DENSITIES = ((.19, .25), (.26, .36), (.28, .40), (.21, .31), (.25, .38), (.20, .35))
_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _run_length(line, pos):
    start, stop = pos, pos + 1
    while start and line[start - 1]:
        start -= 1
    while stop < len(line) and line[stop]:
        stop += 1
    return stop - start


def _shape(rng, style):
    """Yield local axial and lateral offsets, with every prefix edge-connected."""
    kind = (style if style < 5 and rng.random() < .55 else
            int(np.searchsorted((15, 35, 55, 75, 90), rng.integers(100), side='right')))
    length = int(rng.integers(8, 17) if rng.random() < .06 else rng.integers(2, 9))
    if kind == 2:
        length = int(rng.integers(2, 6))
    width = int(rng.integers(2, 5)) if kind in (1, 2) else 1
    if kind == 0 and rng.random() < .45:
        width = 2
    if kind == 4:
        # Accrete cells from random neighbours of the current cluster.
        points = [(1, 0)]
        yield points[0]
        for _ in range(4*length):
            i, j = points[rng.integers(len(points))]
            di, dj = _DIRECTIONS[rng.integers(4)]
            point = i+di, j+dj
            if point not in points:
                points.append(point)
                yield point
        return
    for i in range(1, length+1):
        for j in range(width):
            yield i, j
    if kind == 3:
        turn = int(rng.integers(2, 7))
        for j in range(1, turn+1):
            yield length, j
        if rng.random() < .5:
            for i in range(length-1, 0, -1):
                yield i, turn
    elif kind == 5:
        for sign in (-1, 1):
            for j in range(1, int(rng.integers(3, 7))):
                yield length//2, sign*j


def _path(mask, port, end, join, mirror, rng):
    """Move towards the split in short runs. Only a required DC path shares an endpoint row."""
    y, x = port
    h = len(mask)
    mask[y,x] = True
    if mirror:
        mask[min(y, h-1-y):max(y, h-1-y)+1,x] = True
    while x != end:
        step = min(abs(end-x), int(rng.integers(2, 7)))
        col = x + (step if x < end else -step)
        mask[y,min(x,col):max(x,col)+1] = True
        x = col
        if x == end:
            break
        shift = int(rng.integers(1, min(6, h//3+2)))
        row = y + (shift if rng.random() < .5 else -shift)
        if not 0 <= row < h:
            row = min(h-1, max(0, 2*y-row))
        mask[min(y,row):max(y,row)+1,x] = True
        y = row
    if join is not None:
        mask[min(y,join):max(y,join)+1,x] = True
    if mirror:
        mask |= mask[::-1]


def _extend(mask, bounds, target, mirror, rng, style, topology):
    h = len(mask)
    lo, hi = bounds
    for _ in range(4*target):
        rows, cols = np.nonzero(mask[:,lo:hi])
        remaining = target-len(rows)
        if remaining <= 0:
            return
        index = rng.integers(len(rows))
        y, x = int(rows[index]), lo+int(cols[index])
        dy, dx = _DIRECTIONS[rng.integers(4)]
        if not (0 <= y+dy < h and lo <= x+dx < hi) or mask[y+dy,x+dx]:
            continue
        sign = 1 if rng.random() < .5 else -1
        trial = mask.copy()
        for i, j in _shape(rng, style):
            a, b = y+i*dy+j*dx*sign, x+i*dx-j*dy*sign
            if not (0 <= a < h and lo <= b < hi):
                break
            remaining -= int(not trial[a,b])
            trial[a,b] = True
            if mirror:
                remaining -= int(not trial[h-1-a,b])
                trial[h-1-a,b] = True
            if remaining <= 0:
                break
        # Penalize shapes that newly create or lengthen a long straight run on any touched row/column.
        added_r, added_c = np.nonzero(trial & ~mask)
        if not len(added_r):
            continue
        grown_runs = [0]
        for r, c in zip(map(int, added_r), map(int, added_c)):
            rv = _run_length(trial[:, c], r)
            if rv > max(_run_length(mask[:, c], r - 1) if r else 0,
                        _run_length(mask[:, c], r + 1) if r + 1 < h else 0):
                grown_runs.append(rv)
            rh = _run_length(trial[r], c)
            if rh > max(_run_length(mask[r], c - 1) if c else 0,
                        _run_length(mask[r], c + 1) if c + 1 < trial.shape[1] else 0):
                grown_runs.append(rh)
        run = max(grown_runs)
        if run > 12 and rng.random() > 12/run**1.4:
            continue
        if not topology.diagonal_count(trial):
            mask[:] = trial


def dual_growth(topology, rng, mode, style=0):
    """Build both skeletons first so diagonal checks always include the other side."""
    h, w = topology.shape
    left = divmod(topology.left[len(topology.left)//2], w)
    right = divmod(topology.right[len(topology.right)//2], w)
    span = right[1]-left[1]+1
    connected = topology.require_connected is True
    if span < (2 if connected else 3):
        raise ValueError('双端生长需要足够的端口间距，请更换尺寸或起点')
    gap = 0 if connected else int(rng.integers(1, min(3, span-2)+1))
    length = span-gap
    split = left[1] + int(np.clip(round(length*rng.uniform(.4,.6)), 1, length-1))
    mirror = mode == 'ud'
    if not connected:
        join = None
    elif mirror and h >= 12:
        band = min(4, h // 6)
        join = int(rng.integers(h // 2 - band, (h + 1) // 2 + band))
    else:
        join = int(rng.integers(h // 3, h - h // 3))
    mask = np.zeros((h,w), bool)
    _path(mask, left, split-1, join, mirror, rng)
    _path(mask, right, split+gap, join, mirror, rng)
    style %= len(GROWTH_STYLES)
    lo_d, hi_d = _STYLE_DENSITIES[style]
    density = rng.uniform(lo_d, hi_d)
    left_share = rng.uniform(.45, .55)
    for (lo, hi), share in zip(((0,split), (split+gap,w)), (left_share, 1. - left_share)):
        area = h*(hi-lo)
        base_count = int(mask[:, lo:hi].sum())
        target = min(max(base_count, int(.40*area)),
                     max(round(density*h*w*share), base_count + round(.07*area)))
        _extend(mask, (lo,hi), target, mirror, rng, style, topology)
    return mask


def dual_candidates(topology, rng, mode, count, running, *, start_style=0):
    """Supply distinct valid draws with extra attempts for caller-side filtering."""
    seen = set()
    for _ in range(20*count):
        if running and not running():
            return
        style = (start_style+len(seen)) % len(GROWTH_STYLES)
        mask = dual_growth(topology, rng, mode, style)
        key = np.packbits(mask).tobytes()
        if key not in seen and topology.inspect(mask).valid:
            seen.add(key)
            yield mask
