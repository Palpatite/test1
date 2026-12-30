"""Field-guided paired geometry changes. All masks are private proposals."""
from collections import deque
from itertools import islice, tee
import numpy as np
from scipy.ndimage import binary_dilation, convolve, distance_transform_edt, label, maximum_filter

from optimization.macro_dbs import _mirror, seeds


_DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _ranked(area, score, rng, limit):
    points = np.argwhere(area)
    weights = score[area]
    order = np.lexsort((rng.random(len(points)), -weights))
    return points[order[:limit]].tolist()


def _line(start, end):
    """Manhattan arm ending horizontally."""
    y, x = start
    r, c = end
    return ([(i, x) for i in range(min(y, r), max(y, r)+1) if i != y] +
            [(r, j) for j in range(min(x, c), max(x, c)+1) if j != x])


def _detour(base, start, end):
    """Internal pixels of an existing shortest metal path between bridge ends."""
    queue = deque([start])
    parent = {start: None}
    h, w = base.shape
    while queue:
        y, x = queue.popleft()
        for dy, dx in _DIRECTIONS:
            p = y+dy, x+dx
            if p == end:
                path = []
                point = y, x
                while point != start:
                    path.append(point)
                    point = parent[point]
                return path
            if 0 <= p[0] < h and 0 <= p[1] < w and p not in parent and base[p]:
                parent[p] = y, x
                queue.append(p)
    return []


def _access_tree(free, roots, other):
    """Reach the blank sector by going around obstacles, never touching the other port."""
    open_cells = free & ~binary_dilation(other)
    h, w = free.shape
    queue = deque(map(tuple, np.argwhere(roots).tolist()))
    parent = dict.fromkeys(queue)
    while queue:
        y, x = queue.popleft()
        for dy, dx in _DIRECTIONS:
            p = y+dy, x+dx
            if 0 <= p[0] < h and 0 <= p[1] < w and open_cells[p] and p not in parent:
                parent[p] = (y,x)
                queue.append(p)
    return parent


def _arm(parent, p):
    path = []
    while parent.get(p) is not None and len(path) <= 55:
        path.append(p)
        p = parent[p]
    return path


def _facing(mask, topology):
    """Number of opposing port edges across one empty cell, in either direction."""
    labs, _ = label(mask)
    a = mask & np.isin(labs, labs.ravel()[list(topology.left)])
    b = mask & np.isin(labs, labs.ravel()[list(topology.right)])
    return sum(np.count_nonzero(~m[:,1:-1] & ((u[:,:-2] & v[:,2:]) | (v[:,:-2] & u[:,2:])))
               for m,u,v in ((mask,a,b), (mask.T,a.T,b.T)))


def _fingers(base, editable, labs, space, fields):
    """Cut the receiving slot and insert the opposite finger in one trial."""
    h, w = base.shape
    sides = np.zeros_like(labs)
    for sign, pins in ((1,space.topology.left),(-1,space.topology.right)):
        sides[base & np.isin(labs, labs.ravel()[list(pins)])] += sign
    if not sides.any():
        return
    score = maximum_filter(fields['p1'] + fields['p2'], size=3)
    for y,x in _ranked((fields['coupling'] == 1) & editable, score, space.rng, 48):
        for dy,dx in _DIRECTIONS:
            def point(i,j):
                return y+i*dy+j*dx, x+i*dx-j*dy

            def inside(p):
                return 0 <= p[0] < h and 0 <= p[1] < w

            root = point(-1,0)
            if not inside(root) or not sides[root]:
                continue
            gap = next((i for i in (1,2,3) if inside(point(i,0)) and base[point(i,0)]), None)
            if gap is None or sides[point(gap,0)] != -sides[root]:
                continue
            for depth in (3,5,4,6):
                # The last cell of the slot stays blank, as do both side walls.
                for width in (2,4,6):
                    start = -(width//2)
                    stop = start + width
                    end = gap + depth - 1
                    if not all(inside(point(i,j)) for i in (0,end) for j in (start-1,stop)):
                        continue
                    added, removed = [], []
                    for i in range(end+1):
                        for j in range(start-1,stop+1):
                            p = point(i,j)
                            if i < end and start <= j < stop:
                                if not base[p]:
                                    added.append(p)
                            elif sides[p] == -sides[root]:
                                removed.append(p)
                    if added and removed and all(editable[p] for p in added+removed):
                        yield added, removed


def _parallel(free, left, right, centre, axis):
    """Extend two approaching tips sideways with an empty one-cell channel."""
    h,w = free.shape
    y,x = centre
    dy,dx = axis
    for sign in (-1,1):
        options = []
        route = set(left+right)
        for step in range(12):
            r,c = y+sign*step*dx, x-sign*step*dy
            a,b = (r-dy,c-dx),(r+dy,c+dx)
            if not all(0 <= i < h and 0 <= j < w and free[i,j] for i,j in (a,b,(r,c))):
                break
            if (r,c) in route:
                break
            route.update((a,b))
            if step in (5,8,11) and len(route) <= 110:
                options.append((sorted(route), []))
        yield from reversed(options)


def _remote_routes(base, free, space, labs, fields):
    depth = distance_transform_edt(~base)
    deep = free & (depth >= 5)
    edges = base & binary_dilation(free)
    ports = []
    for pins, key in ((space.topology.left, 'p1'), (space.topology.right, 'p2')):
        roots = np.isin(labs, labs.ravel()[list(pins)]) & edges
        power = fields[key][roots]
        if not power.size:
            return
        ports.append((np.argwhere(roots), power/(power.max() or 1.)))
    if not deep.any():
        return
    sides = [np.isin(labs, labs.ravel()[list(pins)]) & base
             for pins in (space.topology.left, space.topology.right)]
    if np.any(sides[0] & sides[1]):
        return
    trees = [_access_tree(free, side & edges, other) for side,other in zip(sides,sides[::-1])]
    # Screen reachability before ranking so an enclosed pocket cannot take all slots.
    shared = trees[0].keys() & trees[1].keys()
    if not shared:
        return
    reachable = np.zeros_like(base)
    reachable[tuple(zip(*shared))] = True
    targets = _ranked(deep & reachable, fields['exploration'] + .15*depth/depth.max(),
                      space.rng, 48)
    shorter = []
    for y, x in targets:
        for dy,dx in _DIRECTIONS:
            left = _arm(trees[0], (y-dy,x-dx))
            right = _arm(trees[1], (y+dy,x+dx))
            if 2 <= len(left) <= 55 and 2 <= len(right) <= 55:
                if set(left).isdisjoint(right):
                    yield left, right, (y,x), (dy,dx)
                    if min(len(left),len(right)) >= 3:
                        shorter.append((left[1:],right[1:],None,None))
        arms = []
        for sign, (points, power) in zip((-1, 1), ports):
            end = y, x+sign
            distance = np.abs(points-end).sum(axis=1)
            routes = []
            for i in np.argsort(distance - 6*power)[:32]:
                if not 2 <= distance[i] <= 55 or sign*(points[i, 1]-x) < 1:
                    continue
                route = _line(points[i], end)
                if all(free[p] for p in route):
                    routes.append(route)
                    if len(routes) == 3:
                        break
            arms.append(routes)
        for left in arms[0]:
            for right in arms[1]:
                yield left, right, (y,x), (0,1)
    # If only one corridor reaches the sector, try wider tip spacing as well.
    yield from shorter


def proposals(base, space, mode, maps, *, coupling_only=False):
    """Return up to eight distinct, topology-checked proposals in family order."""
    if not space.allowed or not base.any() or (mode == 'ud' and not np.array_equal(base, base[::-1])):
        return
    editable = np.zeros_like(base)
    editable[tuple(zip(*space.allowed))] = True
    if mode == 'ud':
        editable &= editable[::-1]
    free = editable & ~base
    if not free.any():
        return
    labs, _ = label(base)
    degree = convolve(base.astype(int), [[0,1,0],[1,0,1],[0,1,0]], mode='constant')
    loss = maps['loss']
    hot = _ranked(base & (loss > 0) & binary_dilation(free), loss/(1+degree), space.rng, 48)
    h, w = base.shape

    def inside(y, x):
        return 0 <= y < h and 0 <= x < w

    def widen():
        tips = _ranked(base & editable & (degree == 1), -loss, space.rng, 64)
        for y, x in hot:
            for dy, dx in _DIRECTIONS:
                strip = [(y+dy+i*dx, x+dx+i*dy) for i in (0, -1, 1)
                         if inside(y+dy+i*dx, x+dx+i*dy) and free[y+dy+i*dx, x+dx+i*dy]
                         and base[y+i*dx, x+i*dy]]
                if len(strip) < 2 or (y+dy, x+dx) not in strip:
                    continue
                for r, c in tips:
                    if labs[r, c] == labs[y, x] and abs(r-y)+abs(c-x) > 2:
                        yield strip, [(r, c)]
                        for dr, dc in _DIRECTIONS:
                            p = r+dr, c+dc
                            if inside(*p) and free[p] and p not in strip:
                                yield strip+[p], []

    def couple():
        score = maximum_filter(maps['p1'] + maps['p2'], size=3)
        for band in (1, 2):
            edge = free & (maps['coupling'] == band) & (degree > 0)
            for y, x in _ranked(edge, score, space.rng, 32):
                for dy, dx in _DIRECTIONS:
                    p = y+dy, x+dx
                    if inside(*p) and edge[p]:
                        yield [(y, x), p], []
                yield [(y, x)], []

    def shortcut():
        for y, x in hot:
            for dy, dx in _DIRECTIONS:
                bridge = []
                for k in range(1, 10):
                    r, c = y+k*dy, x+k*dx
                    if not inside(r, c):
                        break
                    if free[r, c]:
                        bridge.append((r, c))
                        continue
                    if bridge and labs[r, c] == labs[y, x]:
                        path = _detour(base, (y, x), (r, c))
                        trim = [p for p in path if editable[p] and degree[p] == 2]
                        if trim:
                            yield bridge, trim
                            yield bridge, [max(trim, key=lambda p: loss[p])]
                        yield bridge, []
                    break

    seen = {np.packbits(base).tobytes()}

    initial_edges = _facing(base,space.topology)

    def legal(name, choices):
        for attempt, (added, removed) in enumerate(choices):
            if attempt >= 256:
                break
            diff = np.zeros_like(base)
            diff[tuple(zip(*(added+removed)))] = True
            trial = base ^ _mirror(diff, mode)
            key = np.packbits(trial).tobytes()
            if key in seen:
                continue
            seen.add(key)
            topology = space.topology.inspect(trial)
            if not topology.valid:
                continue
            if name in ('interdigitate','parallel'):
                if topology.connected or _facing(trial,space.topology) <= initial_edges:
                    continue
            yield name, trial

    def pair(first, second):
        # One of each when possible; a missing family gives its slot to the other.
        count = 0
        for stream in (first,second,first,second):
            item = next(stream, None)
            if item is not None:
                yield item
                count += 1
                if count == 2:
                    return

    if not coupling_only:
        yield from islice(legal('widen', widen()), 2)
    yield from pair(legal('couple', couple()),
                    legal('interdigitate', _fingers(base, editable, labs, space, maps)))
    # Both tip shapes share the two port reachability searches and target order.
    tip_routes, arm_routes = tee(_remote_routes(base, free, space, labs, maps))
    tips = ((left+right, []) for left,right,_,_ in tip_routes)
    arms = (option for left,right,centre,axis in arm_routes if centre is not None
            for option in _parallel(free,left,right,centre,axis))
    yield from pair(legal('remote', tips), legal('parallel', arms))
    if coupling_only:
        return
    yield from islice(legal('shortcut', shortcut()), 1)
    for trial in seeds(base, space, mode, 1):
        if (base & ~trial).any() and np.packbits(trial).tobytes() not in seen:
            yield 'random', trial
            break


def _old_branch_cuts(base, editable, space, fields):
    """Find old terminal branch sections away from active coupling seams."""
    from optimization.branch_moves import _terminal_paths, _thin
    skeleton = _thin(base)
    paths = list(_terminal_paths(skeleton))
    if not paths:
        return []
    owners = tuple(distance_transform_edt(~skeleton, return_distances=False, return_indices=True))
    seam = binary_dilation(fields['coupling'] == 1, iterations=2)
    joint = np.minimum(fields['p1'], fields['p2'])
    section = np.zeros_like(base)
    single_cuts = []
    for path in paths:
        for length in dict.fromkeys((len(path), 8, 5)):
            section[tuple(zip(*path[:length]))] = True
            cells = [tuple(p) for p in np.argwhere(base & editable & section[owners]).tolist()]
            section.fill(False)
            if 4 <= len(cells) <= 32:
                seam_overlap = sum(bool(seam[p]) for p in cells)
                activity = float(sum(joint[p] for p in cells)) / len(cells)
                single_cuts.append(((seam_overlap, activity, -len(cells)), cells))
                break
    single_cuts.sort(key=lambda item: item[0])
    ordered = [cells for _, cells in single_cuts[:16]]
    combined = list(ordered)
    for i, first in enumerate(ordered[:6]):
        if len(first) >= 12:
            continue
        first_set = set(first)
        for second in ordered[i+1:10]:
            if first_set.isdisjoint(second) and 6 <= len(first) + len(second) <= 36:
                combined.append(first + second)
                break
    return [cut for cut in combined if len(cut) >= 6] or ordered


def macro_proposals(base, space, mode, maps):
    """Macro-scale proposals: pair new coupling arms with old-branch dismantling and skip micro-tweaks."""
    if not space.allowed or not base.any() or (mode == 'ud' and not np.array_equal(base, base[::-1])):
        return
    editable = np.zeros_like(base)
    editable[tuple(zip(*space.allowed))] = True
    if mode == 'ud':
        editable &= editable[::-1]
    free = editable & ~base
    if not free.any():
        return
    min_pixels = max(6, base.size // 300)
    labs, _ = label(base)
    degree = convolve(base.astype(int), [[0,1,0],[1,0,1],[0,1,0]], mode='constant')
    loss = maps['loss']
    hot = _ranked(base & (loss > 0) & binary_dilation(free), loss/(1+degree), space.rng, 48)
    cuts = _old_branch_cuts(base, editable, space, maps)
    h, w = base.shape
    seen = {np.packbits(base).tobytes()}
    initial_edges = _facing(base, space.topology)

    def inside(y, x):
        return 0 <= y < h and 0 <= x < w

    def legal(name, choices, *, require_facing=False, require_cut=0):
        for attempt, (added, removed) in enumerate(choices):
            if attempt >= 256:
                break
            if not added and not removed:
                continue
            diff = np.zeros_like(base)
            diff[tuple(zip(*(added + removed)))] = True
            delta = _mirror(diff, mode)
            if np.count_nonzero(delta) < min_pixels:
                continue
            trial = base ^ delta
            if require_cut and np.count_nonzero(base & ~trial) < require_cut:
                continue
            key = np.packbits(trial).tobytes()
            if key in seen:
                continue
            seen.add(key)
            topology = space.topology.inspect(trial)
            if not topology.valid:
                continue
            if require_facing and (topology.connected or _facing(trial, space.topology) <= initial_edges):
                continue
            yield name, trial

    def with_cuts(options):
        for added, removed in islice(options, 24):
            added_zone = set(added)
            for cut in cuts[:8]:
                extra = [p for p in cut if p not in added_zone and p not in removed]
                if len(extra) >= 6:
                    yield added, list(removed) + extra

    def macro_widen():
        for y, x in hot:
            for dy, dx in _DIRECTIONS:
                strip = [(y+dy+i*dx, x+dx+i*dy) for i in range(-2, 3)
                         if inside(y+dy+i*dx, x+dx+i*dy) and free[y+dy+i*dx, x+dx+i*dy]
                         and base[y+i*dx, x+i*dy]]
                if len(strip) < 3:
                    continue
                comp = labs[y, x]
                for cut in cuts[:10]:
                    same = [p for p in cut if labs[p] == comp]
                    if len(same) >= 4:
                        yield strip, same

    def macro_shortcut():
        for y, x in hot:
            for dy, dx in _DIRECTIONS:
                bridge = []
                for k in range(1, 12):
                    r, c = y+k*dy, x+k*dx
                    if not inside(r, c):
                        break
                    if free[r, c]:
                        bridge.append((r, c))
                        continue
                    if bridge and labs[r, c] == labs[y, x]:
                        path = _detour(base, (y, x), (r, c))
                        trim = [p for p in path if editable[p] and degree[p] == 2]
                        if len(bridge) + len(trim) >= min_pixels:
                            yield bridge, trim
                    break

    tip_a, tip_b, arm_a, arm_b = tee(_remote_routes(base, free, space, labs, maps), 4)
    parallel_raw = (opt for left, right, centre, axis in arm_a if centre is not None
                    for opt in _parallel(free, left, right, centre, axis))
    parallel_plain = (opt for left, right, centre, axis in arm_b if centre is not None
                      for opt in _parallel(free, left, right, centre, axis))
    remote_raw = ((left + right, []) for left, right, _, _ in tip_a)
    remote_plain = ((left + right, []) for left, right, _, _ in tip_b)
    finger_a, finger_b = tee(_fingers(base, editable, labs, space, maps), 2)

    streams = (
        islice(legal('parallel_trim', with_cuts(parallel_raw), require_facing=True, require_cut=6), 2),
        islice(legal('interdigitate_trim', with_cuts(finger_a), require_facing=True, require_cut=6), 1),
        islice(legal('remote_trim', with_cuts(remote_raw), require_cut=6), 1),
        islice(legal('parallel', parallel_plain, require_facing=True), 1),
        islice(legal('interdigitate', finger_b, require_facing=True), 1),
        islice(legal('remote', remote_plain), 1),
        islice(legal('widen', macro_widen(), require_cut=4), 1),
        islice(legal('shortcut', macro_shortcut()), 1),
    )
    emitted = 0
    for group in streams:
        for item in group:
            yield item
            emitted += 1
            if emitted >= 8:
                return
    for trial in seeds(base, space, mode, 1):
        key = np.packbits(trial).tobytes()
        if np.count_nonzero(trial != base) >= min_pixels and (base & ~trial).any() and key not in seen:
            seen.add(key)
            yield 'random', trial
            emitted += 1
            if emitted >= 8:
                return
