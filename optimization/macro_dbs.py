"""Directed empty-space growth and isolated tuning on cumulative PNGF previews."""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


def _mirror(mask, mode):
    return mask | mask[::-1] if mode == 'ud' else mask


def _routes(start, end):
    """Two Manhattan routes, followed by folded ends in the empty region."""
    distance = sum(abs(a-b) for a,b in zip(start, end))
    if distance > 55:
        # Leave room for the return arm. Continue towards remote targets in stages.
        end = [a + int((b-a)*55/distance) for a,b in zip(start,end)]
    for axis in (0, 1):
        point = list(start)
        path = []
        for k in (axis, 1-axis):
            while point[k] != end[k]:
                point[k] += 1 if end[k] > point[k] else -1
                path.append(tuple(point))
        if len(path) < 3:
            continue
        dy, dx = (a-b for a,b in zip(path[-1], path[-2]))
        for sign in (1,-1):
            y, x = end
            turn = [(y+sign*i*dx, x-sign*i*dy) for i in (1,2,3)]
            y, x = turn[-1]
            yield path + turn + [(y-i*dy,x-i*dx) for i in range(1, min(7,len(path)//2))]
        yield path


def _cut(mask, grown, editable, topology, mode, rng):
    """Trim an old tip or boundary segment while retaining the new connection."""
    edge = mask & editable & binary_dilation(~mask)
    points = np.argwhere(edge).tolist()
    rng.shuffle(points)
    # Prefer free ends, then try exposed edges of wider conductors.
    padded = np.pad(mask.astype(int), 1)
    neighbours = (padded[2:,1:-1]+padded[:-2,1:-1]+padded[1:-1,2:]+padded[1:-1,:-2])
    points.sort(key=lambda p: neighbours[tuple(p)])
    for y,x in points[:24]:
        for dy,dx in ((1,0),(0,1),(-1,0),(0,-1)):
            strip = [(y+i*dy,x+i*dx) for i in range(3)]
            if not all(0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and edge[r,c]
                       for r,c in strip):
                continue
            cut = np.zeros_like(mask)
            cut[tuple(zip(*strip))] = True
            changed = grown & ~_mirror(cut, mode)
            if topology.inspect(changed).valid:
                return changed


def seeds(mask, space, mode, cycle):
    """Rotate through deep targets in four sectors, rooted on either port."""
    editable = np.zeros_like(mask)
    if not space.allowed:
        return
    editable[tuple(zip(*space.allowed))] = True
    if mode == 'ud':
        editable &= editable[::-1]
    depth = distance_transform_edt(~mask)
    components, _ = label(mask)
    pins = list(space.topology.left) + list(space.topology.right)
    roots = np.isin(components, list(set(components.ravel()[pins]) - {0}))
    anchors = np.argwhere(roots & binary_dilation(~mask))
    if not len(anchors):
        return
    h,w = mask.shape
    yy,xx = np.indices(mask.shape)
    sector = 2*(yy >= h//2) + (xx >= w//2)
    seen = set()
    for offset in range(4):
        area = (sector == (cycle+offset)%4) & editable & (depth >= 2)
        if not area.any():
            continue
        # Sample among deep cells so that failed corners do not repeat forever.
        targets = np.argwhere(area & (depth >= .72 * depth[area].max()))
        target = targets[space.rng.integers(len(targets))].tolist()
        distances = np.abs(anchors-target).sum(axis=1)
        choices = np.argsort(distances + space.rng.random(len(anchors))*4)
        for start in anchors[choices[:18]].tolist():
            for route in _routes(start, target):
                if not all(0 <= y < h and 0 <= x < w and editable[y,x] and not mask[y,x]
                           for y,x in route):
                    continue
                change = np.zeros_like(mask)
                change[tuple(zip(*route))] = True
                grown = mask | _mirror(change, mode)
                key = np.packbits(grown).tobytes()
                if key in seen or not space.topology.inspect(grown).valid:
                    continue
                seen.add(key)
                rebuilt = _cut(mask, grown, editable, space.topology, mode, space.rng)
                if rebuilt is not None and cycle % 2:
                    yield rebuilt
                yield grown
                if rebuilt is not None and not cycle % 2:
                    yield rebuilt
                break
            else:
                continue
            break


def relax(base, seed, space, mode, evaluate, stopped, budget, radii=(2,4)):
    """Cold-start a private local search. No mutation of the incumbent or seed."""
    if stopped() or budget < 1:
        return None
    rank = evaluate(seed, 'reconstruct' if (base & ~seed).any() else 'grow', 0)
    if rank is None:
        return None
    local = seed
    added = seed & ~base
    protected = added & (distance_transform_edt(~base) >= 2)
    seen = {np.packbits(seed).tobytes(), np.packbits(base).tobytes()}
    used = 1
    for radius in radii:
        zone = binary_dilation(seed ^ base, iterations=radius) if radius else np.ones_like(base)
        if radius == 2:
            zone &= ~protected & ~base
        cells = [p for p in map(tuple, np.argwhere(zone).tolist()) if p in space.allowed]
        space.rng.shuffle(cells)
        # Limit the first pass; then unlock the coupling edges and old metal locally.
        cap = min(budget, 50) if radius == 2 else budget
        while used < cap and not stopped():
            improved = False
            for y,x in cells:
                if used >= cap or stopped():
                    break
                group = {(y,x)}
                if mode == 'ud':
                    group.add((base.shape[0]-1-y,x))
                if not group <= space.allowed:
                    continue
                trial = local.copy()
                trial[tuple(zip(*group))] ^= True
                key = np.packbits(trial).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if not space.topology.inspect(trial).valid:
                    continue
                result = evaluate(trial, 'relax', used)
                used += 1
                if result is not None and result < rank:
                    local, rank = trial, result
                    improved = True
            if not improved:
                break
    return local


def guided_seeds(policy, mode, base, best, oracle, index):
    """Use the live fields, then fill vacant slots with survivors and sector growth."""
    from optimization.physics_maps import maps
    from optimization.physics_moves import proposals
    from itertools import chain

    space = policy.spatial
    fields = maps(oracle, best.get('sample_ghz', ()), policy.config.target,
                  space.visits, base=base, topology=space.topology)
    candidates = chain(proposals(base, space, mode, fields),
                       (('survivor', m) for m in policy.active.contenders),
                       (('sector', m) for m in seeds(base, space, mode, index)))
    seen = {np.packbits(base).tobytes()}
    for source, mask in candidates:
        key = np.packbits(mask).tobytes()
        if key in seen or not space.topology.inspect(mask).valid:
            continue
        if mode == 'ud' and not np.array_equal(mask, mask[::-1]):
            continue
        if any(cell not in space.allowed for cell in map(tuple, np.argwhere(mask != base))):
            continue
        seen.add(key)
        yield source, mask


def _promote(pool, count, size):
    """Keep the leader and reserve one slot for a distinct alternative through L3."""
    pool.sort(key=lambda item: item[0])
    finalists = pool[:count]
    if len(pool) > count:
        leader = pool[0][1]
        def distance(item):
            return int(np.count_nonzero(item[1] != leader))
        diverse = [item for item in pool[1:] if distance(item) >= max(2, size//200)]
        if diverse:
            alternative = max(diverse, key=lambda item: (item[2]['gain'] > 0, distance(item)))
            if not any(item is alternative for item in finalists):
                finalists[-1] = alternative
    return finalists


def _progress(before, after):
    """A smaller guide score alone does not justify another long private run."""
    return (after['total'] < before['total'] and any(
        key in before and key in after and after[key] < before[key] - 1.e-6
        for key in ('max_loss', 'worst_violation_cost')) or
        (after['total'] < before['total'] and
         after.get('worst_pass_s21_db', -np.inf) > before.get('worst_pass_s21_db', -np.inf) + .001))


def tune(policy, mode, base, best, cause, evaluation, evaluate, stopped, *, oracle=None, progress=None):
    """Give each seed its own score baseline while keeping the main network frozen."""
    from optimization.start_competition import LocalNetwork
    schedule = policy.active
    reports = policy.summary.setdefault('macro_cycles', [])
    index = len(reports)
    cycle = dict(cause=cause, after_evaluation=evaluation, branches=[])
    reports.append(cycle)
    # Zero is an explicit strict setting. Positive limits still apply to ordinary
    # restart/short branches, not to the private starting score of a new topology.
    limit = 0 if policy.config.dbs_loss_pct == 0 else -1
    from itertools import islice
    legacy = policy.config.dbs_strategy == 'legacy'
    if legacy:
        max_branches = {'probe': 2, 'plateau': 4, 'stagnation': 6, 'escape': 8}[cause]
        fresh = (('sector', m) for m in islice(seeds(base,policy.spatial,mode,index), max_branches))
        first_budget = 250 if cause == 'stagnation' else 100
    else:
        max_branches = 8
        fresh = islice(guided_seeds(policy, mode, base, best, oracle, index), max_branches)
        first_budget = 80

    def run(seed, budget, radii, source, level, previous=None, *, branch_index=1, branch_count=1):
        if np.array_equal(seed,base):
            return None
        summary = dict(trials=0, removed=int((base & ~seed).sum()), added=int((seed & ~base).sum()))
        summary.update(resumed=level > 1 or source == 'survivor', budget=budget,
                       radius=radii[-1], source=source, level=level)
        first = last = None
        cycle['branches'].append(summary)
        local = base
        local_rank = None
        network = LocalNetwork(oracle, seed) if oracle is not None else None

        def preview(mask, op, step):
            nonlocal local, local_rank, first, last
            change = tuple(map(tuple, np.argwhere(mask != local).tolist()))
            if progress is not None:
                progress(dict(kind='macro', round=index+1, level=None if legacy else level,
                              index=branch_index, count=branch_count, source=source,
                              done=summary['trials']+1, budget=budget),
                         changed=summary['trials'] == 0)
            if network is not None:
                response = network.preview(mask)
                result = evaluate(mask, 'macro', None, op, limit, step, change, response)
            else:
                result = evaluate(mask, 'macro', None, op, limit, step, change)
            if result is None:
                return None
            metrics, blocked, _ = result
            summary['trials'] += 1
            schedule.counts['macro'] += 1
            if step == 0:
                first = metrics
                summary['seed_total'] = metrics['total']
            if blocked:
                return None
            rank = metrics.get('guide_rank',metrics['rank'])
            if local_rank is None or rank < local_rank:
                last = metrics
                local, local_rank = mask, rank
                if network is not None:
                    network.advance()
                summary['tuned_total'] = metrics['total']
                summary['beats_best'] = bool(metrics['rank'] < best['rank'])
            return rank

        relax(base, seed, policy.spatial, mode, preview, stopped, budget, radii)
        if local_rank is None:
            return None
        gain = (summary['seed_total']-summary['tuned_total'])/max(1.,abs(summary['seed_total']))
        summary['gain'] = gain
        summary['streak'] = (previous['streak'] if previous else 0) + 1 if _progress(first,last) else 0
        return (summary['tuned_total']-max(0.,gain)*abs(best['total']),local,summary)

    pool = []
    for branch_index, (source, seed) in enumerate(fresh, 1):
        if stopped():
            return
        item = run(seed, first_budget, (2,4), source, 1,
                   branch_index=branch_index, branch_count=max_branches)
        if item:
            pool.append(item)
    if legacy:
        return
    for level, count, budget, radius in ((2,4,240,10), (3,2,600,14)):
        if not pool or stopped():
            return
        finalists = _promote(pool, count, base.size)
        pool = []
        for branch_index, (_, mask, previous) in enumerate(finalists, 1):
            if stopped():
                return
            item = run(mask, budget, (radius,), previous['source'], level, previous,
                       branch_index=branch_index, branch_count=len(finalists))
            if item:
                pool.append(item)

    pool.sort(key=lambda item: item[0])
    for level, budget in ((4,1200),(5,3000)):
        if not pool or stopped() or (level == 5 and cause not in ('stagnation','escape')):
            break
        _, mask, previous = pool[0]
        if previous['streak'] < 2 or np.count_nonzero(mask != base) < max(2,base.size//200):
            break
        item = run(mask, budget, (16,), previous['source'], level, previous,
                   branch_index=1, branch_count=1)
        if not item:
            break
        pool[0] = item
    schedule.contenders = [mask.copy() for _,mask,_ in pool]
