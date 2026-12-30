"""Budgeted, speculative moves for the fine stage of multiscale DBS."""
from collections import Counter, deque

import numpy as np

from optimization.multiscale import restart_allowed
from optimization.multiscale_moves import block_groups, pair_groups


class Schedule:
    weights = (40, 20, 20, 15, 5)
    branches = ('blocks', 'paths', 'rebuild', 'pairs')

    def __init__(self, config):
        self.config = config
        self.steps = self.trials = self.failures = 0
        self.recent = deque(maxlen=51)
        self.cycles = []
        self.archive = []
        self.contenders = []
        self.counts = Counter()
        self.windows = []
        self.window = {'deep':500,'auto':1000,'balanced':1500,'quick':2000,
                       'fine':3000,'legacy':2000}[config.dbs_strategy]
        self.slow = False
        self.probed = False
        self.last_reopen = None

    def platform(self, total):
        """Count real single/pair trials, never rejected geometry or previews."""
        self.windows.append(total)
        n = len(self.windows) - 1
        if not self.probed and n == min(400,self.window//4):
            self.probed = True
            return 'probe'
        if n < self.window or n % self.window:
            return None
        before = self.windows[-self.window-1]
        slow = before - total < .005 * max(abs(before), 1.e-12)
        self.slow = slow
        if n == 5*self.window:
            start = self.windows[0]
            self.windows = [total]
            if start - total < .01 * max(abs(start), 1.e-12):
                return 'stagnation'
        return 'plateau' if slow else None

    @property
    def limit(self):
        base = self.config.dbs_loss_pct
        return base if base <= 0 else min(max(30, base), base + 5*self.failures)

    def tick(self, accepted, best_total):
        self.trials += 1
        self.counts['fine'] += 1
        if accepted:
            self.steps += 1
            self.recent.append(best_total)
            if len(self.recent) == 51:
                before = self.recent[0]
                if before - best_total < .03 * max(abs(before), 1.e-12):
                    self.recent.clear()
                    self.recent.append(best_total)
                    return 'slow'
            if self.steps % self.config.dbs_interval == 0:
                return 'periodic'
        if self.trials >= 40:
            return 'budget'

    def plan(self):
        # Charge only real fine trials; round up small batches to include a pair.
        quotas = {name: max(1 if name == 'pairs' else 2, round(self.trials*w/self.weights[0]))
                  for name,w in zip(self.branches, self.weights[1:])}
        # At a plateau, spend more of each short cycle away from the incumbent.
        if self.config.dbs_strategy != 'legacy':
            factor = 1.75 if self.slow else .75
            if self.config.dbs_strategy == 'deep':
                factor *= 1.5
            elif self.config.dbs_strategy in ('fine','quick'):
                factor *= .5
            quotas = {name:max(1,round(n*factor)) for name,n in quotas.items()}
        self.trials = 0
        return quotas

    def finish(self, improved):
        self.failures = 0 if improved else self.failures + 1

    def rebase(self, total, *, keep_contenders=False):
        self.windows = [total]
        if not keep_contenders:
            self.slow = False
            self.probed = False
            self.contenders.clear()
        self.last_reopen = None
        self.archive.clear()
        self.recent.clear()
        self.recent.append(total)
        self.trials = self.steps = self.failures = 0

    def remember(self, mask, metrics, scattering):
        # Keep the best representative of each local Hamming neighbourhood.
        radius = max(2, mask.size//200)
        for i, (other, score, _) in enumerate(self.archive):
            if np.count_nonzero(mask != other) < radius:
                if metrics['rank'] < score['rank']:
                    self.archive[i] = (mask.copy(), metrics, scattering.copy())
                break
        else:
            self.archive.append((mask.copy(), metrics, scattering.copy()))
        self.archive.sort(key=lambda item: item[1]['rank'])
        del self.archive[8:]

    def export(self, cells, rng):
        # Reuse the existing desktop archive format, not its selection rule.
        from optimization.map_elites import MapElites
        if not self.archive:
            return []
        layout = MapElites(self.archive[0][0].shape, cells, rng)
        members = []
        for mask, metrics, scattering in self.archive:
            descriptor = layout.descriptor(mask)
            members.append(dict(mask=mask, metrics=metrics, scattering=scattering,
                                descriptor=descriptor, bin=layout.bin_key(descriptor)))
        return members

    def report(self):
        return dict(cycles=self.cycles, trials=dict(self.counts),
                    archive=[dict(total=score['total'], feasible=score['feasible'])
                             for _,score,_ in self.archive])


def rebuild_moves(mask, rng):
    """Replace a straight conductor segment by a detour with the same endpoints."""
    for vertical in rng.permutation(2):
        a = mask.T if vertical else mask
        h, w = a.shape
        segments = []
        for length in (8, 5, 3):
            if w <= length:
                continue
            runs = np.lib.stride_tricks.sliding_window_view(a, length+1, axis=1).all(axis=-1)
            segments.extend((y,x,length) for y,x in np.argwhere(runs).tolist())
        rng.shuffle(segments)
        for y,x,length in segments[:32]:
            for offset in rng.permutation([2,-2,3,-3,5,-5]).tolist():
                end = y+offset
                if not 0 <= end < h:
                    continue
                new = {(end,k) for k in range(x,x+length+1)}
                for r in range(min(y,end)+1, max(y,end)):
                    new.update(((r,x), (r,x+length)))
                change = {(y,k) for k in range(x+1,x+length)}
                change.update(p for p in new if not a[p])
                if len(change) >= length:
                    yield tuple(sorted((c,r) if vertical else (r,c) for r,c in change))


def candidates(kind, mask, mode, policy, quota):
    rng = policy.rng
    if kind == 'pairs':
        for pair in pair_groups(mask, policy.cells, policy.heat, min(policy.config.dbs_pairs, quota*12), rng):
            yield pair, None, 'pair'
        return
    if kind == 'rebuild':
        for change in rebuild_moves(mask, rng):
            yield change, None, 'reroute'
        for _ in range(quota*3):
            yield policy.perturb(mask, 1), None, 'patch'
        return
    if policy.spatial:
        batch = policy.spatial.proposals(mask, mode, 4, extended=True)
        if kind == 'paths':
            batch.sort(key=lambda item: item[2] != 'long')
        for group, side, op in batch:
            is_block = op.startswith(('block','remove_block'))
            if (kind == 'blocks') == is_block and len(group) > 1:
                yield group, side, op
    if kind == 'blocks':
        by_scale = []
        for n in (4,2):
            tiles = [g for g in block_groups(mask.shape, policy.cells, n, mode) if len(g)>2]
            rng.shuffle(tiles)
            by_scale.append(tiles)
        while any(by_scale):
            for n,tiles in zip((4,2), by_scale):
                if tiles:
                    yield tiles.pop(), None, 'tile'+str(n)


def explore(schedule, policy, mode, best_mask, best, cause, evaluation, evaluate, stopped, *, progress=None):
    """Branch masks are private. evaluate previews a full delta against the main state."""
    quotas = schedule.plan()
    total_budget = sum(quotas.values())
    total_done = 0
    limit = schedule.limit
    cycle = dict(after_evaluation=evaluation, cause=cause, limit_pct=limit, trials={}, improved=False)
    schedule.cycles.append(cycle)
    seen = {np.packbits(best_mask).tobytes()}
    allowed = set(policy.cells)
    for kind, quota in quotas.items():
        if stopped():
            break
        base = best_mask
        if kind == 'rebuild' and schedule.archive:
            seeds = [m for m,s,_ in schedule.archive if restart_allowed(best,s,limit)
                     and not np.array_equal(m,best_mask)]
            if seeds:
                base = seeds[(len(schedule.cycles)-1) % len(seeds)]
        local = base
        branch_score = None
        trials = depth = 0
        for _ in range(quota+1):
            if trials >= quota or stopped():
                break
            previous = trials
            for group, side, op in candidates(kind, local, mode, policy, quota):
                if stopped() or trials >= quota:
                    break
                move = set(group)
                if mode == 'ud':
                    move.update((local.shape[0]-1-y,x) for y,x in group)
                if not move or not move <= allowed:
                    continue
                mask = local.copy()
                mask[tuple(zip(*move))] ^= True
                key = np.packbits(mask).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if progress is not None:
                    progress(dict(kind='active', round=len(schedule.cycles), branch=kind,
                                  done=total_done+1, budget=total_budget,
                                  candidate=dict(key=f'active:{kind}',
                                                 stage=f'探索{len(schedule.cycles)}轮',
                                                 index=None, action=kind, score=branch_score,
                                                 mask=(mask if branch_score is None else local).copy())))
                outcome = evaluate(mask, kind, side, op, limit, depth, tuple(sorted(move)))
                if outcome is None:
                    continue
                trials += 1
                total_done += 1
                schedule.counts[kind] += 1
                metrics, blocked, response = outcome
                if blocked:
                    continue
                branch_score = metrics['total']
                schedule.remember(mask, metrics, response)
                if metrics['rank'] < best['rank']:
                    cycle['improved'] = True
                local = mask
                depth += 1
                if depth == 4:
                    local, depth = base, 0
                break
            if previous == trials:
                break
        cycle['trials'][kind] = trials
    schedule.finish(cycle['improved'])
