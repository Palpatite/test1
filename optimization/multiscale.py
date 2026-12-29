"""Policies used exclusively by multiscale DBS. No Qt or run-file dependencies."""
import numpy as np
from scipy.linalg import solve

from optimization.multiscale_moves import adaptive_move, block_groups, pair_groups, update_heat


def restart_allowed(best, candidate, percent):
    if percent < 0:
        return True
    if best['feasible'] != candidate['feasible']:
        return candidate['feasible']
    return candidate['total'] <= best['total'] + max(abs(best['total']), 1.) * percent / 100


def blended_score(metrics, target, s22=None):
    """Keep feasibility first and retain the original post-feasibility objective."""
    if s22 is not None:
        db = 20*np.log10(np.maximum(np.abs(s22), 1e-15))
        metrics['worst_s22_db'] = float(db.max())
        metrics['violation_cost'] += float(np.mean(np.maximum(0., db-target.pass_s11_max_db)**2))
        if metrics['worst_s22_db'] > target.pass_s11_max_db:
            metrics['feasible'] = False
    worst = (max(0., metrics['worst_s11_db'] - target.pass_s11_max_db)**2
             + max(0., target.pass_s21_min_db - metrics['worst_pass_s21_db'])**2
             + sum(max(0., band['worst_s21_db'] - target.stop_s21_max_db)**2
                   for band in metrics['stopband_metrics']) / len(target.stopbands))
    if s22 is not None:
        worst += max(0., metrics['worst_s22_db'] - target.pass_s11_max_db)**2
    metrics['worst_violation_cost'] = worst
    if not metrics['feasible']:
        score = .6 * metrics['violation_cost'] + .4 * worst
        total = score + metrics['island_penalty']
        metrics.update(score=score, total=total, rank=(1, total))


def dual_growth(topology, rng, mode):
    """Grow two port-rooted trees, leaving a gap unless a DC path is required."""
    h,w = topology.shape
    left = divmod(topology.left[len(topology.left)//2], w)
    right = divmod(topology.right[len(topology.right)//2], w)
    span = right[1]-left[1]+1
    connected = topology.require_connected is True
    if span < (2 if connected else 3):
        raise ValueError('双端生长需要足够的端口间距，请更换尺寸或起点')
    gap = 0 if connected else int(rng.integers(1,min(3,span-2)+1))
    length = span-gap
    split = left[1] + int(np.clip(round(length*rng.uniform(.38,.62)),1,length-1))
    row = (left[0]+right[0])//2
    if mode == 'none' and h >= 9 and span >= 12:
        row = int(rng.integers(h//3, h-h//3))
    density = rng.uniform(.18,.36)
    parts = []
    for (y,x), end, lo, hi in ((left,split-1,0,split),(right,split+gap,split+gap,w)):
        mask = np.zeros((h,w),bool)
        bend = x
        if y != row and abs(end-x) >= 3:
            bend += (1 if end > x else -1)*int(rng.integers(1,abs(end-x)))
        mask[y,min(x,bend):max(x,bend)+1] = True
        mask[min(y,row):max(y,row)+1,bend] = True
        mask[row,min(bend,end):max(bend,end)+1] = True
        if mode == 'ud':
            mask |= mask[::-1]
        target = max(int(mask.sum()), round(density*h*w*rng.uniform(.43,.57)))
        # Random axial strokes start on existing copper, never in free space.
        for _ in range(4*target):
            remaining = target-int(mask.sum())
            if remaining <= 0:
                break
            pixels = np.flatnonzero(mask)
            r,c = divmod(int(rng.choice(pixels)),w)
            dy,dx = ((1,0),(-1,0),(0,1),(0,-1))[rng.integers(4)]
            trial = mask.copy()
            for i in range(1,int(rng.integers(3,21))+1):
                a,b = r+i*dy,c+i*dx
                if not (0 <= a < h and lo <= b < hi):
                    break
                remaining -= int(not trial[a,b])
                trial[a,b] = True
                if mode == 'ud':
                    remaining -= int(not trial[h-1-a,b])
                    trial[h-1-a,b] = True
                if remaining <= 0:
                    break
            if not topology.diagonal_count(trial | parts[0] if connected and parts else trial):
                mask = trial
        parts.append(mask)
    return parts[0] | parts[1]


def dual_candidates(topology, rng, mode, count, running):
    seen = set()
    for _ in range(20*count):
        if running and not running():
            return
        mask = dual_growth(topology, rng, mode)
        key = np.packbits(mask).tobytes()
        if key not in seen and topology.inspect(mask).valid:
            seen.add(key)
            yield mask


def start_masks(origin, groups, rng, count):
    """Alternate independent patterns with local changes to the supplied seed."""
    seen = {np.packbits(origin).tobytes()}
    for i in range(60*count):
        mask = origin.copy()
        if i % 2:
            selected = rng.choice(len(groups), min(len(groups), 1 + i//6), replace=False)
            for index in selected:
                for cell in groups[index]:
                    mask[cell] ^= True
        else:
            draws = rng.random(len(groups)) < rng.uniform(.35, .75)
            for group, value in zip(groups, draws):
                for cell in group:
                    mask[cell] = value
        key = np.packbits(mask).tobytes()
        if key not in seen:
            seen.add(key)
            yield mask


def midpoints(ghz, target):
    """Only bisect intervals entirely inside a scored band."""
    bands = (*target.pass_intervals, *target.stopbands)
    grid = sorted(ghz)
    for left, right in zip(grid, grid[1:]):
        mid = round((left + right)/2, 12)
        if left < mid < right and any(a <= left and right <= b for a, b in bands):
            yield mid


def probe_margin(oracle, frequency, target, include_s22=False):
    """Solve only the two RHS for screening. Higher means closer to or over a limit."""
    table = oracle.store.port_table(frequency*1e9)
    ids = oracle.store.ids(oracle.mask)
    response = table.background.copy()
    if len(ids):
        response += table.observe[:, ids] @ solve(table.block(ids, ids), table.incident[ids], assume_a='sym')
    if not np.isfinite(response).all():
        raise ValueError('补频响应存在非有限值')
    s11, s21 = 20*np.log10(np.maximum(np.abs(response[:, 0]), 1e-15))
    if target.is_passband(frequency):
        if include_s22:
            s11 = max(s11, 20*np.log10(max(abs(response[1, 1]), 1e-15)))
        return float(max(s11-target.pass_s11_max_db, target.pass_s21_min_db-s21))
    return float(s21-target.stop_s21_max_db)


def expand_grid(oracle, ghz, added, can_continue):
    """Stage additional frequency states before changing the active network."""
    ids = oracle.store.ids(oracle.mask)
    states = dict(zip(ghz, oracle.states, strict=True))
    for f in added:
        if can_continue and not can_continue():
            return None
        states[f] = type(oracle.states[0])(oracle.store.port_table(f*1e9), ids)
    frequencies = tuple(sorted(states))
    oracle.states = [states[f] for f in frequencies]
    return frequencies


class Multiscale:
    def __init__(self, shape, cells, config, rng):
        self.active = None
        if config.dbs_active:
            from optimization.active_dbs import Schedule
            self.active = Schedule(config)
        self.spatial = None
        self.heat = np.zeros(shape)
        self.cells, self.config, self.rng = cells, config, rng
        self.shape = shape
        self.reopen(config.dbs_symmetry)
        self.stage = '起点筛选'
        self.refined = not config.dbs_refine_points
        self.summary = dict(starts=1, added_ghz=[], stages={}, probes=0)

    def reopen(self, mode):
        """Build a fresh coarse pass with the currently effective orbits."""
        self.blocks = []
        self.scale = None
        for size in (4, 2):
            groups = block_groups(self.shape, self.cells, size, mode)
            # Reserve one- and two-cell fragments for the fine stages.
            groups = [group for group in groups if len(group) > 2]
            if groups:
                self.blocks.append((size, groups))

    def next_scale(self, mode, fine_groups):
        if self.blocks:
            self.scale, groups = self.blocks.pop(0)
            self.stage = f'{self.scale}×{self.scale} 粗搜'
            return groups
        self.scale = 1
        self.stage = '对称精修' if mode == 'ud' else '单像素'
        return fine_groups

    def pairs(self, mask):
        self.scale = None
        self.stage = '双像素'
        return pair_groups(mask, self.cells, self.heat, self.config.dbs_pairs, self.rng)

    def record(self, row):
        if self.spatial:
            self.spatial.record(row)
        stage = self.stage
        if 'branch' not in row and 'side' in row and self.stage != '自适应扰动':
            stage = '空间探索'
        row['stage'] = stage
        counts = self.summary['stages']
        counts[stage] = counts.get(stage, 0) + 1

    def report(self):
        if self.active:
            self.summary['active'] = self.active.report()
        if self.spatial:
            self.summary.update(visits=self.spatial.visits.tolist(),
                                port_trials=dict(self.spatial.counts),
                                visited_cells=int(np.count_nonzero(self.spatial.visits)))
        return dict(self.summary, pair_trials=sum(self.summary['stages'].get(name, 0)
                                                   for name in ('双像素', '对称双组')))

    def learn(self, group, delta, accepted):
        update_heat(self.heat, group, delta, accepted)

    def perturb(self, mask, level):
        return adaptive_move(mask, self.cells, self.heat, self.rng, level)
