"""Measured-sample diagnostics and run-local credit assignment for adaptive search."""
from collections import deque

import numpy as np


PHASES = ('建立通带', '改善匹配', '改善滚降', '消除反弹', '全局精修')
ACTIONS = dict(pixel='单格', line='连翻', patch='矩形', slot='开槽/填槽', branch='支路长短',
               neck='线宽', bv='BV 邻域', rebuild='区域重构', crossover='区域交叉',
               lc='谐振器', lc_pixel='谐振器与边界')


def diagnose(frequencies, scattering, target):
    """Find sampled maxima, not interpolated resonances or inferred crossings."""
    f = np.asarray(frequencies)
    s11, s21 = (20*np.log10(np.maximum(abs(scattering[:, :2, 0]), 1e-15))).T
    inside = lambda a, b: np.flatnonzero((f >= a-1e-8) & (f <= b+1e-8))
    passed = np.concatenate([inside(a,b) for a,b in target.pass_intervals])
    reflection = passed[s11[passed].argmax()]
    loss = passed[s21[passed].argmin()]
    costs = dict(s11=float(s11[reflection]), loss=float(-s21[loss]))
    locations = dict(s11=int(reflection), loss=int(loss))
    names = dict(s11='通带 S11', loss='通带 S21')
    peaks, edges = [], []
    limit = target.stop_s21_max_db
    for i,(a,b) in enumerate(target.stopbands):
        ids = inside(a,b)
        key = f'stop{i}'
        side = ('低侧' if b < target.pass_intervals[0][0] else
                '高侧' if a > target.pass_intervals[-1][1] else f'中间{i+1}')
        k = ids[s21[ids].argmax()]
        locations[key], costs[key], names[key] = int(k), float(s21[k]), side+'阻带'
        for left,j,right in zip(ids,ids[1:],ids[2:]):
            if s21[left] < s21[j] >= s21[right]:
                peaks.append(dict(band=key, ghz=float(f[j]), db=float(s21[j]),
                                  rise_db=float(s21[j]-min(s21[left],s21[right]))))
        for t0,t1 in target.transitions:
            if t0 != b and t1 != a:
                continue
            sign = 1 if t1 == a else -1
            start, end = (t0,t1) if sign == 1 else (t1,t0)
            j, k = int(abs(f-start).argmin()), int(abs(f-end).argmin())
            path = inside(min(start,a),max(start,b))[::sign]
            crossings = {}
            for threshold in (-10,-15,-20):
                hit = path[s21[path] <= threshold]
                crossings[str(threshold)] = float(f[hit[0]]) if len(hit) else None
            edges.append(dict(band=key, ghz=float(f[k]), db=float(s21[k]),
                              slope=float((s21[j]-s21[k])/abs(end-start)), crossings=crossings))
    peaks.sort(key=lambda p:-p['db'])
    edge = max(edges, key=lambda e:e['db'])
    worst = max((k for k in costs if k.startswith('stop')), key=costs.get)
    violation = max(0., costs['s11']-target.pass_s11_max_db)
    insertion = max(0., costs['loss']+target.pass_s21_min_db)
    # Relative to user limits: default gates are -8/-3 and -13/-1.8 dB.
    coarse = max(violation/7, insertion/1.5)
    fine = max(violation/2, insertion/.3)
    match = max(violation/max(1,abs(target.pass_s11_max_db)),
                insertion/max(1,abs(target.pass_s21_min_db)))
    focus = 'loss' if insertion/.3 > violation/2 else 's11'
    stage = 0 if coarse > 1+1e-9 else 1 if fine > 1+1e-9 else 2
    if stage==0:
        focus = 'loss' if insertion/1.5 > violation/7 else 's11'
    if stage >= 2:
        if costs[worst] <= limit and match <= 1e-9:
            stage, focus = 4, worst
        elif costs[worst] <= limit or match > (costs[worst]-limit)/max(1.,abs(limit)):
            stage = 1
        else:
            focus = worst
            if peaks and peaks[0]['db'] >= costs[worst]-1e-8 and peaks[0]['db'] > max(limit,edge['db']):
                stage, focus = 3, peaks[0]['band']
    idx = locations[focus]
    name = names[focus]
    if stage == 3:
        idx = int(abs(f-peaks[0]['ghz']).argmin())
        name += '反弹'
    elif stage == 2 and edge['db'] >= costs[worst]-1e-8:
        name += '带边'
    return dict(stage=stage, focus=focus, name=name, ghz=float(f[idx]),
                db=float((s11 if focus=='s11' else s21)[idx]), costs=costs,
                match=match, coarse=coarse, fine=fine, peaks=peaks, edges=edges,
                worst=worst, edge_db=edge['db'])


def guard_focus(d, key, frequencies, scattering, target):
    """Point to the actual violating reference, including split high-side guards."""
    f = np.asarray(frequencies)
    key = key.removeprefix('reference_')
    if key.startswith('pass'):
        idx = int(key.split('_')[0][4:])
        lo,hi = target.pass_intervals[idx]
        inside = (f>=lo-1e-8)&(f<=hi+1e-8)
        focus = 'loss' if key.endswith('_loss') else 's11'
        name = '通带 S21' if focus=='loss' else '通带 S11'
    else:
        idx = 0 if key=='notch4' else 1
        focus = f'stop{idx}'
        lo,hi = target.stopbands[idx]
        inside = (f>=lo-1e-8)&(f<=hi+1e-8)
        if key=='notch4':
            inside = f==4.
        if key in ('high_edge','high_far'):
            inside &= (f<10 if key=='high_edge' else f>=10)
        name = {'notch4':'4 GHz 零点','high_edge':'高侧带边','high_far':'高侧远端'}.get(key,'高侧阻带')
    ids = np.flatnonzero(inside)
    trace = 20*np.log10(np.maximum(abs(scattering[:,0 if focus=='s11' else 1,0]),1e-15))
    index = ids[trace[ids].argmin() if focus=='loss' else trace[ids].argmax()]
    d.update(focus=focus,name=name,ghz=float(f[index]),db=float(trace[index]))


def priority(d, metrics, target):
    """Use fixed gates across generations so a moving focus cannot create score cycles."""
    costs = d['costs']
    stop = costs[d['worst']]
    excess = max(0.,stop-target.stop_s21_max_db)/max(1.,abs(target.stop_s21_max_db))
    # Pass creation first, then solve the worst relative gap on either side.
    return (*metrics['rank'][:4], max(1.,d['coarse']), max(1.,d['fine']),
            max(d['match'],excess), stop, d['edge_db'], d['match'],
            metrics['mean_excess'], metrics['floating_islands'])


def bounds(anchor, target):
    """One real reference layout, with no cumulative per-step drift."""
    limits = {}
    for key,value in anchor['costs'].items():
        if key == 'loss':
            goal, tolerance = -target.pass_s21_min_db, .3
        elif key == 's11':
            goal, tolerance = target.pass_s11_max_db, 1.
        else:
            goal, tolerance = target.stop_s21_max_db, 2.
            if anchor['stage'] < 2 and value > goal:
                continue
        limits[key] = min(goal,value+tolerance) if value <= goal else value+tolerance
    return limits


def extra_frequency(frequencies, scattering, target, iteration):
    """Split a risky measured interval, periodically checking wide gaps as well."""
    f = np.asarray(frequencies)
    db = 20*np.log10(np.maximum(abs(scattering[:,1,0]),1e-15))
    choices = []
    for i,(a,b) in enumerate(zip(f,f[1:])):
        if b-a < .025:
            continue
        stop = any(a >= lo-1e-8 and b <= hi+1e-8 for lo,hi in target.stopbands)
        transition = any(a >= lo-1e-8 and b <= hi+1e-8 for lo,hi in target.transitions)
        if not (stop or transition):
            continue
        risk = abs(db[i]-db[i+1])+max(0.,max(db[i:i+2])-target.stop_s21_max_db)
        # Cycle between suspect stopband peaks, transition slopes and broad blind spots.
        preferred = (iteration%3==0 and stop) or (iteration%3==1 and transition)
        weight = (b-a) if iteration%3 == 2 else (risk+1)*np.sqrt(b-a)
        if preferred:
            weight += 1e4
        choices.append((weight,round(float((a+b)/2),9)))
    return max(choices)[1] if choices else None


class Learner:
    """Discounted UCB per objective and spatial credit on a 5 by 5 grid."""
    def __init__(self, shape, cells, rng, via_cells=()):
        self.rng, self.shape = rng, shape
        self.allowed = set(cells)
        self.buckets = [[] for _ in range(25)]
        self.near = []
        for r,c in cells:
            self.buckets[self.region(r,c)].append((r,c))
            if any(max(abs(r-y),abs(c-x)) <= 3 for y,x in via_cells):
                self.near.append((r,c))
        self.regions = [i for i,b in enumerate(self.buckets) if b]
        self.stats = {}
        self.recent = deque(maxlen=100)
        self.stale = 0

    def region(self,r,c):
        return int(r*5//self.shape[0]*5+c*5//self.shape[1])

    def arrays(self, focus):
        if focus not in self.stats:
            self.stats[focus] = (np.zeros((2,len(ACTIONS))),np.zeros((2,25)))
        return self.stats[focus]

    def choose(self, focus, local, donor, tune, boundary, retries=0):
        rng = self.rng
        arms, areas = self.arrays(focus)
        choices = ['pixel','branch','neck'] if local else ['pixel','line','patch','slot','branch','neck','rebuild']
        if self.near:
            choices.append('bv')
        if donor and not local:
            choices.append('crossover')
        if tune:
            choices.append('lc')
            if boundary:
                choices.append('lc_pixel')
        idx = [list(ACTIONS).index(k) for k in choices]
        count, reward = arms[:,idx]
        ucb = reward/(1+count)+.45*np.sqrt(np.log(2+count.sum())/(.1+count))
        if retries>=3 or rng.random() < (.32 if self.stale >= 50 else .1):
            action = str(rng.choice(choices))
        else:
            action = choices[int(np.argmax(ucb+rng.random(len(idx))*1e-6))]
        if action == 'lc':
            return action,None
        options = self.near if action=='bv' else boundary if action=='lc_pixel' else None
        groups = self.buckets
        if options is not None:
            groups = [[] for _ in range(25)]
            for cell in options:
                groups[self.region(*cell)].append(cell)
        ids = self.regions if options is None else [i for i,b in enumerate(groups) if b]
        count,reward = areas[:,ids]
        draw = rng.random()
        if draw < .6 and count.sum() and retries<3:
            weights = np.exp(np.clip(5*reward/(count+.5), -5,5))
        elif draw < .85 and retries<3:
            weights = 1/(count+.2)
        else:
            weights = np.array([len(groups[i]) for i in ids],float)
        region = rng.choice(ids,p=weights/weights.sum())
        return action, groups[region][rng.integers(len(groups[region]))]

    def learn(self, parent, child, action, changed, improved, breach, point_gain=None):
        # Update every measured objective, not only the current bottleneck.
        regions = {self.region(*p) for p in changed}
        for key,before in parent['costs'].items():
            arms,areas = self.arrays(key)
            change = before-child['costs'][key]
            if point_gain is not None and key==point_gain[0]:
                # Credit the troublesome sample without rewarding a peak moving elsewhere.
                change = min(change,point_gain[1]) if change < 0 else (change+point_gain[1])/2
            gain = np.tanh(change/(.15 if key=='loss' else .75))
            if breach:
                gain = min(gain,-.25)
            arms *= .995
            areas *= .995
            arms[:,list(ACTIONS).index(action)] += (1,gain)
            for i in regions:
                areas[:,i] += np.array((1,gain))/len(regions)
        self.recent.append(improved)
        self.stale = 0 if improved else self.stale+1

    def change(self, mask, action, cell, donor):
        """All edits stay inside the unlocked design domain."""
        rng = self.rng
        r,c = cell
        dr,dc = ((1,0),(-1,0),(0,1),(0,-1))[rng.integers(4)]
        point = lambda i,j: (r+i*dr-j*dc,c+i*dc+j*dr)
        before = mask[cell]
        if action in ('branch','neck'):
            # Sample a terminal metal cell or an exposed edge within this region.
            candidates = []
            for y,x in self.buckets[self.region(r,c)]:
                if not mask[y,x]:
                    continue
                adj = [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]
                occupied = [p for p in adj if 0<=p[0]<mask.shape[0] and 0<=p[1]<mask.shape[1] and mask[p]]
                if action=='branch' and len(occupied)==1:
                    a,b = occupied[0]
                    candidates.append(((y,x),(2*y-a,2*x-b)))
                elif action=='neck' and len(occupied)>=2:
                    candidates.extend(((y,x),p) for p in adj if p in self.allowed and not mask[p])
            if not candidates:
                return
            core,outer = candidates[rng.integers(len(candidates))]
            cell = core if rng.random()<.5 else outer
            if cell in self.allowed:
                mask[cell] ^= True
            return
        if action in ('pixel','lc_pixel'):
            mask[cell] ^= True
            return
        if action in ('line','slot','bv'):
            length = rng.integers(2,6) if action!='bv' else rng.integers(1,4)
            for i in range(length):
                p = point(i,0)
                if p not in self.allowed or (action=='line' and mask[p]!=before):
                    break
                mask[p] = not before
            return
        radius = rng.integers(2,5) if action in ('rebuild','crossover') else 1
        for i in range(-radius,radius+1):
            for j in range(-radius,radius+1):
                p = point(i,j)
                if p in self.allowed:
                    mask[p] = (donor[p] if action=='crossover' else
                               rng.random()<.5 if action=='rebuild' else not mask[p])
