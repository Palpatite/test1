"""Bandpass stopband integration and cooperating steady-state populations."""
import numpy as np


LABELS = dict(global_search='综合', match='通带匹配', low='低侧抑制', high='高侧抑制', edge='带边滚降')
# One common evaluation counter. Four low-side turns visit A through D in order.
CYCLE = ('global_search','low','match','global_search','edge','low','high','global_search',
         'low','match','edge','global_search','high','low','global_search','global_search')
MIGRATION_PERIOD = 40


def lower_intervals(target):
    """Map the original 0.5/2.5/4/5.5/6.625 partition to another bandpass spec."""
    a,b = target.stopbands[0]
    cuts = [a]+[round(a+(b-a)*offset/6.125,12) for offset in (2.,3.5,5.)]+[b]
    return list(zip(cuts,cuts[1:]))


def integrate(f, db, lo, hi, limit, peaks):
    """Integrate positive piecewise-linear excess; peaks come only from solved points."""
    inside = (f>=lo)&(f<=hi)
    x = np.r_[lo, f[(f>lo)&(f<hi)], hi]
    y = np.interp(x,f,db)-limit
    a,b = y[:-1],y[1:]
    upper,lower = np.maximum(a,b),np.minimum(a,b)
    span = np.diff(x)
    cross = (upper>0)&(lower<0)
    span = span*(upper>0)
    span[cross] *= upper[cross]/(upper[cross]-lower[cross])
    area = float(span @ (np.maximum(a,0)+np.maximum(b,0))*.5)
    width = float(span.sum())
    peak = max((p for p in peaks if lo<=p['ghz']<=hi),key=lambda p:p['db'],default=None)
    j = int(np.flatnonzero(inside)[np.argmax(db[inside])]) if inside.any() else None
    worst = float(db[j]) if j is not None else None
    # All four terms have dB units. Width is expressed at the specified attenuation.
    maximum = max(0.,worst-limit) if j is not None else area/(hi-lo)
    # Retain a continuous interior-peak penalty when a shoulder becomes monotone.
    # A threshold on local-maximum detection alone rewards filling adjacent valleys.
    interior = db[(f>lo)&(f<hi)]
    rebound = max(0.,float(interior.max())-limit) if len(interior) else maximum
    if peak:
        rebound = max(rebound,peak['db']-limit)
    mean = area/(hi-lo)
    cost = (maximum+mean+abs(limit)*width/(hi-lo)+rebound)/4
    return dict(range_ghz=[lo,hi],area_db_ghz=area,width_ghz=width,mean_db=mean,
                worst_db=worst,worst_ghz=float(f[j]) if j is not None else None,
                rebound=peak,cost=float(cost))


def profile(frequencies, response, target, diagnosis):
    f = np.asarray(frequencies)
    db = 20*np.log10(np.maximum(abs(response[:,1,0]),1e-15))
    limit = target.stop_s21_max_db
    if np.any(np.diff(f)<=0) or any(not np.isclose(f,x,rtol=0,atol=1e-8).any()
                                    for pair in target.stopbands for x in pair):
        raise ValueError('Bandpass integration needs ordered frequencies and both stopband endpoints')
    bands = {}
    for name,(lo,hi) in zip(('low','high','A','B','C','D'),
                            [*target.stopbands,*lower_intervals(target)]):
        bands[name] = integrate(f,db,lo,hi,limit,diagnosis['peaks'])
    regions = [bands[k]['cost'] for k in 'ABCD']
    low = (bands['low']['cost']+sum(regions)/4)/2
    high = bands['high']['cost']
    edge = [e['db'] for e in diagnosis['edges']]
    worst = max(0.,diagnosis['costs'][diagnosis['worst']]-limit)
    # Unlike lexicographic peak-first ordering, broad improvement can offset
    # a small edge setback. The existing pass gates and protections still apply.
    scale = max(1.,abs(limit))
    composite = (worst+low+high+diagnosis['match']*scale)/(4*scale)
    return dict(bands=bands,low=low,high=high,edge=max(edge),composite=composite)


def rank_member(metrics):
    p = metrics['stop_profile']
    base = metrics['rank']
    if metrics['stage']==0:
        return base
    # The first six entries encode feasibility, hard guards and both pass gates.
    return (*base[:6],p['composite'],*base[6:])


def learning_values(d):
    return dict(costs={**d['costs'],**d.get('district_costs',{})})


class Islands:
    """Four task-specific breeding pools alongside the existing global NSGA-II pool."""
    def __init__(self, first, size):
        self.size = max(2,size//3)
        self.populations = {name:[first] for name in LABELS if name!='global_search'}
        self.counts = dict.fromkeys(LABELS,0)
        self.exchanges = 0
        self.task = 'global_search'
        self.focus = None

    @staticmethod
    def rank(name,p):
        m = p['metrics']
        d = m['diagnosis']
        profile = m['stop_profile']
        if name=='match':
            return (d['match'],d['fine'],profile['composite'])
        if name=='edge':
            return (profile['edge'], -min(e['slope'] for e in d['edges']),profile['composite'])
        if name in ('low','high'):
            return (profile[name],profile['composite'])
        return (profile['bands'][name]['cost'],profile['low'])

    def live(self):
        return [p for group in self.populations.values() for p in group]

    def keep(self,name,options):
        unique = list({id(p):p for p in options}.values())
        ordered = sorted(unique,key=lambda p:self.rank(name,p))
        if name!='low' or len(ordered)<=self.size:
            return ordered[:self.size]
        # Rotate district elites while retaining the broad low-side champion.
        chosen = [ordered[0]]
        for i in range(4):
            zone = 'ABCD'[(i+self.counts['low'])%4]
            leader = min(ordered,key=lambda p:self.rank(zone,p))
            if all(leader is not x for x in chosen):
                chosen.append(leader)
        chosen += [p for p in ordered if all(p is not x for x in chosen)]
        return chosen[:self.size]

    def refresh(self,updated):
        for name,group in self.populations.items():
            self.populations[name] = self.keep(name,[updated[id(p)] for p in group])

    def select(self,step,rng):
        self.task = CYCLE[step%len(CYCLE)]
        if self.task=='global_search':
            return None,None
        group = self.populations[self.task]
        zone = 'ABCD'[self.counts['low']%4] if self.task=='low' else self.task
        parent = (min(group,key=lambda p:self.rank(zone,p)) if rng.random()<.7
                  else group[rng.integers(len(group))])
        d = parent['metrics']['diagnosis']
        if self.task=='match':
            zone = 'loss' if self.counts['match']%2 else 's11'
        elif self.task=='edge':
            zone = max(d['edges'],key=lambda e:e['db'])['band']
        elif self.task=='high':
            zone = 'high'
        return parent,zone

    def advance(self,step,candidate,best):
        self.counts[self.task] += 1
        if self.task in self.populations:
            self.populations[self.task] = self.keep(self.task,[*self.populations[self.task],candidate])
        if step%MIGRATION_PERIOD==0:
            leaders = [best]+[group[0] for group in self.populations.values()]
            for name,group in self.populations.items():
                self.populations[name] = self.keep(name,[*group,*leaders])
            self.exchanges += 1
            return leaders[1:]
        return []
