"""Four-corner coordinate moves and simultaneous current removal/insertion."""
import numpy as np
from scipy.linalg import inv

from geometry.corner_bank import LIMITS
from optimization.mom_pixel_updates import MixedState


WINDOWS = {
    'UL': ('左上',3.9,4.1),
    'UR': ('右上',5.,6.),
    'LL': ('左下',11.,12.),
    'LR': ('右下',16.,17.),
}
PARAMETER_CORNERS = ('LL',)*4+('LR',)*4+('UL','UR')


def corner_for(key):
    return PARAMETER_CORNERS[key//10]


def window_metrics(frequencies,s21):
    f = np.asarray(frequencies)
    result = {}
    for corner,(_,a,b) in WINDOWS.items():
        ix = np.flatnonzero((f>=a)&(f<=b))
        if not len(ix):
            raise ValueError(f'Missing {corner} samples in {a}-{b} GHz')
        values = s21[ix]
        excess = np.maximum(0.,values+20)
        result[corner] = dict(peak_db=float(values.max()),minimum_db=float(values.min()),
                              peak_ghz=float(f[ix[values.argmax()]]),minimum_ghz=float(f[ix[values.argmin()]]),
                              cost=float((excess.max()**2+np.mean(excess**2))/2))
    return result


def region_trial(key,current,candidate):
    """A resonator proposal must preserve or improve its assigned sampled peak."""
    region = corner_for(key)
    before = current['corner_windows'][region]['peak_db']
    after = candidate['corner_windows'][region]['peak_db']
    if after>max(-20.,before)+1e-7:
        candidate['corner_guard'].append(region+'_peak')
    return dict(corner=region,peak_change_db=after-before)


class CornerMoves:
    """One discrete alternative per proposal; refresh the order after a cycle."""
    def __init__(self,rng,pairs=()):
        self.rng = rng
        self.pairs = list(pairs)
        self.pending = []
        self.countdown = 0

    def interleave(self,pixels,selected):
        while self.pairs:
            key,cell = self.pairs.pop(0)
            if selected[key//10]!=key%10:
                yield ((-1,key),cell)
        for move in pixels:
            if not self.countdown:
                if not self.pending:
                    # Rotate across the four assigned windows instead of allowing
                    # the two corners with more parameters to occupy every turn.
                    groups = [[10*i+int(v) for v in self.rng.permutation(n) if v!=selected[i]]
                              for i,n in enumerate(LIMITS)]
                    while any(groups):
                        for corner in ('UR','LR','UL','LL'):
                            available = [i for i,g in enumerate(groups) if g and PARAMETER_CORNERS[i]==corner]
                            if available:
                                i = min(self.rng.permutation(available),key=lambda j:LIMITS[j]-len(groups[j]))
                                self.pending.append(groups[i].pop())
                while self.pending:
                    key = self.pending.pop(0)
                    i,v = divmod(key,10)
                    if selected[i]!=v:
                        self.countdown = 2
                        yield ((-1,key),)
                        break
            self.countdown = max(0,self.countdown-1)
            yield move


def change(selected,toggles):
    key, = toggles
    i,v = divmod(key,10)
    if not 0<=i<len(LIMITS) or not 0<=v<LIMITS[i]:
        raise ValueError('Unknown corner setting')
    new = list(selected)
    new[i] = v
    return tuple(new)


def focus(metrics,frequencies,scattering,initial=None):
    """Rank all four windows on the complete two-port response."""
    f = np.asarray(frequencies)
    s21 = 20*np.log10(np.maximum(abs(scattering[:,1,0]),1e-15))
    peak = lambda a,b: float(s21[(f>=a)&(f<=b)].max())
    windows = window_metrics(f,s21)
    metrics.update(s21_12_db=peak(12,12),s21_12_5_db=peak(12.5,12.5),corner_windows=windows)
    if not metrics['feasible']:
        cost = .25*sum(w['cost'] for w in windows.values())
        metrics['window_cost'] = cost
        metrics['score'] += cost
        metrics['total'] += cost
        metrics['rank'] = (1,metrics['total'])
    if initial is not None:
        limits = {'worst_s11_db':-15.,'s21_12_db':-20.,'s21_12_5_db':-20.}
        blocked = [k for k,target in limits.items() if metrics[k]>max(target,initial[k])+1e-7]
        if metrics['worst_pass_s21_db'] < min(-1.5,initial['worst_pass_s21_db'])-1e-7:
            blocked.append('worst_pass_s21_db')
        if metrics['s21_4ghz_db'] > -20+1e-8:
            blocked.append('s21_4ghz_db')
        metrics['corner_guard'] = blocked


class CornerState(MixedState):
    """Replace a winding by Schur update, excluding both alternatives from simultaneous use."""
    def _reset(self, ids):
        self.ids = np.asarray(ids,dtype=int).copy()
        block = self.table.block(self.ids,self.ids)
        # Factor and invert once, instead of solving against a dense identity.
        self.inverse = inv(block,overwrite_a=True,check_finite=False)
        self._refresh_outputs()

