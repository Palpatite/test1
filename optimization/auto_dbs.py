"""Band-normalized search guidance and phase-independent checkpoint scoring."""
import numpy as np


SCORE_VERSION = 'dbs-v2'
# S21, effective S11, effective S22, stop, ripple, true reflection peaks
WEIGHTS = {
    '传输': (.55, .125, .125, .10, .05, .05),
    '匹配': (.30, .25, .25, .10, .05, .05),
    '综合': (.25, .20, .20, .25, .05, .05),
    '精修': (.25, .20, .20, .25, .05, .05),
}


def effective_reflection_power(reflection_power, transmission_power, target):
    """Only grant matching credit consistent with the specified power budget."""
    allowance = max(0., 1. - 10**(target.pass_s21_min_db/10)
                    - 10**(target.pass_s11_max_db/10))
    return np.maximum(reflection_power, 1. - transmission_power - allowance)


def _average(f, y):
    if len(f) == 1:
        return y[0]
    return np.trapezoid(y, f, axis=0)/(f[-1]-f[0])


def _cost(f, delta):
    squared = np.maximum(delta, 0.)**2
    return .6*_average(f, squared) + .4*squared.max(axis=0)


def _peak(y, limit):
    # Collapse flat runs first so a plateau needs a lower sample on each side.
    levels = y[np.r_[True, y[1:] != y[:-1]]]
    middle = levels[1:-1]
    peaks = middle[(levels[:-2] < middle) & (middle > levels[2:])]
    return peaks.max(initial=limit)-limit


def diagnostics(s, ghz, cfg):
    target = cfg.target
    f = np.asarray(ghz)
    order = np.argsort(f)
    f = f[order]
    power = np.abs(np.asarray(s)[order])**2
    db = 10*np.log10(np.maximum(power, 1.e-30))
    nports = 2 if cfg.dbs_s22 else 1
    reflection = power.diagonal(axis1=1, axis2=2)[:, :nports]
    transmission = power[:, ::-1].diagonal(axis1=1, axis2=2)[:, :nports]
    effective = effective_reflection_power(reflection, transmission, target)
    effective_db = 10*np.log10(np.maximum(effective, 1.e-30))
    true_db = db.diagonal(axis1=1, axis2=2)[:, :nports]
    loss = np.maximum(0., 1. - reflection - transmission)

    def bands(intervals):
        for lo, hi in intervals:
            band = slice(f.searchsorted(lo-1e-8), f.searchsorted(hi+1e-8, 'right'))
            if band.start == band.stop:
                raise ValueError(f'频带 {lo}–{hi} GHz 缺少采样点')
            yield band

    parts, losses = [], []
    ripple = peak = max_loss = violation = 0.
    worst_through, worst_reflection = np.inf, -np.inf
    for band in bands(target.pass_intervals):
        x = f[band]
        through = db[band, 1, 0]
        worst_through = min(worst_through, through.min())
        worst_reflection = max(worst_reflection, true_db[band].max())
        excess = np.column_stack((target.pass_s21_min_db-through,
                                  effective_db[band]-target.pass_s11_max_db))
        violation = max(violation, excess.max())
        band_ripple = np.ptp(through)
        band_peak = max(_peak(y, target.pass_s11_max_db) for y in true_db[band].T)
        ripple = max(ripple, band_ripple)
        peak = max(peak, band_peak)
        costs = _cost(x, excess)
        # With S22 disabled, assign both reflection weights to S11.
        parts.append((costs[0], costs[1], costs[-1], band_ripple**2, band_peak**2))
        losses.append(_average(x, loss[band]).mean())
        max_loss = max(max_loss, loss[band].max())

    stops = []
    for band in bands(target.stopbands):
        excess = db[band, 1, 0]-target.stop_s21_max_db
        violation = max(violation, excess.max())
        stops.append(_cost(f[band], excess))

    if violation <= 1.:
        phase = '精修'
    elif worst_through < -6:
        phase = '传输'
    elif worst_through < -3 or worst_reflection > -10:
        phase = '匹配'
    else:
        phase = '综合'

    terms = np.insert(np.mean(parts, axis=0), 3, np.mean(stops))
    guidance = {name: float(np.dot(weights, terms)) for name, weights in WEIGHTS.items()}
    return dict(phase=phase, loss=float(np.mean(losses)), max_loss=float(max_loss),
                ripple=float(ripple), reflection_peak=float(peak), guidance=guidance,
                fixed_cost=guidance['综合'], score_version=SCORE_VERSION)


def apply_score(metrics, s, ghz, cfg):
    """Preserve the original feasible ranking and count topology penalties once."""
    metrics.update(diagnostics(s, ghz, cfg))
    if not metrics['feasible']:
        score = metrics['fixed_cost']
        total = score + metrics['island_penalty']
        metrics.update(score=score, total=total, rank=(1, total))


def rank(metrics, phase):
    if metrics['feasible']:
        return metrics['rank']
    return (1,metrics['guidance'][phase] + metrics['island_penalty'])


def batch_size(strategy, phase, stale):
    if strategy == 'quick':
        return 4
    if strategy == 'fine':
        return 128
    base = {'传输':4,'匹配':16,'综合':32,'精修':64}[phase]
    return min(128,base*(2 if strategy=='deep' else 1) * (4 if stale else 1))


def check_grid(ghz, target):
    """Additional independent passband and stopband samples, excluding transitions."""
    grid = set(ghz)
    for lo,hi in (*target.pass_intervals,*target.stopbands):
        points = sorted(x for x in ghz if lo<=x<=hi)
        for a,b in zip(points,points[1:]):
            for k in (1,2,3):
                x = round(a+(b-a)*k/4,12)
                if x not in grid:
                    yield x
