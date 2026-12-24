"""Meet the sampled RF limits first, then suppress the worst stopband leakage."""
import math
from optimization.filter_target import target_from


PASSBAND_GHZ = (0.5, 8.0)
STOPBAND_GHZ = (10.0, 20.0)
PASS_S11_MAX_DB = -15.0
PASS_S21_MIN_DB = -1.5
STOP_S21_MAX_DB = -20.0

SCORING_MODES = {'all': '综合指标', 'pass_s21': '仅优化通带 S21', 'pass_s11': '仅优化通带 S11',
                 'stop_s21': '仅优化阻带 S21', 'stop_s11': '仅优化阻带 S11（增强反射）',
                 'lower_stop_s21': '低侧阻带 S21 · 零点探索'}
SINGLE_METRICS = {'pass_s11': ('worst_s11_db',1), 'pass_s21': ('worst_pass_s21_db',-1),
                  'stop_s21': ('worst_stop_s21_db',1), 'stop_s11': ('lowest_stop_s11_db',-1),
                  'lower_stop_s21': ('lower_stop_s21_db',1)}


def score(points, target=None):
    """Score (GHz, S11 dB, S21 dB) samples; lower is better.

    Infeasible samples get a positive violation cost. Once feasible, the
    score is the negated headroom of the worst stopband point (zero or less).
    """
    points = list(points)
    target = target_from(target)
    if any(not all(math.isfinite(v) for v in row) for row in points):
        raise ValueError('All values must be finite')
    endpoints = target.endpoints
    tol = 1e-8  # GHz
    if any(not any(abs(r[0] - edge) <= tol for r in points) for edge in endpoints):
        raise ValueError(f'Data must include band endpoints {endpoints} GHz')
    band = [r for r in points if target.is_passband(r[0], tol)]
    stop = [r for r in points if any(a-tol <= r[0] <= b+tol for a, b in target.stopbands)]
    worst_s11 = max(r[1] for r in band)
    worst_pass_s21 = min(r[2] for r in band)
    worst_stop = max(r[2] for r in stop)
    feasible = (worst_s11 <= target.pass_s11_max_db and worst_pass_s21 >= target.pass_s21_min_db
                and worst_stop <= target.stop_s21_max_db)

    def mean_square(values):
        return sum(max(0., v)**2 for v in values) / len(values)

    stopband_metrics = []
    for a, b in target.stopbands:
        samples = [r for r in stop if a-tol <= r[0] <= b+tol]
        worst = max(samples, key=lambda r: r[2])
        stopband_metrics.append(dict(start_ghz=a, end_ghz=b, points=len(samples),
                                     worst_s21_db=worst[2], worst_frequency_ghz=worst[0],
                                     violation_cost=mean_square([r[2]-target.stop_s21_max_db for r in samples])))
    # Each physical stopband has equal weight, independent of its sample count.
    stop_cost = sum(item['violation_cost'] for item in stopband_metrics)/len(stopband_metrics)
    side_metrics = {}
    if target.kind == 'bandpass':
        for side, item in zip(('lower', 'upper'), stopband_metrics):
            side_metrics.update({f'{side}_stop_s21_db': item['worst_s21_db'],
                                 f'{side}_stop_frequency_ghz': item['worst_frequency_ghz'],
                                 f'{side}_stop_violation_cost': item['violation_cost']})
    violation = (mean_square([r[1] - target.pass_s11_max_db for r in band])
                 + mean_square([target.pass_s21_min_db - r[2] for r in band])
                 + stop_cost)
    return dict(score=worst_stop - target.stop_s21_max_db if feasible else violation,
                feasible=feasible, violation_cost=violation, worst_s11_db=worst_s11,
                worst_pass_s21_db=worst_pass_s21, worst_stop_s21_db=worst_stop,
                worst_stop_attenuation_db=-worst_stop, pass_points=len(band), stop_points=len(stop),
                lowest_stop_s11_db=min(r[1] for r in stop),
                lowest_stop_s11_frequency_ghz=min(stop,key=lambda r:r[1])[0],
                stopband_metrics=stopband_metrics, stopband_evaluation='equal_band_mean_square_v1',
                **side_metrics)
