"""Meet the sampled RF limits first, then suppress the worst stopband leakage."""
import math
from optimization.filter_target import target_from


PASSBAND_GHZ = (0.5, 8.0)
STOPBAND_GHZ = (10.0, 20.0)
PASS_S11_MAX_DB = -15.0
PASS_S21_MIN_DB = -1.5
STOP_S21_MAX_DB = -20.0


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
    band = [r for r in points if target.passband[0]-tol <= r[0] <= target.passband[1]+tol]
    stop = [r for r in points if any(a-tol <= r[0] <= b+tol for a, b in target.stopbands)]
    worst_s11 = max(r[1] for r in band)
    worst_pass_s21 = min(r[2] for r in band)
    worst_stop = max(r[2] for r in stop)
    feasible = (worst_s11 <= target.pass_s11_max_db and worst_pass_s21 >= target.pass_s21_min_db
                and worst_stop <= target.stop_s21_max_db)

    def mean_square(values):
        return sum(max(0., v)**2 for v in values) / len(values)

    violation = (mean_square([r[1] - target.pass_s11_max_db for r in band])
                 + mean_square([target.pass_s21_min_db - r[2] for r in band])
                 + mean_square([r[2] - target.stop_s21_max_db for r in stop]))
    return dict(score=worst_stop - target.stop_s21_max_db if feasible else violation,
                feasible=feasible, violation_cost=violation, worst_s11_db=worst_s11,
                worst_pass_s21_db=worst_pass_s21, worst_stop_s21_db=worst_stop,
                worst_stop_attenuation_db=-worst_stop, pass_points=len(band), stop_points=len(stop))
