"""Serializable filter specifications shared by scoring, sampling and displays."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FilterTarget:
    kind: str = 'lowpass'
    passband: tuple = (.5, 8.)
    stopbands: tuple = ((10., 20.),)
    pass_s11_max_db: float = -15.
    pass_s21_min_db: float = -1.5
    stop_s21_max_db: float = -20.
    passbands: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'passband', tuple(self.passband))
        object.__setattr__(self, 'stopbands', tuple(tuple(b) for b in self.stopbands))
        object.__setattr__(self, 'passbands', tuple(tuple(b) for b in self.passbands))
        if self.kind not in ('lowpass', 'bandpass', 'highpass', 'multiband'):
            raise ValueError('请选择低通、带通、高通或多通带')
        multi = self.kind == 'multiband'
        if multi:
            if len(self.passbands) < 2:
                raise ValueError('多通带至少需要两个通带')
            if self.passband != self.passbands[0]:
                raise ValueError('多通带的兼容passband字段必须等于第一通带')
        if (len(self.passband) != 2 or (not multi and (self.passbands or
                len(self.stopbands) != (2 if self.kind == 'bandpass' else 1)))):
            raise ValueError('通阻带定义与滤波器类型不一致')
        bands = (*self.pass_intervals, *self.stopbands)
        if any(len(b) != 2 or not all(math.isfinite(x) for x in b) or not 0 <= b[0] < b[1] <= 20
               for b in bands):
            raise ValueError('各频带需满足 0 ≤ 下限 < 上限 ≤ 20 GHz；0 GHz仅是目标边界，不计算直流')
        p, stops = self.passband, self.stopbands
        if multi:
            sequence = sorted([(b, 'pass') for b in self.pass_intervals]+[(b, 'stop') for b in stops])
            expected = (['pass', 'stop']*len(self.pass_intervals) if len(stops) == len(self.pass_intervals) else
                        ['stop']+['pass', 'stop']*len(self.pass_intervals))
            valid = ([kind for _, kind in sequence] == expected
                     and tuple(sorted(self.pass_intervals)) == self.pass_intervals
                     and tuple(sorted(stops)) == stops
                     and all(a[0][1] < b[0][0] for a, b in zip(sequence, sequence[1:])))
        else:
            valid = (all(b[0] > 0 for b in bands) and (p[1] < stops[0][0] if self.kind == 'lowpass'
                     else stops[0][1] < p[0] if self.kind == 'highpass'
                     else stops[0][1] < p[0] < p[1] < stops[1][0]))
        if not valid:
            raise ValueError('通带、过渡带和阻带的顺序不正确，过渡带宽度必须大于零')
        values = (self.pass_s11_max_db, self.pass_s21_min_db, self.stop_s21_max_db)
        if not all(math.isfinite(x) and x <= 0 for x in values):
            raise ValueError('S 参数阈值须为有限数，且不大于 0 dB')

    @property
    def pass_intervals(self):
        return self.passbands if self.kind == 'multiband' else (self.passband,)

    def is_passband(self, frequency, tolerance=1e-8):
        return any(a-tolerance <= frequency <= b+tolerance for a, b in self.pass_intervals)

    @property
    def endpoints(self):
        # A DC design boundary is never requested from the positive-frequency solver.
        return tuple(sorted({f for b in (*self.pass_intervals, *self.stopbands) for f in b if f > 0}))

    @property
    def span(self):
        values = [f for b in (*self.pass_intervals, *self.stopbands) for f in b]
        return min(values), max(values)

    @property
    def transitions(self):
        bands = sorted((*self.pass_intervals, *self.stopbands))
        return tuple((a[1], b[0]) for a, b in zip(bands, bands[1:]))

    @property
    def probes(self):
        if self == FilterTarget():
            return (4.25, 8., 10.), (0, 0, 1)
        passed = tuple(f for a, b in self.pass_intervals for f in ((a+b)/2, a, b) if f > 0)
        return (*passed, *(sum(b)/2 for b in self.stopbands)), (0,)*len(passed)+(1,)*len(self.stopbands)

    def sample_plan(self, base=(.5, *range(1, 21))):
        a, b = self.span
        values = {*self.endpoints, *(f for f in base if a <= f <= b and f > 0)}
        if self.kind in ('bandpass', 'multiband'):
            values.update(round(x+(y-x)*q, 12) for x, y in self.pass_intervals for q in (.25, .5, .75))
            if self.kind == 'bandpass':
                x, y = self.passband
                values.update(round(.5*k, 12) for k in range(math.floor(x*2)+1, math.ceil(y*2))
                              if x < .5*k < y)
            elif a == 0:
                values.add(min(.1, self.pass_intervals[0][1]/4))
        return tuple(sorted(values))


def target_from(value=None):
    return value if isinstance(value, FilterTarget) else FilterTarget(**(value or {}))
