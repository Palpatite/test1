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

    def __post_init__(self):
        object.__setattr__(self, 'passband', tuple(self.passband))
        object.__setattr__(self, 'stopbands', tuple(tuple(b) for b in self.stopbands))
        if self.kind not in ('lowpass', 'bandpass', 'highpass'):
            raise ValueError('请选择低通、带通或高通')
        if len(self.passband) != 2 or len(self.stopbands) != (2 if self.kind == 'bandpass' else 1):
            raise ValueError('通阻带定义与滤波器类型不一致')
        bands = (self.passband, *self.stopbands)
        if any(len(b) != 2 or not all(math.isfinite(x) for x in b) or not 0 < b[0] < b[1] <= 20
               for b in bands):
            raise ValueError('各频带需满足 0 < 下限 < 上限 ≤ 20 GHz；当前不计算直流')
        p, stops = self.passband, self.stopbands
        valid = (p[1] < stops[0][0] if self.kind == 'lowpass' else stops[0][1] < p[0]
                 if self.kind == 'highpass' else stops[0][1] < p[0] < p[1] < stops[1][0])
        if not valid:
            raise ValueError('通带、过渡带和阻带的顺序不正确，过渡带宽度必须大于零')
        values = (self.pass_s11_max_db, self.pass_s21_min_db, self.stop_s21_max_db)
        if not all(math.isfinite(x) and x <= 0 for x in values):
            raise ValueError('S 参数阈值须为有限数，且不大于 0 dB')

    @property
    def endpoints(self):
        return tuple(sorted({f for b in (self.passband, *self.stopbands) for f in b}))

    @property
    def span(self):
        return self.endpoints[0], self.endpoints[-1]

    @property
    def transitions(self):
        bands = sorted((self.passband, *self.stopbands))
        return tuple((a[1], b[0]) for a, b in zip(bands, bands[1:]))

    @property
    def probes(self):
        if self == FilterTarget():
            return (4.25, 8., 10.), (0, 0, 1)
        p = self.passband
        return ((p[0]+p[1])/2, p[0], p[1], *(sum(b)/2 for b in self.stopbands)), (
            0, 0, 0, *(1 for _ in self.stopbands))


def target_from(value=None):
    return value if isinstance(value, FilterTarget) else FilterTarget(**(value or {}))
