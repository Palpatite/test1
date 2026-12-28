"""Pixel connectivity with an exact, fixed BV landing joining contacted pixels."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from optimization.pixel_topology import PixelTopology, TopologyResult


@dataclass(frozen=True)
class BVTopologyResult(TopologyResult):
    signal_ground_connected: bool = False
    require_ground_connection: bool = True

    @property
    def valid(self):
        return super().valid and (self.signal_ground_connected or not self.require_ground_connection)


@dataclass(frozen=True)
class BVTopology(PixelTopology):
    has_bv = True
    ground_pixels: tuple = ()
    require_ground_connection: bool = True

    def inspect(self, mask):
        a = np.asarray(mask)
        if a.shape != self.shape or not np.isin(a, (0, 1)).all():
            raise ValueError('Expected binary BV pixel mask')
        labs, count = label(a, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        flat = labs.ravel()
        grounded = set(flat[list(self.ground_pixels)])-{0}
        # A fixed contact can bridge diagonal or disconnected pixel fragments.
        canonical = min(grounded) if grounded else None
        def remap(values):
            return {canonical if v in grounded else int(v) for v in values if v}
        left, right = remap(flat[list(self.left)]), remap(flat[list(self.right)])
        attached = (set(flat[list(self.left)]) | set(flat[list(self.right)]) | grounded)-{0}
        floating = set(range(1, count+1))-attached
        sizes = np.bincount(flat, minlength=count+1)
        grounded_signal = bool(grounded & (set(flat[list(self.left)]) | set(flat[list(self.right)])))
        return BVTopologyResult(bool(left & right), int(sum(sizes[i] == 1 for i in floating)),
                                len(floating), sum(int(sizes[i]) for i in floating),
                                self.require_connected, bool(left and right), grounded_signal,
                                self.require_ground_connection, allow_islands=self.allow_islands,
            diagonal_conflicts=self.diagonal_count(a))

    def validate(self, mask):
        result = self.inspect(mask)
        result.check_geometry()
        if not result.valid:
            raise ValueError('BV版图不满足所选P1–P2直通约束，或BV落点未通过M1接入端口信号网络')
        return result
