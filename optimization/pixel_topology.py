"""Shared-edge constraints and floating-island measurements for pixel masks."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label


@dataclass(frozen=True)
class TopologyResult:
    connected: bool
    singletons: int
    floating_islands: int
    floating_pixels: int
    require_connected: bool = True
    ports_attached: bool = True

    @property
    def valid(self):
        return (self.connected == self.require_connected and self.ports_attached
                and self.singletons == 0)


@dataclass(frozen=True)
class PixelTopology:
    shape: tuple
    left: tuple
    right: tuple
    require_connected: bool = True

    @classmethod
    def from_layout(cls, layout, require_connected=True):
        contacts = [set(), set()]
        split = np.mean(layout.rectangles_m[np.concatenate(layout.port_nodes), :2])
        for a, b in layout.ends:
            owner_a, owner_b = layout.owners[[a, b]]
            if (owner_a == -1) == (owner_b == -1):
                continue
            fixed, owner = (a, owner_b) if owner_a == -1 else (b, owner_a)
            side = int(np.mean(layout.rectangles_m[fixed, :2]) > split)
            contacts[side].add(int(owner))
        if not all(contacts):
            raise ValueError('Both ports must have an edge contact with the design region')
        return cls(layout.shape, *(tuple(sorted(s)) for s in contacts), require_connected)

    def inspect(self, mask):
        mask = np.asarray(mask)
        if mask.shape != self.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError('Expected a binary pixel mask with the configured shape')
        labs, count = label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        flat = labs.ravel()
        left = set(flat[list(self.left)]) - {0}
        right = set(flat[list(self.right)]) - {0}
        connected = bool(left & right)
        sizes = np.bincount(flat, minlength=count+1)
        floating = set(range(1, count+1)) - left - right
        return TopologyResult(connected, sum(int(sizes[i] == 1) for i in floating),
                              sum(int(sizes[i] > 1) for i in floating),
                              sum(int(sizes[i]) for i in floating if sizes[i] > 1),
                              self.require_connected, bool(left and right))

    def validate(self, mask):
        result = self.inspect(mask)
        if not result.valid:
            path = ('P1–P2 必须共边连通' if self.require_connected else
                    '带通目标禁止 P1–P2 存在连续金属直通路径，请选择断开的起始版图')
            raise ValueError(f'初始版图不符合拓扑约束：{path}；两端须接触设计区，禁止单格孤岛')
        return result
