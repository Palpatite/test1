"""Shared-edge constraints and floating-island measurements for pixel masks."""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import label


def diagonal_windows(mask):
    """Find 2x2 checkerboards in either orientation, without wrapping edges."""
    a, b = mask[:-1, :-1], mask[:-1, 1:]
    c, d = mask[1:, :-1], mask[1:, 1:]
    return (a == d) & (b == c) & (a != b)


def clean_generated(mask, topology, config, rng, symmetry='none'):
    """Repair generated patterns only. Imported layouts and DBS trials stay untouched."""
    if config.forbid_diagonal:
        mask = mask.copy()
        # Filling preserves connected paths. Removing cannot bridge separate ports.
        fill = topology.require_connected is True
        while True:
            y, x = np.nonzero(diagonal_windows(mask))
            if not len(y):
                break
            # Mirror the choice of column across symmetric windows. Each pass
            # changes at least one bit monotonically, including central windows.
            width = mask.shape[1]
            right = rng.integers(2, size=width-1)
            if symmetry in ('lr', 'quad'):
                half = (width-1)//2
                if half:
                    right[-half:] = 1-right[:half][::-1]
            col = x + right[x]
            row = y + (mask[y, col] == fill)
            mask[row, col] = fill
            if symmetry in ('lr', 'quad'):
                mask[row, width-1-col] = fill
    return mask if config.allow_islands else topology.prune_random(mask)


PATH_POLICIES = {'auto': '按类型默认', 'connected': '必须直通',
                 'disconnected': '禁止直通', 'unrestricted': '允许直通或不直通'}


def connection_requirement(target, policy='auto', *, has_bv=False):
    """Explicit choices override defaults for the filter type and BV structure."""
    if policy not in PATH_POLICIES:
        raise ValueError(f'Unknown connection policy: {policy}')
    if policy != 'auto':
        return {'connected': True, 'disconnected': False, 'unrestricted': None}[policy]
    kind = getattr(target, 'kind', target)
    if kind == 'lowpass':
        return True
    if kind == 'bandpass' and not has_bv:
        return False
    if kind in ('bandpass', 'highpass', 'multiband'):
        return None
    raise ValueError(f'Unknown filter kind: {kind}')


def path_policy(target, policy='auto', *, has_bv=False):
    return {True: 'connected', False: 'disconnected', None: 'unrestricted'}[connection_requirement(target, policy, has_bv=has_bv)]


@dataclass(frozen=True)
class TopologyResult:
    connected: bool
    singletons: int
    floating_islands: int
    floating_pixels: int
    require_connected: bool | None = True
    ports_attached: bool = True
    allow_islands: bool = field(default=True, kw_only=True)

    diagonal_conflicts: int = field(default=0, kw_only=True)

    def check_geometry(self):
        if self.diagonal_conflicts:
            raise ValueError(f'起点含 {self.diagonal_conflicts} 处像素对角接触，请更换起点或取消「禁止对角接触」')
        if not self.allow_islands and self.floating_islands:
            raise ValueError(f'起点含 {self.floating_islands} 个浮置孤岛（{self.floating_pixels} 格），'
                             '请更换起点或勾选「允许孤岛」')

    @property
    def valid(self):
        return ((self.require_connected is None or self.connected == self.require_connected)
                and not self.diagonal_conflicts and self.ports_attached and (self.allow_islands or not self.floating_islands))


@dataclass(frozen=True)
class PixelTopology:
    has_bv = False
    shape: tuple
    left: tuple
    right: tuple
    require_connected: bool | None = True

    allow_islands: bool = field(default=True, kw_only=True)

    forbid_diagonal: bool = field(default=False, kw_only=True)

    def diagonal_count(self, mask):
        return int(np.count_nonzero(diagonal_windows(mask))) if self.forbid_diagonal else 0

    def prune_random(self, mask):
        """Remove floating components from a generated draw only, retaining BV contacts."""
        labs, _ = label(mask)
        anchors = [*self.left, *self.right, *getattr(self, 'ground_pixels', ())]
        for group in getattr(self, 'contact_groups', ()):
            anchors.extend(group)
        return mask & np.isin(labs, labs.ravel()[anchors])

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
                              len(floating), sum(int(sizes[i]) for i in floating),
                              self.require_connected, bool(left and right), allow_islands=self.allow_islands,
                              diagonal_conflicts=self.diagonal_count(mask))

    def validate(self, mask):
        result = self.inspect(mask)
        result.check_geometry()
        if not result.valid:
            path = ('两端连通状态不限' if self.require_connected is None else
                    'P1–P2 必须共边连通' if self.require_connected else
                    '本起点类别要求P1–P2无连续金属直通路径')
            raise ValueError(f'初始版图不符合拓扑约束：{path}；两端须接触设计区')
        return result
