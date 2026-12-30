"""Branch-scale geometry proposals, without solver or search state."""
import unittest

import numpy as np

from optimization.branch_moves import branch_candidates, _terminal_paths
from optimization.pixel_topology import PixelTopology
from optimization.spatial_dbs import SpatialExplorer


class BranchTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((41, 45), bool)
        mask[20, :18] = mask[20, 27:] = True
        mask[11:30, 9:12] = True
        self.mask = mask
        topo = PixelTopology(mask.shape, (900,), (944,), False, allow_islands=False,
                             forbid_diagonal=True)
        self.allowed = set(np.ndindex(mask.shape)) - {(20, 0), (20, 44), (31, 10)}
        self.space = SpatialExplorer(topo, self.allowed, np.random.default_rng(3))

    def test_short_spurs_not_terminals(self):
        mask = np.zeros_like(self.mask)
        mask[20, 1:39] = mask[18:20, 12] = mask[13:20, 26] = True
        self.assertEqual({p[0] for p in _terminal_paths(mask)},
                         {(20, 1), (20, 38), (13, 26)})

    def test_repeated_short_spurs_do_not_split_a_long_arm(self):
        mask = np.zeros_like(self.mask)
        mask[20, 1:39] = mask[19, 3:36:4] = True
        self.assertEqual({p[0] for p in _terminal_paths(mask) if len(p) > 20},
                         {(20, 1), (20, 38)})

    def test_diverse_valid_bounded_and_mirrored(self):
        original = self.mask.copy()
        for mode in ('none', 'ud'):
            batch = list(branch_candidates(self.mask, self.space, mode))
            self.assertGreaterEqual(len({k for k, _ in batch[:6]}), 4)
            self.assertLessEqual(len(batch), 24)
            self.assertEqual(len({m.tobytes() for _, m in batch}), len(batch))
            for name, trial in batch:
                self.space.topology.validate(trial)
                if mode == 'ud':
                    np.testing.assert_array_equal(trial, trial[::-1])
                changes = set(map(tuple, np.argwhere(trial != original)))
                self.assertTrue(changes <= self.allowed)
                self.assertTrue(0 < len(changes) <= 48)
                if name == 'reattach':
                    self.assertTrue((trial & ~original).any() and (original & ~trial).any())
        np.testing.assert_array_equal(self.mask, original)

    def test_wide_branch_changes_whole_cross_section(self):
        for width in (2, 3):
            mask = self.mask.copy()
            mask[11:20, 9+width:12] = False
            batch = list(branch_candidates(mask, self.space, 'none'))
            self.assertTrue(any(k == 'trim' and not trial[11:14, 9:9+width].any()
                                for k, trial in batch))
            self.assertTrue(any(k == 'extend' and trial[8:11, 9:9+width].all()
                                for k, trial in batch))

    def test_no_editable_or_no_branch(self):
        self.assertFalse(list(branch_candidates(np.zeros_like(self.mask), self.space, 'none')))
        self.space.allowed.clear()
        self.assertFalse(list(branch_candidates(self.mask, self.space, 'none')))

    def test_reattach_moves_wide_strip_along_trunk(self):
        mask = self.mask.copy()
        mask[11:13] = False
        batch = list(branch_candidates(mask, self.space, 'none'))
        self.assertTrue(any(k == 'reattach' and not trial[13:20, 9:12].any()
                            and any(trial[13:21, x:x+3].all() for x in (5, 13))
                            for k, trial in batch))
