import unittest
from itertools import islice

import numpy as np
from scipy.ndimage import label

from optimization.growth import dual_candidates
from optimization.pixel_topology import PixelTopology, diagonal_windows
from optimization.tree_growth import TREE_STYLES, tree_candidates


def topology(h=50, w=51, connected=False):
    start = (h // 2) * w
    return PixelTopology((h, w), (start,), (start+w-1,), connected,
                         forbid_diagonal=True, allow_islands=False)


def batch(top, seed, mode='ud', start=0):
    draws = tree_candidates(top, np.random.default_rng(seed), mode, 6, None, start_style=start)
    return list(islice(draws, 6))


class TreeGrowthTests(unittest.TestCase):
    def test_crossing_coupled_arms_and_port_width(self):
        self.assertEqual(len(set(TREE_STYLES)), 6)
        for h, w in ((50, 51), (51, 50)):
            top = topology(h, w)
            for mode in ('none', 'ud'):
                for seed in range(8):
                    masks = batch(top, seed, mode)
                    self.assertEqual(len({m.tobytes() for m in masks}), 6)
                    for m in masks:
                        top.validate(m)
                        if mode == 'ud':
                            np.testing.assert_array_equal(m, m[::-1])
                        for col in (0, w-1):
                            self.assertIn(m[:, col].sum(), (2, 3))
                        labs, n = label(m)
                        self.assertEqual(n, 2)
                        left = labs == labs[h//2, 0]
                        right = labs == labs[h//2, -1]
                        self.assertTrue(left[:, w//2+1:].any() and right[:, :w//2].any())
                        overlaps = [np.count_nonzero((left[d:] & right[:-d]) |
                                                     (right[d:] & left[:-d]), axis=1)
                                    for d in (2, 3)]
                        self.assertTrue(any(((v >= 6) & (v <= 12)).any() for v in overlaps))

    def test_connected_and_reproducible(self):
        top = topology(connected=True)
        masks = batch(top, 9, start=3)
        self.assertEqual(len(masks), 6)
        np.testing.assert_array_equal(masks, batch(top, 9, start=3))
        for mask in masks:
            top.validate(mask)
            self.assertFalse(diagonal_windows(mask).any())
            np.testing.assert_array_equal(mask, mask[::-1])

    def test_stop_and_small_fallback(self):
        rng = np.random.default_rng(1)
        self.assertEqual(list(tree_candidates(topology(), rng, 'ud', 2, lambda: False)), [])
        small = topology(7, 9)
        expected = dual_candidates(small, np.random.default_rng(1), 'ud', 1, None, start_style=2)
        actual = tree_candidates(small, rng, 'ud', 1, None, start_style=2)
        np.testing.assert_array_equal(next(actual), next(expected))

    def test_style_order_at_mid_column_and_minimum_size(self):
        for h, w in ((25, 25), (30, 26), (32, 46), (50, 51)):
            for seed in range(12):
                masks = batch(topology(h, w), seed, start=2)
                runs = [label(m[:h//2, w//2])[1] for m in masks]
                self.assertEqual(runs, [3, 4, 4, 2, 2, 2])
                self.assertTrue(all(m[0].sum() == 0 for m in masks))

    def test_connected_keeps_the_finger_gap(self):
        for seed in range(8):
            for m in batch(topology(connected=True), seed):
                runs = label(m[:25, 25])[1]
                self.assertGreaterEqual(runs, 3)
