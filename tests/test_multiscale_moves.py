import unittest

import numpy as np

from optimization.multiscale_moves import adaptive_move, block_groups, pair_groups, update_heat
from optimization.restart_moves import RANGES


class MultiscaleMovesTest(unittest.TestCase):
    def test_tiling(self):
        for size in (2, 4):
            groups = block_groups((8, 8), np.ndindex(8, 8), size, 'none')
            self.assertEqual(len(groups), (8 // size)**2)
            self.assertEqual(set(groups[0]), set(np.ndindex(size, size)))
            self.assertCountEqual([p for group in groups for p in group], np.ndindex(8, 8))

    def test_mirror_incomplete_orbits_and_centre(self):
        cells = set(np.ndindex(9, 7)) - {(7, 2), (4, 3)}
        for size in (2, 4):
            groups = block_groups((9, 7), cells, size, 'ud')
            self.assertCountEqual([p for group in groups for p in group], cells - {(1, 2)})
            for group in groups:
                self.assertEqual(set(group), {(8-y, x) for y, x in group})

    def test_pair_mix(self):
        mask = np.indices((16, 16))[1] >= 8
        heat = np.zeros(mask.shape)
        heat[6, 7] = 20
        cells = set(np.ndindex(mask.shape)) - {(7, 7)}
        pairs = pair_groups(mask, cells, heat, 20, np.random.default_rng(42))
        self.assertEqual(pairs, pair_groups(mask, sorted(cells), heat, 20, np.random.default_rng(42)))
        self.assertEqual(len(pairs), 20)
        self.assertEqual(len(set(map(frozenset, pairs))), 20)
        self.assertEqual(set(pairs[0]), {(6, 7), (6, 8)})
        for a, b in pairs:
            self.assertNotEqual(a, b)
            self.assertTrue({a, b} <= cells)
        self.assertTrue(any(mask[a] == mask[b] for a, b in pairs))
        self.assertTrue(any(abs(y-r)+abs(x-c) > 2 for (y, x), (r, c) in pairs))

    def test_sparse_pairs(self):
        mask = np.zeros((9, 9), bool)
        heat = mask.astype(float)
        rng = np.random.default_rng(0)
        self.assertEqual(pair_groups(mask, [(0, 0)], heat, 4, rng), [])
        self.assertEqual(pair_groups(mask, [(0, 0), (8, 8)], heat, 4, rng), [((0, 0), (8, 8))])
        self.assertEqual(pair_groups(mask, np.ndindex(mask.shape), heat, 0, rng), [])

    def test_learning(self):
        heat = np.zeros((1, 5))
        for x, delta in enumerate((.001, .5, 100., -.5)):
            update_heat(heat, ((0, x),), delta, False)
        self.assertGreater(heat[0, 0], heat[0, 1])
        self.assertGreater(heat[0, 2], heat[0, 1])
        self.assertGreater(heat[0, 3], heat[0, 1])
        prior = heat.copy()
        update_heat(heat, ((0, 3), (0, 4)), -.1, True)
        self.assertTrue(np.all(heat[:, :3] < prior[:, :3]))
        self.assertGreater(heat[0, 4], 0)

    def test_perturbation(self):
        mask = np.indices((16, 16))[1] >= 8
        before = mask.copy()
        cells = set(np.ndindex(mask.shape)) - {(0, 0)}
        heat = np.zeros(mask.shape)
        heat[2, 2] = 30
        for level, (low, high) in enumerate(RANGES):
            move = adaptive_move(mask, cells, heat, np.random.default_rng(1), level)
            self.assertEqual(move, adaptive_move(mask, sorted(cells), heat, np.random.default_rng(1), level))
            self.assertTrue(low <= len(move) <= high)
            self.assertEqual(len(move), len(set(move)))
            self.assertTrue(set(move) <= cells)
            self.assertIn((2, 2), move)
            self.assertTrue(any(x in (7, 8) for y, x in move))
        np.testing.assert_array_equal(mask, before)
        self.assertEqual(adaptive_move(mask, [], heat, np.random.default_rng(1), 0), ())
