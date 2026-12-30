import unittest

import numpy as np
from scipy.ndimage import label

from optimization import multiscale as ms
from optimization.pixel_topology import PixelTopology


class GrowthTests(unittest.TestCase):
    def test_styles_cycle_and_masks_are_distinct(self):
        top = PixelTopology((31, 40), (600,), (639,), False, allow_islands=False, forbid_diagonal=True)
        self.assertEqual(len(ms.GROWTH_STYLES), 6)
        rng = np.random.default_rng(42)
        draws = ms.dual_candidates(top, np.random.default_rng(42), 'none', 6, None, start_style=4)
        keys = set()
        for style in (4, 5, 0, 1, 2, 3):
            mask = next(draws)
            np.testing.assert_array_equal(mask, ms.dual_growth(top, rng, 'none', style))
            top.validate(mask)
            keys.add(mask.tobytes())
        self.assertEqual(len(keys), 6)

    def test_port_constraints_and_nonuniform_width(self):
        for h, w in ((1, 7), (5, 5), (21, 36), (50, 51)):
            for connected in (True, False):
                top = PixelTopology((h,w), (w*(h//2),), (w*(h//2+1)-1,), connected,
                                    allow_islands=False, forbid_diagonal=True)
                for style in range(6):
                    mask = ms.dual_growth(top, np.random.default_rng(style), 'ud', style)
                    top.validate(mask)
                    np.testing.assert_array_equal(mask, mask[::-1])
                    if not connected:
                        sizes = np.bincount(label(mask)[0].ravel())[1:]
                        self.assertGreaterEqual(sizes.min(), sizes.sum()/4)
                    if h >= 21:
                        squares = mask[1:,1:] & mask[:-1,1:] & mask[1:,:-1] & mask[:-1,:-1]
                        self.assertGreater(squares.sum(), .1*mask.sum())
                        self.assertFalse(mask[h//2].all())
