"""Validate the symmetry reduction against an independent full-size assembly."""
import unittest
from unittest.mock import patch

import numpy as np

from geometry.corner_lc_41x40 import MODULES
from geometry.pixel_design import ROOT, load_geometry
from geometry.stacked_lc_41x40 import Shape
from simulation.corner_lc_pair_41x40 import MirrorPair, paired_layout
from simulation.multi_bv_pngf import MultiBVNetwork


class TestCornerPair(unittest.TestCase):
    def test_outward_taps(self):
        g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        full, rect, settings, info = paired_layout(g, 'slim78', 2)
        self.assertEqual(info['reserved_pixels'], 156)
        self.assertEqual(info['link_um'], [6000, 6050, 50, 725])
        self.assertEqual(info['input_edge_um'], [6011, 6032, 725])
        self.assertAlmostEqual(sum(x for x, _ in settings['centres_mm']), 14)
        panel = full.rectangles_m*1e6
        area = lambda r: np.prod(r[:, 1::2]-r[:, ::2], axis=1).sum()
        self.assertAlmostEqual(area(panel), area(rect), places=5)
        self.assertAlmostEqual(area(rect[-6:]), 340000)

    def test_fold_and_modes(self):
        g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        with patch.dict(MODULES, {'mini': (Shape(1, 20, 5, 3, 74, bus=10), 'vertical')}):
            layout, rect, settings, info = paired_layout(g, 'mini', 1)
        self.assertEqual(info['minimum_gap_um'], 3)
        self.assertEqual(info['copies'], 2)
        self.assertEqual(len(settings['centres_mm']), 2)
        np.testing.assert_allclose((rect[-6:, 1::2]-rect[-6:, ::2]).min(axis=1), 100)
        self.assertEqual(rect[-4, 3], -650)
        self.assertEqual(rect[-4, 2], -750)
        half = MirrorPair(layout, g, settings)
        full = MultiBVNetwork(layout, g, settings)
        for f in (1e9, 4e9, 8e9, 18e9):
            # Small differences from the mirror image of the Sobol BV integration points.
            np.testing.assert_allclose(half.solve(f), full.solve(f), atol=2e-6, rtol=0)
