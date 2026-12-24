"""Check the two-layout solve and the archived 4 GHz transplant geometry."""
import unittest

import numpy as np

from geometry.stacked_lc_41x40 import clearance
from simulation.hybrid_layout_41x40 import BEST, PAIR, hybrid, load_inputs
from simulation.hybrid_trial_41x40 import frequencies, pair_solve


class HybridTrialTest(unittest.TestCase):
    def test_zeroing_removed_currents_matches_direct_submatrix(self):
        rng = np.random.default_rng(4150)
        a = rng.normal(size=(70, 70))+1j*rng.normal(size=(70, 70))
        z = a+a.T+30*np.eye(70)
        removed = np.array([5, 8, 16, 68, 69])
        pair, err = pair_solve(z, removed, 50.)
        self.assertLess(err, 1e-11)
        for result, matrix in zip(pair, (z, np.delete(np.delete(z, removed, 0), removed, 1))):
            v = np.linalg.solve(matrix, np.eye(len(matrix), 2))
            np.testing.assert_allclose(result, np.eye(2)-100*v[:2], atol=1e-10)

    @unittest.skipUnless(BEST.is_file() and (PAIR/'reserved_mask.npy').is_file(),
                         'Requires the local historical run and resonator geometry')
    def test_footprints_contacts_and_sampling(self):
        g, old, mask, wired, f, _ = load_inputs()
        self.assertEqual(int((mask & ~wired).sum()), 70)
        self.assertEqual(int((wired & ~mask).sum()), 4)
        freq = frequencies(f)
        self.assertTrue(np.isin([*f, 3.95, 4., 4.05, 6.625, 7.125, 8.4], freq).all())
        cases, removed = hybrid(g, old, wired)
        for name, n in [('four_bv', 4), ('two_bv', 2)]:
            layout, metal, settings = cases[name]
            self.assertAlmostEqual(clearance(metal), 3.)
            self.assertEqual(len(settings['centres_mm']), n)
        self.assertEqual(len(cases['four_bv'][0].ends)+2-len(removed),
                         len(cases['two_bv'][0].ends))
