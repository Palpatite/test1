import unittest

import numpy as np

from desktop.fine_screen import SPOTS, _long_moves, dense_pass, spot_pass


def scattering(db):
    s = np.zeros((len(db), 2, 2), complex)
    s[:, 0, 0], s[:, 1, 0] = (10**(np.asarray(db).T/20))
    return s


class FineScreenTests(unittest.TestCase):
    def test_spot_accepts_s11_improvements_only_with_s21_guards(self):
        ref = np.array([[-10., -1.], [-8., -1.6], [-3., -9.5]])
        trial = np.array([[-11., -1.], [-8.6, -1.7], [-4., -9.5]])
        self.assertTrue(spot_pass(ref, trial))
        with_leak = trial.copy()
        with_leak[2, 1] = -9.49
        self.assertFalse(spot_pass(ref, with_leak))
        with_pass_loss = trial.copy()
        with_pass_loss[1, 1] = -1.9
        self.assertFalse(spot_pass(ref, with_pass_loss))

    def test_dense_guard_detects_unsampled_leakage_peak(self):
        ghz = np.array([.5, *SPOTS, 15., 20.])
        reference = scattering([[-20., -.5], [-10., -1.], [-8., -1.6],
                                 [-3., -9.5], [-3., -14.], [-3., -14.]])
        improved = scattering([[-20., -.5], [-11., -1.], [-8.6, -1.7],
                                [-4., -9.5], [-3., -13.], [-3., -14.]])
        self.assertTrue(dense_pass(reference, improved, ghz))
        improved[4, 1, 0] = 10**(-7/20)
        self.assertFalse(dense_pass(reference, improved, ghz))

    def test_larger_branch_mutations_are_unique_and_edge_connected(self):
        mask = np.zeros((7, 7), bool)
        moves = list(_long_moves(mask, tuple(np.ndindex(mask.shape)), np.random.default_rng(1), count=20))
        self.assertTrue(moves)
        self.assertEqual(len(moves), len(set(moves)))
        for move in moves:
            self.assertTrue(5 <= len(move) <= 8)
            reached = {move[0]}
            while True:
                new = {p for p in move if any(abs(p[0]-r)+abs(p[1]-c) == 1 for r, c in reached)}
                if new <= reached:
                    break
                reached |= new
            self.assertEqual(reached, set(move))
