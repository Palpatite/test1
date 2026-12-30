"""Numerical regression tests for adaptive DBS scoring."""
import unittest
from dataclasses import replace

import numpy as np

from optimization import auto_dbs
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig


def network(n):
    s = np.zeros((n, 2, 2), complex)
    s[:, 1, 0] = s[:, 0, 1] = 1.
    s[-1, 1, 0] = 0.
    return s


class ScoreV2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = SearchConfig()
        self.f = (1., 2., 5., 10.)

    def costs(self, s, cfg=None):
        result = auto_dbs.diagnostics(s, self.f, cfg or self.cfg)
        return np.array([*result['guidance'].values(), result['fixed_cost']])

    def test_trapezoid_and_worst_on_irregular_grid(self):
        s = network(4)
        s[:3, 0, 0] = 10**(np.array([-13., -15., -15.])/20)
        # Squared excess [4,0,0] has mean area 0.5 and maximum 4.
        np.testing.assert_allclose(self.costs(s), 1.9*np.array([.25,.5,.4,.4,.4]))

    def test_singleton_bands_equal_weight_no_transition_or_cross_band_ripple(self):
        target = FilterTarget('multiband', (1.,2.), ((3.,4.),(9.,10.)),
                              passbands=((1.,2.),(5.,8.)))
        s = network(7)
        s[:, 1, 0] = 10**(np.array([0., -18., -80., -1., -1., -1., -30.])/20)
        result = auto_dbs.diagnostics(s, [1,3,4.5,5,6,8,10], replace(self.cfg, target=target))
        self.assertEqual(result['ripple'], 0.)
        self.assertAlmostEqual(result['fixed_cost'], .5)

    def test_loss_cannot_buy_matching_or_reward_more_reflection(self):
        s = network(4)
        s[:3, 1, 0] = .3
        baseline = self.costs(s)
        s[:3, 0, 0] = .5
        np.testing.assert_allclose(self.costs(s), baseline)
        self.assertAlmostEqual(auto_dbs.diagnostics(s, self.f, self.cfg)['max_loss'], .66)

    def test_reverse_uses_s12_and_custom_loss_allowance(self):
        cfg = replace(self.cfg, dbs_s22=True, target=FilterTarget(pass_s11_max_db=-10.,
                      pass_s21_min_db=10*np.log10(.6)))
        s = network(4)
        s[:3, 0, 1] = np.sqrt(.5)
        self.assertAlmostEqual(self.costs(s, cfg)[-1], .2*(10*np.log10(2.))**2)
        np.testing.assert_allclose(self.costs(s), 0.)
        s[:3, 1, 1] = np.sqrt(.4)
        self.assertAlmostEqual(self.costs(s, cfg)[-1], .2*(10*np.log10(4.))**2)

    def test_true_peak_and_ripple_active_in_every_phase(self):
        s = network(4)
        s[:3, 1, 0] = .3
        before = self.costs(s)
        s[1, 0, 0] = 10**(-13/20)
        np.testing.assert_allclose(self.costs(s)-before, .2)
        s = network(4)
        s[1, 1, 0] = 10**(-1/20)
        np.testing.assert_allclose(self.costs(s), .05)

    def test_fixed_score_adds_islands_once_preserving_feasible_rank(self):
        s = network(4)
        s[-1, 1, 0] = 10**(-18/20)
        m = dict(feasible=False, island_penalty=.3, score=9., total=9.3, rank=(1,9.3))
        auto_dbs.apply_score(m, s, self.f, self.cfg)
        self.assertEqual(m['score_version'], auto_dbs.SCORE_VERSION)
        self.assertAlmostEqual(m['score'], 1.)
        self.assertAlmostEqual(m['total'], 1.3)
        self.assertEqual(m['rank'], (1, m['total']))
        m.update(feasible=True, score=-2., total=-1.7, rank=(0,-1.7))
        auto_dbs.apply_score(m, network(4), self.f, self.cfg)
        self.assertEqual((m['score'],m['total'],m['rank']), (-2.,-1.7,(0,-1.7)))

    def test_flat_topped_peak_not_erased(self):
        s = network(5)
        s[1:3, 0, 0] = 10**(-12/20)
        result = auto_dbs.diagnostics(s, [1,2,3,4,10], self.cfg)
        self.assertAlmostEqual(result['reflection_peak'], 3.)

    def test_loss_integrated_on_frequency_axis(self):
        s = network(4)
        s[0, 1, 0] = 0.
        result = auto_dbs.diagnostics(s, self.f, self.cfg)
        self.assertAlmostEqual(result['loss'], .125)
