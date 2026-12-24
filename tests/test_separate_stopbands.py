"""Separate physical stopbands without changing frequency samples or guards."""
import unittest

from optimization.filter_target import FilterTarget
from optimization.objective import score
from optimization.nsga2 import objectives


class SeparateStopbandTests(unittest.TestCase):
    def setUp(self):
        self.target = FilterTarget(kind='bandpass', passband=(7., 8.),
                                   stopbands=((.5, 6.), (9., 20.)))
        self.points = [(.5, -1., -10.), (6., -1., -10.),
                       (7., -20., -1.), (8., -20., -1.),
                       (9., -1., -30.), (20., -1., -30.)]

    def test_more_high_side_samples_do_not_dilute_low_side_cost(self):
        result = score(self.points, self.target)
        dense = score(self.points+[(f, -1., -30.) for f in range(10, 20)], self.target)
        self.assertEqual(result['score'], 50.)
        self.assertEqual(result['score'], dense['score'])
        self.assertEqual(result['lower_stop_violation_cost'], 100.)
        self.assertEqual(result['upper_stop_violation_cost'], 0.)

    def test_each_side_has_own_extremum_and_nsga_axis(self):
        result = score(self.points+[(5., -1., -8.), (10., -1., -25.)], self.target)
        self.assertEqual(result['lower_stop_frequency_ghz'], 5.)
        self.assertEqual(result['upper_stop_frequency_ghz'], 10.)
        self.assertEqual(objectives(result, self.target), (-5., -.5, 12., -5.))
        self.assertEqual(len(objectives(dict(result, scoring_mode='stop_s21', total=3.), self.target)), 1)

    def test_transition_excluded_and_feasible_rule_unchanged(self):
        points = [(f, a, -25. if f < 7 or f > 8 else b) for f, a, b in self.points]
        result = score(points+[(6.5, 0., 0.)], self.target)
        self.assertTrue(result['feasible'])
        self.assertEqual(result['score'], -5.)
        self.assertEqual(sum(b['points'] for b in result['stopband_metrics']), 4)

    def test_single_stopband_keeps_original_cost(self):
        target = FilterTarget()
        result = score([(.5, -20., -1.), (8., -20., -1.),
                        (10., -1., -10.), (20., -1., -20.)], target)
        self.assertEqual(result['score'], 50.)
        self.assertNotIn('lower_stop_s21_db', result)


if __name__ == '__main__':
    unittest.main()
