"""Exploration guards admit tradeoffs without replacing the strict saved best."""
from dataclasses import replace
import unittest
import numpy as np

from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig, search, protection_limits, violates_protection
from optimization.nsga2 import objectives
from optimization.genetic import BottleneckWatch
from tests.test_mom_search import SyntheticOracle, TOPO, CELLS, base_mask


FREQS = (.5, 6., 7., 8., 9., 20.)
TARGET = FilterTarget('bandpass', (7., 8.), ((.5, 6.), (9., 20.)))


def response(low=-5., pass21=-2., pass11=-12., upper=-20.):
    s = np.zeros((6, 2, 2), complex)
    s[:, 0, 0] = 10**(-1/20)
    s[2:4, 0, 0] = 10**(pass11/20)
    s[:, 1, 0] = 10**(np.array([low, low, pass21, pass21, upper, upper])/20)
    return s


class BoundedExplorationTests(unittest.TestCase):
    def candidate(self, algorithm, changed):
        class Oracle(SyntheticOracle):
            def current_result(self):
                return changed if self.mask[CELLS[0]] else response()

            def propose_flip(self, row, col):
                nxt = Oracle(self.mask)
                nxt.mask[row, col] ^= True
                return nxt.mask, nxt.current_result()

            def evaluate_mask(self, mask):
                return Oracle(mask).current_result()

        config = SearchConfig(target=TARGET, scoring_mode='lower_stop_s21', bounded_exploration=True,
                              enhancement=algorithm, evaluation_budget=1, island_weight=0, dc_path_policy='connected')
        seed = base_mask()
        seed[CELLS[0]] = True
        return search(Oracle(base_mask()), TOPO, FREQS, config,
                      cells=(CELLS[0],), genetic_seeds=(seed,))

    def test_relaxed_candidates_never_overwrite_strict_best_all_algorithms(self):
        for algorithm in ('none', 'tabu', 'anneal', 'genetic', 'nsga2', 'map_elites', 'paper_ga'):
            with self.subTest(algorithm=algorithm):
                result = self.candidate(algorithm, response(low=-10, pass21=-2.2))
                self.assertFalse(result['history'][0]['guard_rejection'])
                self.assertFalse(result['history'][0]['new_best'])
                self.assertAlmostEqual(result['best']['lower_stop_s21_db'], -5.)

    def test_repaired_candidate_can_become_best_and_excess_is_rejected(self):
        for algorithm in ('none', 'nsga2', 'paper_ga'):
            with self.subTest(algorithm=algorithm):
                result = self.candidate(algorithm, response(low=-10))
                self.assertTrue(result['history'][0]['new_best'])
                result = self.candidate(algorithm, response(low=-10, pass21=-2.31))
                self.assertTrue(result['history'][0]['guard_rejection'])

    def test_each_allowance_is_fixed_to_start_and_validated(self):
        initial = dict(worst_s11_db=-12., worst_pass_s21_db=-2., upper_stop_s21_db=-20.)
        config = SearchConfig(target=TARGET, scoring_mode='lower_stop_s21', bounded_exploration=True)
        limits = protection_limits(initial, config)
        self.assertEqual(limits, dict(max_pass_s11_db=-10., min_pass_s21_db=-2.3, max_upper_stop_db=-19.))
        for key, bad in (('worst_s11_db', -9.9), ('worst_pass_s21_db', -2.31), ('upper_stop_s21_db', -18.9)):
            self.assertTrue(violates_protection(dict(initial, **{key: bad}), config, limits))
        self.assertEqual(protection_limits(initial, config, strict=True)['min_pass_s21_db'], -2.)
        for value in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                replace(config, explore_pass_s21_db=value)

    def test_lower_monitor_and_pareto_tradeoffs(self):
        watch = BottleneckWatch(FREQS, response(), target=TARGET, scoring_mode='lower_stop_s21')
        self.assertEqual(watch.frequencies, [.5, 6.])
        watch.update(response(low=-10, upper=-10), 3)
        self.assertEqual(watch.last, 3)
        self.assertEqual(objectives(dict(scoring_mode='lower_stop_s21', lower_stop_s21_db=-10.,
            worst_s11_db=-12., worst_pass_s21_db=-2., upper_stop_s21_db=-20.), TARGET), (-10., -12., 2., -20.))
