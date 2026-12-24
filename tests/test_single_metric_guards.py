"""Optional fixed-start RF guards on single-metric searches."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from desktop.result_files import save_target_description
from optimization.mom_search import SearchConfig, search
from tests.test_mom_search import SyntheticOracle, FREQS, TOPO, CELLS, base_mask
from tests.test_scoring_modes import response


class SingleMetricGuardTests(unittest.TestCase):
    def run_candidate(self, mode, changed, protect=True, algorithm='none'):
        class Oracle(SyntheticOracle):
            def current_result(self):
                return changed if self.mask[CELLS[0]] else response(-20, -3, -25)

            def propose_flip(self, row, col):
                nxt = Oracle(self.mask)
                nxt.mask[row, col] ^= True
                return nxt.mask, nxt.current_result()

            def evaluate_mask(self, mask):
                return Oracle(mask).current_result()

        config = SearchConfig(scoring_mode=mode, protect_other_metrics=protect,
                              enhancement=algorithm, evaluation_budget=1)
        seed = base_mask()
        seed[CELLS[0]] = True
        return search(Oracle(base_mask()), TOPO, FREQS, config, cells=(CELLS[0],), genetic_seeds=(seed,))

    def test_s21_guard_blocks_worse_passband_s11(self):
        changed = response(-10, -2, -25)
        free = self.run_candidate('pass_s21', changed, False)
        guarded = self.run_candidate('pass_s21', changed)
        self.assertEqual(free['accepted_moves'], 1)
        self.assertEqual(guarded['accepted_moves'], 0)
        self.assertTrue(guarded['history'][0]['guard_rejection'])
        self.assertAlmostEqual(guarded['guard_limits']['max_pass_s11_db'], -20)

    def test_s11_guard_blocks_worse_passband_s21(self):
        changed = response(-25, -5, -25)
        self.assertEqual(self.run_candidate('pass_s11', changed, False)['accepted_moves'], 1)
        result = self.run_candidate('pass_s11', changed)
        self.assertEqual(result['accepted_moves'], 0)
        self.assertAlmostEqual(result['guard_limits']['min_pass_s21_db'], -3)

    def test_both_modes_block_worse_stopband_leakage(self):
        for mode, data in (('pass_s11', response(-25, -3, -20)),
                           ('pass_s21', response(-20, -2, -20))):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_candidate(mode, data)['accepted_moves'], 0)

    def test_unchanged_other_metrics_are_allowed_even_if_initial_is_infeasible(self):
        for mode, data in (('pass_s11', response(-25, -3, -25)),
                           ('pass_s21', response(-20, -2, -25))):
            with self.subTest(mode=mode):
                result = self.run_candidate(mode, data)
                self.assertEqual(result['accepted_moves'], 1)
                self.assertFalse(result['best']['feasible'])

    def test_all_search_algorithms_apply_same_guard(self):
        for algorithm in ('none', 'tabu', 'anneal', 'genetic', 'nsga2', 'map_elites', 'paper_ga'):
            with self.subTest(algorithm=algorithm):
                result = self.run_candidate('pass_s21', response(-10, -2, -25), algorithm=algorithm)
                self.assertEqual(result['accepted_moves'], 0)
                self.assertTrue(result['history'][0]['guard_rejection'])

    def test_report_records_guard_selection_and_actual_start_limits(self):
        config = SearchConfig(scoring_mode='pass_s21', protect_other_metrics=True)
        result = self.run_candidate('pass_s21', response(-20, -2, -25))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            save_target_description(root, dict(config=asdict(config), frequencies_ghz=FREQS,
                dc_path_policy='connected'), dict(guard_limits=result['guard_limits']))
            data = json.loads((root/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertTrue(data['protect_other_metrics'])
            self.assertEqual(data['guard_limits'], result['guard_limits'])
            text = (root/'目标与参数说明.md').read_text(encoding='utf-8')
            self.assertIn('以起点最差值为固定底线', text)
            self.assertNotIn('其他电气指标只展示，不限制接受', text)
