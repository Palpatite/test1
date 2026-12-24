"""Single-channel ranking, stagnation monitoring and floating-island behavior."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from optimization.genetic import BottleneckWatch
from optimization.mom_search import SearchConfig, assess, search, _save_best
from optimization.nsga2 import objectives
from optimization.pixel_topology import PixelTopology
from desktop.result_files import save_target_description
from tests.test_mom_search import FREQS, TOPO, CELLS, SyntheticOracle, base_mask


def response(s11, pass_s21, stop_s21):
    s = np.zeros((len(FREQS), 2, 2), complex)
    s[:, 0, 0] = 10**(s11/20)
    s[:2, 1, 0] = 10**(pass_s21/20)
    s[2:, 1, 0] = 10**(stop_s21/20)
    return s


class ScoringModeTests(unittest.TestCase):
    def metrics(self, data, mode):
        return assess(FREQS, data, TOPO.inspect(base_mask()), .1, scoring_mode=mode)

    def test_single_s21_ignores_other_limits_and_keeps_improving_after_threshold(self):
        a = self.metrics(response(-20, -1, -25), 'pass_s21')
        b = self.metrics(response(-2, -.5, -2), 'pass_s21')
        self.assertTrue(a['feasible'])
        self.assertFalse(b['feasible'])
        self.assertLess(b['rank'], a['rank'])
        self.assertAlmostEqual(b['total'], .5)
        self.assertAlmostEqual(objectives(b, SearchConfig().target)[0], .5)

    def test_single_s11_uses_worst_passband_point_only(self):
        data = response(-18, -10, -2)
        data[1, 0, 0] = 10**(-8/20)
        a = self.metrics(data, 'pass_s11')
        b = self.metrics(response(-12, -20, -1), 'pass_s11')
        self.assertAlmostEqual(a['total'], -8)
        self.assertLess(b['rank'], a['rank'])
        self.assertFalse(b['feasible'])

    def test_comprehensive_mode_preserves_electrical_feasibility_priority(self):
        a = self.metrics(response(-20, -1, -25), 'all')
        b = self.metrics(response(-2, -.5, -2), 'all')
        self.assertLess(a['rank'], b['rank'])

    def test_greedy_accepts_selected_channel_improvement_despite_other_degradation(self):
        class Oracle(SyntheticOracle):
            def current_result(self):
                return response(-2, -.5, -2) if self.mask[CELLS[0]] else response(-20, -1, -25)

            def propose_flip(self, row, col):
                nxt = Oracle(self.mask)
                nxt.mask[row, col] ^= True
                return nxt.mask, nxt.current_result()

        result = search(Oracle(base_mask()), TOPO, FREQS, SearchConfig(
            enhancement='none', scoring_mode='pass_s21', evaluation_budget=1), cells=(CELLS[0],))
        self.assertEqual(result['accepted_moves'], 1)
        self.assertTrue(result['best_mask'][CELLS[0]])
        self.assertFalse(result['best']['feasible'])

    def test_watch_tracks_selected_worst_channel_with_correct_improvement_direction(self):
        for mode in ('pass_s11', 'pass_s21'):
            watch = BottleneckWatch(FREQS, response(-10, -3, -10), scoring_mode=mode)
            other = response(-10, -1, -30) if mode == 'pass_s11' else response(-20, -3, -30)
            watch.update(other, 1)
            self.assertEqual(watch.last, 0)
            improved = response(-11, -3, -10) if mode == 'pass_s11' else response(-10, -2, -10)
            watch.update(improved, 2)
            self.assertEqual(watch.last, 2)

    def test_single_pixel_island_is_valid_and_counted_in_penalty(self):
        topo = PixelTopology((5, 5), (10,), (14,))
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        mask[0, 0] = True
        t = topo.validate(mask)
        self.assertEqual((t.singletons, t.floating_islands, t.floating_pixels), (1, 1, 1))
        a = assess(FREQS, response(-10, -3, -10), t, .7, scoring_mode='pass_s21')
        self.assertAlmostEqual(a['total'], 3.7)
        self.assertEqual(assess(FREQS, response(-10, -3, -10), t, 0,
                               scoring_mode='pass_s21')['total'], 3)

    def test_retired_lowband_config_cannot_reactivate_stage_or_legacy_guard(self):
        self.assertFalse(SearchConfig(lowband_first=True).lowband_first)
        cfg = SearchConfig(scoring_mode='pass_s21', matching_focus=True)
        self.assertFalse(cfg.matching_focus)
        with self.assertRaises(ValueError):
            replace(cfg, scoring_mode='unknown')

    def test_new_mode_and_island_policy_are_saved(self):
        from dataclasses import asdict
        cfg = SearchConfig(scoring_mode='pass_s11')
        data = response(-12, -3, -10)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = _save_best(root/'best.npz', base_mask(), data, FREQS,
                              self.metrics(data, cfg.scoring_mode), cfg, 1)
            with np.load(path) as z:
                record = json.loads(str(z['summary']))
            self.assertEqual(record['config']['scoring_mode'], 'pass_s11')
            self.assertEqual(record['island_policy'], 'allow_all_penalized')
            save_target_description(root, dict(config=asdict(cfg), frequencies_ghz=FREQS,
                dc_path_policy='connected', island_policy='allow_all_penalized'))
            record = json.loads((root/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(record['scoring_mode'], 'pass_s11')
            self.assertEqual(record['island_policy'], 'allow_all_penalized')

    def test_real_pngf_accepts_mask_with_single_pixel_island(self):
        from tests.test_desktop_session import tiny_setup
        from simulation.mom_global_pngf import Store
        from optimization.mom_pixel_updates import PixelNetwork
        with TemporaryDirectory() as temp:
            g, table, _ = tiny_setup(Path(temp))
            store = Store(table, g)
            mask = np.zeros((5, 5), bool)
            mask[2] = True
            mask[0, 0] = True
            PixelTopology.from_layout(store.layout).validate(mask)
            network = PixelNetwork(store, np.array(FREQS)*1e9, mask)
            np.testing.assert_array_equal(network.mask, mask)
            self.assertTrue(np.isfinite(network.current_result()).all())
            np.testing.assert_allclose(network.evaluate_mask(mask), network.current_result(), atol=1e-10)
            # Release Windows memory maps before TemporaryDirectory removes the table.
            del network, store
            import gc
            gc.collect()
