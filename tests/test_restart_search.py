"""Restart accounting, perturbation topology, safe cancellation and real PNGF restore."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np

from optimization.mom_search import SearchConfig, search, search_mom
from optimization.pixel_topology import PixelTopology
from optimization.restart_moves import perturb
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_global_pngf import Store
from tests.test_mom_search import FREQS, sample_s
from tests.test_desktop_session import tiny_setup
from desktop.session import run_task, RunControl, read_finished_run
from desktop.result_files import PROCESS


class PlateauOracle:
    def __init__(self, mask, improve=False, reject=False):
        self.mask = mask.copy()
        self.improve, self.reject, self.improved = improve, reject, False

    def current_result(self):
        return sample_s(-25 if self.improved else -24)

    def propose_flip(self, r, c):
        mask = self.mask.copy()
        mask[r, c] ^= True
        return mask, self.current_result()

    def propose_group(self, cells):
        mask = self.mask.copy()
        for cell in cells:
            mask[cell] ^= True
        return mask, sample_s(-1 if self.reject else -25 if self.improve else -24)

    @staticmethod
    def result(proposal):
        return proposal[1]

    def evaluate_mask(self, mask):
        return self.current_result()

    def accept(self, proposal):
        self.mask = proposal[0].copy()
        if self.improve:
            self.improved = True

    def reset_mask(self, mask):
        self.mask = mask.copy()


class RestartTests(unittest.TestCase):
    def setup_search(self, **options):
        mask = np.ones((15, 15), bool)
        topology = PixelTopology(mask.shape, (105,), (119,))
        cells = tuple((r, c) for r in range(1, 14) for c in range(1, 14))
        cfg = SearchConfig(enhancement='none', evaluation_budget=20, restart_patience=2, restart_enabled=True)
        return mask, topology, cells, replace(cfg, **options)

    def test_restart_escalates_uses_best_and_one_budget(self):
        mask, topo, cells, cfg = self.setup_search()
        events = []
        result = search(PlateauOracle(mask), topo, FREQS, cfg, cells, observe=events.append)
        self.assertEqual(result['evaluations'], 20)
        self.assertEqual([e['level'] for e in result['restart_events']], [1, 2, 3])
        self.assertEqual([len(e['trials']) for e in result['restart_events']], [5, 5, 4])
        self.assertEqual(result['restart_evaluations'], 14)
        np.testing.assert_array_equal(result['best_mask'], mask)
        seen = set()
        for row in result['history']:
            if row['phase'] != 'restart':
                continue
            low, high = ((4, 8), (12, 20), (24, 40))[row['restart']-1]
            self.assertTrue(low <= row['size'] <= high)
            child = mask.copy()
            child[tuple(zip(*row['cells']))] ^= True
            self.assertTrue(topo.inspect(child).valid)
            key = np.packbits(child).tobytes()
            self.assertNotIn(key, seen)
            seen.add(key)
        accepted = [e for e in events if e['kind'] == 'accepted']
        self.assertEqual(len(accepted), result['accepted_moves'])
        self.assertTrue(any(e.get('action') == 'rollback' for e in accepted))
        np.testing.assert_array_equal(accepted[-1]['mask'], result['final_mask'])
        again = search(PlateauOracle(mask), topo, FREQS, cfg, cells)
        self.assertEqual(again['history'], result['history'])

    def test_unchecked_disables_restarts_even_after_threshold(self):
        self.assertFalse(SearchConfig().restart_enabled)
        mask, topo, cells, cfg = self.setup_search(restart_enabled=False, restart_patience=1)
        result = search(PlateauOracle(mask), topo, FREQS, cfg, cells)
        self.assertGreater(result['evaluations'], 1)
        self.assertEqual(result['restart_count'], 0)
        self.assertEqual(result['restart_evaluations'], 0)
        self.assertEqual(result['restart_events'], [])

    def test_new_best_resets_perturbation_strength_and_checkpoint(self):
        mask, topo, cells, cfg = self.setup_search(evaluation_budget=15)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'best.npz'
            result = search(PlateauOracle(mask, improve=True), topo, FREQS, cfg, cells, path)
            self.assertEqual([e['level'] for e in result['restart_events'][:2]], [1, 1])
            self.assertEqual(result['restart_events'][0]['outcome'], 'new_best')
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['mask'], result['best_mask'])
                np.testing.assert_allclose(saved['scattering'], result['best_scattering'])

    def test_guarded_batch_and_stop_leave_committed_best_intact(self):
        mask, topo, cells, cfg = self.setup_search()
        class RejectAll(PlateauOracle):
            def propose_flip(self, r, c):
                child, _ = super().propose_flip(r, c)
                return child, sample_s(-1)

        rejected = search(RejectAll(mask, reject=True), topo, FREQS,
                          replace(cfg, evaluation_budget=50), cells)
        self.assertEqual(rejected['stop_reason'], 'restart_no_admissible')
        self.assertEqual(rejected['restart_count'], cfg.restart_batches)
        self.assertEqual(rejected['accepted_moves'], 0)
        np.testing.assert_array_equal(rejected['final_mask'], mask)
        seen = []
        stopped = search(PlateauOracle(mask), topo, FREQS, cfg, cells, observe=seen.append,
                         can_continue=lambda: not any(e['evaluations'] >= 4 for e in seen))
        self.assertEqual(stopped['stop_reason'], 'user_stop')
        self.assertEqual(stopped['accepted_moves'], 0)
        np.testing.assert_array_equal(stopped['final_mask'], mask)

    def test_genetic_search_also_restarts(self):
        mask, topo, cells, cfg = self.setup_search(enhancement='genetic', evaluation_budget=15,
                                                  refinement_trials=2)
        result = search(PlateauOracle(mask), topo, FREQS, cfg, cells)
        self.assertGreater(result['restart_count'], 0)
        self.assertLessEqual(result['evaluations'], cfg.evaluation_budget)
        self.assertEqual(result['evaluations'], result['genetic_evaluations']+
                         result['refinement_evaluations']+result['restart_evaluations'])

    def test_perturb_only_changes_allowed_pixels_without_duplicates(self):
        mask, _, cells, _ = self.setup_search()
        for level in range(3):
            child, move = perturb(mask, cells, np.random.default_rng(43), level)
            self.assertEqual(len(move), len(set(move)))
            self.assertEqual(np.count_nonzero(mask != child), len(move))
            self.assertTrue(set(move) <= set(cells))

    def test_real_pngf_restore_matches_direct_evaluation_and_invalidates_trials(self):
        with TemporaryDirectory() as tmp:
            g, table, grid = tiny_setup(Path(tmp))
            store = Store(table, g)
            mask = np.zeros((5, 5), bool)
            mask[2] = True
            network = PixelNetwork(store, np.array(FREQS)*1e9, mask)
            expected = network.evaluate_mask(mask)
            stale = network.propose_flip(1, 1)
            changed = mask.copy()
            changed[1, 1] = changed[1, 2] = True
            network.reset_mask(changed)
            with self.assertRaises(ValueError):
                network.accept(stale)
            network.reset_mask(mask)
            np.testing.assert_allclose(network.current_result(), expected, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(network.mask, mask)
            del network, store

    def test_real_mom_restart_best_and_final_match_independent_solves(self):
        with TemporaryDirectory() as tmp:
            g, table, grid = tiny_setup(Path(tmp))
            store = Store(table, g)
            mask = np.ones((5, 5), bool)
            cells = ((0, 0), (0, 1), (1, 0), (1, 1))
            cfg = SearchConfig(enhancement='none', evaluation_budget=12,
                               restart_patience=1, max_excursion=1e6, restart_enabled=True)
            result = search_mom(store, FREQS, mask, cfg, cells)
            self.assertGreater(result['restart_count'], 0)
            self.assertLessEqual(result['evaluations'], 12)
            network = PixelNetwork(store, np.array(FREQS)*1e9, mask)
            for which, scattering in (('best', 'best_scattering'), ('final', None)):
                s = network.evaluate_mask(result[which+'_mask'])
                if scattering:
                    np.testing.assert_allclose(result[scattering], s, atol=1e-10, rtol=0)
                else:
                    self.assertAlmostEqual(result['final']['worst_stop_s21_db'],
                                           float((20*np.log10(np.abs(s[2:, 1, 0]))).max()))
            del network, store

    def test_run_records_restart_trials_and_can_replay_state_actions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            grid.write_text(json.dumps(dict(grid=np.ones((5, 5), int).tolist(),
                                            row_direction='increasing y')), encoding='utf-8')
            cfg = SearchConfig(enhancement='none', evaluation_budget=12,
                               restart_patience=1, max_excursion=1e6, restart_enabled=True)
            # Plot export is independent; use actual PNGF solves and saved complex samples.
            with patch('desktop.session.export_images'):
                directory, summary = run_task(grid, FREQS, cfg, RunControl(), lambda _: None,
                                              output_root=root/'runs', table=table, geometry=g,
                                              cells=((0, 0), (0, 1), (1, 0), (1, 1)))
            records = json.loads((directory/PROCESS/'restart_events.json').read_text())
            self.assertGreater(summary['restart_count'], 0)
            self.assertEqual(len(records), summary['restart_count'])
            manifest, saved_summary, _, session = read_finished_run(directory, (5, 5), g)
            self.assertTrue(manifest['config']['restart_enabled'])
            self.assertEqual(saved_summary['restart_count'], summary['restart_count'])
            self.assertTrue(any(s.action == 'perturbation' for s in session.history))
            self.assertEqual(session.current.step, summary['accepted_moves'])
