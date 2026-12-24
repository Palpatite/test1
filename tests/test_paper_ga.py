"""Paper-inspired generations, safe commits, and real PNGF desktop integration."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from optimization.mom_search import SearchConfig, search
from optimization.paper_ga import crossover_mutate, mutation_probability, tournament_parents
from tests.test_mom_search import SyntheticOracle, FREQS, TOPO, CELLS, base_mask


class Oracle(SyntheticOracle):
    def evaluate_mask(self, mask):
        return SyntheticOracle(mask).current_result()

    def reset_mask(self, mask):
        self.mask = mask.copy()


def config(**kw):
    return replace(SearchConfig(enhancement='paper_ga', paper_population=4, paper_generations=3,
                                paper_tournament=4, paper_elites=1, evaluation_budget=100), **kw)


class PaperGATests(unittest.TestCase):
    def test_population_inheritance_mix_and_shortage(self):
        cfg = config(paper_inherit=True, paper_population=128, paper_generations=2,
                     paper_mutation_start=.03, genetic_external_seeds=True)
        self.assertFalse(cfg.genetic_external_seeds)
        masks = np.random.default_rng(51).random((128, *TOPO.shape)) < .5
        masks[:, 2] = True
        masks[1] = masks[0]
        for pool, counts in ((masks, (64, 32, 24, 8)), (masks[:2], (2, 0, 118, 8))):
            result = search(Oracle(base_mask()), TOPO, FREQS, cfg, genetic_seeds=pool)
            first, second, last = result['paper_generation_history']
            self.assertEqual(first['unique_masks'], 128)
            keys = ('inherited_best', 'inherited_diverse', 'inherited_local', 'independent_initialization')
            self.assertEqual(tuple(first['origins'].get(k, 0) for k in keys), counts)
            self.assertEqual(second['mutation_probability'], .03)
            self.assertEqual(last['mutation_probability'], 0.)

    def test_resume_from_real_archive(self):
        from desktop.session import RunControl, run_task, population_file, best_checkpoint, load_population
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            opts = dict(geometry=g, table=table, output_root=root/'runs')
            with self.assertRaises(ValueError):
                population_file(grid)
            old, _ = run_task(grid, FREQS, config(), RunControl(), lambda _: None, **opts)
            source = population_file(best_checkpoint(old))
            with self.assertRaisesRegex(ValueError, '指纹'):
                load_population(source, g, 'wrong')
            before = source.read_bytes()
            new, summary = run_task(best_checkpoint(old), FREQS, config(paper_inherit=True),
                                    RunControl(), lambda _: None, **opts)
            self.assertNotEqual(old, new)
            self.assertEqual(before, source.read_bytes())
            child_archive = population_file(best_checkpoint(new))
            child_archive.rename(child_archive.with_suffix('.hidden'))
            from desktop.session import parent_population
            self.assertEqual(parent_population(population_file(best_checkpoint(new))), source)
            third, _ = run_task(best_checkpoint(new), FREQS, config(paper_inherit=True),
                                RunControl(), lambda _: None, supplement=source, **opts)
            info = json.loads((third/'manifest.json').read_text(encoding='utf8'))['population_source']
            self.assertEqual(info['supplement'], str(source))
            source.rename(source.with_suffix('.hidden'))
            journal = population_file(best_checkpoint(old))
            self.assertEqual(journal.name, 'accepted.jsonl')
            manifest = json.loads((old/'manifest.json').read_text(encoding='utf8'))
            pool = load_population(journal, g, manifest['model_identity'])
            self.assertEqual(len(pool), len(journal.read_text(encoding='utf8').splitlines()))
            with self.assertRaisesRegex(ValueError, '指纹'):
                load_population(journal, g, 'wrong')
            info = json.loads((new/'manifest.json').read_text(encoding='utf8'))['population_source']
            self.assertEqual(sum(info['accepted'].values()), 4)
            self.assertEqual(summary['paper_completed_generations'], 3)
            self.assertIn('首代实际入选', (new/'目标与参数说明.md').read_text(encoding='utf8'))

    def test_schedule_and_validation(self):
        self.assertAlmostEqual(mutation_probability(1, 100, .1, 0), .1)
        self.assertAlmostEqual(mutation_probability(100, 100, .1, 0), 0)
        self.assertAlmostEqual(mutation_probability(1, 1, .1, 0), .1)
        for kw in (dict(paper_population=3), dict(paper_tournament=5), dict(paper_elites=3),
                   dict(paper_mutation_end=.2), dict(paper_initial_density=1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                config(**kw)
        c = config(genetic_on_stall=True, restart_enabled=True, regional_groups=True)
        self.assertFalse(c.genetic_on_stall or c.restart_enabled or c.regional_groups or c.hybrid_refinement)

    def test_tournament_selects_distinct_best_two_in_subset(self):
        population = [dict(metrics=dict(rank=(0, n))) for n in (3, 1, 4, 2)]
        self.assertEqual(tournament_parents(population, 4, np.random.default_rng(2)), (1, 3))
        self.assertEqual(len(set(tournament_parents(population, 2, np.random.default_rng(3)))), 2)

    def test_row_crossover_and_independent_flips_preserve_fixed_cells(self):
        a, b = np.zeros((6, 7), bool), np.ones((6, 7), bool)
        allowed = np.ones_like(a)
        allowed[:, 0] = False
        fixed = a.copy()
        fixed[0, 0] = True
        child, meta = crossover_mutate(a, b, allowed, fixed, 0, np.random.default_rng(5))
        self.assertTrue(np.all(child[:meta['cut_row'], 1:] == child[0, 1]))
        self.assertTrue(np.all(child[meta['cut_row']:, 1:] != child[0, 1]))
        np.testing.assert_array_equal(child[:, 0], fixed[:, 0])
        flipped, meta2 = crossover_mutate(a, b, allowed, fixed, 1, np.random.default_rng(5))
        np.testing.assert_array_equal(flipped, child ^ allowed)
        self.assertEqual(meta2['mutation_count'], int(allowed.sum()))

    def run_small(self, **kw):
        events = []
        oracle = Oracle(base_mask())
        result = search(oracle, TOPO, FREQS, config(**kw), CELLS, observe=events.append)
        return oracle, result, events

    def test_generations_elites_cache_and_determinism(self):
        oracle, result, events = self.run_small()
        _, repeated, _ = self.run_small()
        self.assertEqual(result['stop_reason'], 'generation_budget')
        self.assertEqual(result['paper_completed_generations'], 3)
        self.assertEqual(result['paper_initial_population_size'], 4)
        self.assertEqual(result['evaluations'], 3)
        self.assertGreater(result['paper_cache_hits'], 0)
        self.assertEqual(result['history'], repeated['history'])
        np.testing.assert_array_equal(result['best_mask'], oracle.mask)
        np.testing.assert_array_equal(events[0]['mask'], base_mask())
        self.assertEqual(sum(e['kind'] == 'accepted' for e in events), result['accepted_moves'])
        self.assertAlmostEqual(result['best']['worst_stop_s21_db'], -29)
        self.assertTrue(any(m['metrics'] == result['best'] for m in result['paper_population']))
        self.assertFalse(result['restart_events'])
        self.assertEqual(result['refinement_evaluations'], 0)
        self.assertEqual([r['mutation_probability'] for r in result['paper_generation_history'][1:]], [.1, .05, 0.])

    def test_legacy_budget_does_not_truncate_initial_population_or_generations(self):
        _, result, events = self.run_small(evaluation_budget=1)
        self.assertEqual(result['stop_reason'], 'generation_budget')
        self.assertGreater(result['evaluations'], 1)
        self.assertEqual(result['paper_completed_generations'], 3)
        self.assertTrue(all(row['completed'] for row in result['paper_generation_history']))
        self.assertEqual(result['paper_generation_history'][-1]['mutation_probability'], 0.)
        np.testing.assert_array_equal(events[0]['mask'], base_mask())

    def test_parents_frozen_until_whole_generation_without_budget(self):
        cells = CELLS+((1, 3), (3, 3))
        result = search(Oracle(base_mask()), TOPO, FREQS, config(evaluation_budget=5), cells)
        initial_evals = {0, *(r['evaluation'] for r in result['history'] if r['generation'] == 0)}
        for row in result['history']:
            if row['generation'] == 1:
                self.assertTrue(set(row['parent_evaluations']).issubset(initial_evals))
        self.assertGreaterEqual(result['evaluations'], 5)
        self.assertEqual(result['stop_reason'], 'generation_budget')
        self.assertTrue(result['paper_generation_history'][-1]['completed'])

    def test_stop_after_solve_cannot_commit_half_state(self):
        active = True
        oracle = Oracle(base_mask())
        def observe(event):
            nonlocal active
            if event['kind'] == 'progress' and event['evaluations']:
                active = False
        result = search(oracle, TOPO, FREQS, config(), CELLS,
                        observe=observe, can_continue=lambda: active)
        self.assertEqual(result['stop_reason'], 'user_stop')
        self.assertEqual(result['accepted_moves'], 0)
        np.testing.assert_array_equal(oracle.mask, base_mask())

    def test_unfillable_initial_population_is_bounded(self):
        result = search(Oracle(base_mask()), TOPO, FREQS, config(), (CELLS[0],))
        self.assertEqual(result['stop_reason'], 'paper_initialization_exhausted')
        self.assertEqual(result['evaluations'], 1)
        self.assertEqual(result['paper_initial_population_size'], 2)

    def test_process_pool_matches_serial_across_generations(self):
        from optimization.mom_search import search_mom
        from simulation.mom_global_pngf import Store
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            g, table, _ = tiny_setup(Path(temp))
            mask = np.zeros((5, 5), bool)
            mask[2] = True
            for workers in (1, 2):
                result = search_mom(Store(table, g), FREQS, mask, config(
                    paper_workers=workers, dc_path_policy='unrestricted', seed=42))
                self.assertEqual(result['paper_completed_generations'], 3)
                if workers == 1:
                    reference = result
                else:
                    self.assertEqual(reference['paper_generation_history'], result['paper_generation_history'])
                    self.assertEqual(reference['history'], result['history'])
                    np.testing.assert_array_equal(reference['best_mask'], result['best_mask'])
                    np.testing.assert_allclose(reference['best_scattering'], result['best_scattering'])
            stopped = search_mom(Store(table, g), FREQS, mask, config(paper_workers=2),
                                 can_continue=lambda: False)
            self.assertEqual(stopped['stop_reason'], 'user_stop')
            self.assertEqual(stopped['evaluations'], 0)

    def test_real_pngf_session_exports_population_generations_and_source(self):
        from desktop.session import RunControl, run_task
        from desktop.result_files import PROCESS, BEST
        from tests.test_desktop_session import tiny_setup
        from optimization.mom_pixel_updates import PixelNetwork
        from simulation.mom_global_pngf import Store
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            directory, summary = run_task(grid, FREQS, config(evaluation_budget=8), RunControl(),
                                          lambda _: None, geometry=g, table=table, output_root=root/'runs')
            self.assertEqual(summary['stop_reason'], 'generation_budget')
            self.assertIn('计划3代', directory.parent.name)
            self.assertNotIn('预算', directory.parent.name)
            self.assertIn('试算次数不限', (directory/'目标与参数说明.md').read_text(encoding='utf8'))
            self.assertIsNone(json.loads((directory/'manifest.json').read_text(encoding='utf8'))['config']['evaluation_budget'])
            self.assertTrue((directory/PROCESS/'paper_generations.json').is_file())
            with np.load(directory/PROCESS/'paper_population.npz') as pop:
                self.assertEqual(pop['masks'].shape, (4, 5, 5))
                self.assertEqual(pop['scattering'].shape, (4, 4, 2, 2))
            with np.load(directory/BEST/'best.npz') as best:
                actual = PixelNetwork(Store(table, g), np.asarray(FREQS)*1e9, best['mask']).current_result()
                np.testing.assert_allclose(best['scattering'], actual, rtol=1e-8, atol=1e-9)
            manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertFalse(manifest['resumable_search'])
            self.assertEqual(manifest['config']['enhancement'], 'paper_ga')
            self.assertIn('PNGF', manifest['source'])

    def test_random_generation_without_grid(self):
        from desktop.session import RunControl, run_task
        from desktop.result_files import PROCESS
        from tests.test_desktop_session import tiny_setup
        from optimization.paper_ga import random_individual
        cfg = config(paper_random_start=True, paper_initial_density=.4, paper_density_max=.7)
        with self.assertRaises(ValueError):
            replace(cfg, paper_density_max=.3)
        fixed = replace(cfg, paper_density_max=.4)
        self.assertEqual(random_individual(fixed, np.random.default_rng(1), (5, 5))[1], .4)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, _ = tiny_setup(root)
            directory, summary = run_task(None, FREQS, cfg, RunControl(), lambda _: None,
                                          geometry=g, table=table, output_root=root/'runs')
            manifest = json.loads((directory/'manifest.json').read_text(encoding='utf8'))
            self.assertTrue(Path(manifest['initial_grid']).is_file())
            self.assertTrue(manifest['run_layout']['initial_source']['fingerprint'])
            self.assertEqual(manifest['genetic_seed_grids'], [])
            self.assertEqual(summary['paper_initial_population_size'], 4)
            self.assertTrue(.4 <= manifest['random_first']['probability'] <= .7)
            history = json.loads((directory/PROCESS/'trials.json').read_text(encoding='utf8'))
            self.assertTrue(all(.4 <= row['probability'] <= .7 for row in history[:3]))

    def test_preset_uses_paper_engine_and_keeps_design(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from tests.test_desktop_session import tiny_setup
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temp:
            g, table, grid = tiny_setup(Path(temp))
            window = MainWindow(g, initial_grid=grid, table=table, output_root=Path(temp)/'runs')
            try:
                window.budget.setValue(777)
                previous = window._control_config()
                window.method.setCurrentIndex(window.method.findData('paper_ga_128'))
                cfg = window._control_config()
                self.assertEqual(cfg.enhancement, 'paper_ga')
                self.assertEqual((cfg.paper_population, cfg.paper_generations, cfg.paper_tournament,
                                  cfg.paper_elites, cfg.evaluation_budget), (128, 100, 8, 2, None))
                self.assertEqual((cfg.paper_mutation_start, cfg.paper_mutation_end,
                                  cfg.paper_initial_density, cfg.paper_density_max), (.1, 0., .4, .7))
                self.assertTrue(cfg.paper_random_start)
                self.assertTrue(window.path.isHidden())
                window.start_mode.setCurrentIndex(2)
                inherited = window._control_config()
                self.assertTrue(inherited.paper_inherit)
                self.assertFalse(inherited.paper_random_start)
                self.assertEqual(inherited, replace(cfg, paper_random_start=False, paper_inherit=True))
                self.assertIn('100 代', window.method.currentText())
                window.start_mode.setCurrentIndex(1)
                self.assertEqual(window._control_config().paper_mutation_start, .1)
                self.assertFalse(window._control_config().paper_random_start)
                self.assertFalse(window.path.isHidden())
                self.assertEqual((cfg.target, cfg.dc_path_policy), (previous.target, previous.dc_path_policy))
                self.assertFalse(window.regional.isEnabled())
                self.assertIsNone(window.worker)
                self.assertTrue(window.budget.isHidden())
                self.assertFalse(window.paper_limit.isHidden())
                self.assertIn('100 代', window.paper_limit.text())
                window.method.setCurrentIndex(window.method.findData('paper_ga'))
                self.assertTrue(window.budget.isHidden())
                self.assertIsNone(window._control_config().evaluation_budget)
                self.assertIn('15 代', window.paper_limit.text())
                self.assertEqual(window._control_config().paper_population, previous.paper_population)
                window.settings = replace(window.settings, paper_generations=77,
                                          paper_mutation_start=.07, paper_mutation_end=.005)
                custom = window._control_config()
                window.start_mode.setCurrentIndex(2)
                self.assertEqual(window._control_config(), replace(custom, paper_inherit=True))
                window.method.setCurrentIndex(window.method.findData('tabu'))
                self.assertFalse(window.budget.isHidden())
                self.assertEqual(window._control_config().evaluation_budget, 777)
            finally:
                window.close()

    def test_gui_explicit_start_and_paper_parameters(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from PySide6.QtTest import QTest
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from tests.test_desktop_session import tiny_setup
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            window = MainWindow(g, initial_grid=grid, table=table, output_root=root/'runs')
            window.settings = config(evaluation_budget=5)
            window.method.setCurrentIndex(window.method.findData('paper_ga'))
            dialog = TargetEditor(window.settings, window)
            try:
                self.assertIsNone(window.worker)
                self.assertFalse(window.regional.isEnabled())
                self.assertTrue(dialog.params['paper_population'].isEnabled())
                dialog.params['paper_generations'].setValue(2)
                self.assertEqual(dialog.config(window.settings).paper_generations, 2)
                window.budget.setValue(5)
                window._set_frequencies(FREQS)
                window._start()
                # Real result exports may take >15 seconds during concurrent EM builds.
                deadline = time.monotonic()+45
                while window.worker is not None and time.monotonic() < deadline:
                    app.processEvents()
                    QTest.qWait(10)
                self.assertIsNone(window.worker)
                self.assertEqual(window.run_state, 'finished', window.state.text())
                self.assertIsNotNone(window.session.best)
            finally:
                if window.worker is not None:
                    window.worker.control.stop()
                    window.worker.wait(10000)
                dialog.close()
                window.close()

    def test_cli_only_explicit_start_schedules_search(self):
        from unittest.mock import MagicMock, patch
        from desktop.app import main
        for start in (False, True):
            window = MagicMock()
            window.settings = SearchConfig()
            window.target = window.settings.target
            argv = ['desktop.app', '--algorithm', 'paper_ga', '--budget', '1000', '--seed', '20261201',
                    '--freqs', '.5,8,10,20']+(['--start'] if start else [])
            with self.subTest(start=start), patch('sys.argv', argv), patch('desktop.app.QApplication'), \
                    patch('desktop.app.MainWindow', return_value=window), patch('desktop.app.QTimer.singleShot') as schedule:
                main()
                self.assertEqual(window.settings.enhancement, 'paper_ga')
                if start:
                    schedule.assert_called_once_with(0, window._start)
                else:
                    schedule.assert_not_called()
