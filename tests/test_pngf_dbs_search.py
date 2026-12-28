"""Small isolated DBS searches and independent complex-response checks."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

from desktop.session import RunControl, best_checkpoint, load_mask, read_finished_run, run_task
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import SearchConfig, search, search_mom
from optimization.pngf_dbs_search import automatic_symmetry, flip_groups
from simulation.mom_global_pngf import Store
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS, CELLS, TOPO, SyntheticOracle, base_mask, sample_s


class DBSTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = SearchConfig(enhancement='dbs', genetic_on_stall=True, restart_enabled=True,
                                regional_groups=True, genetic_external_seeds=True)

    def test_release_preserves_best_then_accepts_asymmetric_improvement(self):
        pair = ((1, 2), (3, 2))
        class Oracle(SyntheticOracle):
            def propose_group(self, cells):
                mask = self.mask.copy()
                for cell in cells:
                    mask[cell] ^= True
                return mask, sample_s(-28 if mask[pair[0]] else -24)

            def propose_flip(self, *cell):
                mask = self.mask.copy()
                mask[cell] ^= True
                return mask, sample_s(-32 if mask[pair[0]] and not mask[pair[1]] else -26)

        staged = replace(self.cfg, dbs_symmetry='ud', dbs_symmetry_policy='staged')
        self.assertIsNotNone(search(Oracle(base_mask()), TOPO, FREQS, staged, pair)['dbs_release'])
        original = search(Oracle(base_mask()), TOPO, FREQS, replace(self.cfg, dbs_symmetry='ud'), pair)
        self.assertEqual(original['accepted_moves'], 1)
        self.assertIsNone(original['dbs_release'])
        self.assertEqual(original['dbs_active_symmetry'], 'ud')
        events = []
        cfg = replace(self.cfg, enhancement='dbs_two_stage', dbs_symmetry='ud')
        result = search(Oracle(base_mask()), TOPO, FREQS, cfg, pair, observe=events.append)
        self.assertEqual(result['stop_reason'], 'converged')
        self.assertEqual(result['dbs_release'], dict(sweep=2, evaluations=2, accepted_moves=1, groups=1))
        self.assertEqual(result['dbs_active_symmetry'], 'none')
        self.assertEqual(result['dbs_groups'], 2)
        self.assertEqual(result['accepted_moves'], 2)
        self.assertTrue(result['best_mask'][pair[0]])
        self.assertFalse(result['best_mask'][pair[1]])
        self.assertEqual(sum(bool(e.get('dbs_stage_changed')) for e in events), 1)
        snapshots = [e for e in events if 'mask' in e]
        self.assertEqual([e['dbs_active_symmetry'] for e in snapshots], ['ud', 'ud', 'none'])
        self.assertLess(snapshots[-1]['metrics']['rank'], snapshots[1]['metrics']['rank'])
        for cap in (1, 2, 3):
            result = search(Oracle(base_mask()), TOPO, FREQS, replace(cfg, evaluation_budget=cap), pair)
            self.assertEqual(result['stop_reason'], 'evaluation_budget')
            self.assertEqual(result['evaluations'], cap)
            self.assertEqual(result['dbs_release'] is None, cap <= 2)

    def test_two_stage_stop_and_no_symmetry_fallback(self):
        cfg = replace(self.cfg, enhancement='dbs_two_stage')
        ordinary = search(SyntheticOracle(base_mask()), TOPO, FREQS, self.cfg, CELLS)
        result = search(SyntheticOracle(base_mask()), TOPO, FREQS, cfg, CELLS)
        self.assertEqual(result['history'], ordinary['history'])
        self.assertIsNone(result['dbs_release'])
        events = []
        result = search(SyntheticOracle(base_mask()), TOPO, FREQS, replace(cfg, dbs_symmetry='ud'),
                        ((2, 2),), observe=events.append,
                        can_continue=lambda: not any(e['kind'] == 'progress' for e in events))
        self.assertEqual(result['stop_reason'], 'user_stop')
        self.assertIsNone(result['dbs_release'])

    def test_release_recovers_unlocked_partner_but_never_flips_lock(self):
        allowed = ((1, 2), (2, 2))
        result = search(SyntheticOracle(base_mask()), TOPO, FREQS, replace(self.cfg, enhancement='dbs_two_stage', dbs_symmetry='ud'), allowed)
        self.assertEqual(result['dbs_release']['evaluations'], 0)
        self.assertEqual(result['evaluations'], 1)
        self.assertEqual(result['history'][0]['cells'], ((1, 2),))
        self.assertEqual(result['stop_reason'], 'converged')

    def test_scans_and_guard(self):
        self.assertIsNone(self.cfg.evaluation_budget)
        self.assertFalse(any((self.cfg.restart_enabled, self.cfg.genetic_on_stall, self.cfg.regional_groups,
                              self.cfg.hybrid_refinement, self.cfg.genetic_external_seeds)))
        oracle = SyntheticOracle(base_mask())
        cells = CELLS + ((2, 2),)
        result = search(oracle, TOPO, FREQS, self.cfg, cells)
        self.assertEqual(result['stop_reason'], 'converged')
        self.assertEqual(result['topology_rejections'], 1)
        self.assertCountEqual(oracle.previews, CELLS)
        self.assertEqual(result['dbs_scanned'], len(cells))
        self.assertEqual(result['accepted_moves'], 0)
        result = search(oracle, TOPO, FREQS, replace(self.cfg, evaluation_budget=1), CELLS)
        self.assertEqual(result['stop_reason'], 'evaluation_budget')
        self.assertFalse(result['dbs_converged'])

        class Guarded(SyntheticOracle):
            def propose_flip(self, *cell):
                mask, _ = super().propose_flip(*cell)
                s = sample_s(-32)
                s[:, 0, 0] = .8
                return mask, s

        result = search(Guarded(base_mask()), TOPO, FREQS,
                        replace(self.cfg, scoring_mode='stop_s21', protect_other_metrics=True), CELLS)
        self.assertEqual(result['dbs_guard_rejections'], 2)
        self.assertEqual(result['accepted_moves'], 0)

    def test_improvement_resets_permutation_and_stop_precedes_commit(self):
        class Better(SyntheticOracle):
            def propose_flip(self, *cell):
                mask, _ = super().propose_flip(*cell)
                return mask, sample_s(-32)

        oracle = Better(base_mask())
        result = search(oracle, TOPO, FREQS, self.cfg, CELLS)
        self.assertEqual(result['accepted_moves'], 1)
        self.assertEqual(result['dbs_sweep'], 2)
        self.assertEqual(result['evaluations'], 3)
        self.assertCountEqual(oracle.previews[1:], CELLS)
        oracle = Better(base_mask())
        result = search(oracle, TOPO, FREQS, self.cfg, CELLS, can_continue=lambda: not oracle.previews)
        self.assertEqual(result['stop_reason'], 'user_stop')
        np.testing.assert_array_equal(oracle.mask, base_mask())

    def test_auto_symmetry_respects_fixed_structure_and_seed(self):
        g = dict(rows_y=5, optimization_region=dict(y_min=-.25, y_max=.25))
        mask = base_mask()
        bv = dict(kind='positioned_stadium_bv', centres_mm=[(.2, .1), (.2, -.1)])
        self.assertEqual(automatic_symmetry(g, None, None)[0], 'ud')
        self.assertEqual(automatic_symmetry(g, bv, mask)[0], 'ud')
        bv['centres_mm'].pop()
        self.assertEqual(automatic_symmetry(g, bv, None)[0], 'none')
        self.assertEqual(automatic_symmetry(g, dict(kind='four_corner_41x40_v1'), mask)[0], 'none')
        mask[0, 1] = True
        self.assertEqual(automatic_symmetry(g, None, mask)[0], 'none')
        self.assertFalse(mask[-1, 1])

    def test_mirror_orbits_exclude_locks_and_collapse_axis(self):
        cells = set(np.ndindex((5, 5))) - {(0, 0)}
        for mode, count in [('none', 24), ('lr', 14), ('ud', 14), ('quad', 8)]:
            groups = flip_groups((5, 5), cells, mode)
            self.assertEqual(len(groups), count)
            self.assertIn(((2, 2),), groups)
            flat = [c for group in groups for c in group]
            self.assertEqual(len(set(flat)), len(flat))
            self.assertNotIn((0, 0), flat)
            if mode == 'quad':
                self.assertNotIn((4, 4), flat)

    def test_ud_random_seed_and_every_move_preserve_y_symmetry(self):
        from optimization.paper_ga import random_first
        cfg = replace(self.cfg, dbs_random_start=True, dbs_symmetry='ud')
        mask, _ = random_first(cfg, TOPO, ((4, 1),), lambda: True, symmetry='ud')
        self.assertTrue(mask[0, 1] and mask[4, 1])
        np.testing.assert_array_equal(mask, mask[::-1])
        groups = flip_groups(mask.shape, set(np.ndindex(mask.shape)) - {(4, 1)}, 'ud')
        self.assertIn(((0, 2), (4, 2)), groups)
        self.assertIn(((2, 3),), groups)
        for group in groups:
            for cell in group:
                mask[cell] ^= True
            np.testing.assert_array_equal(mask, mask[::-1])
            self.assertTrue(mask[0, 1] and mask[4, 1])

    def test_complex_previews_and_repeated_refresh(self):
        g, table, grid = tiny_setup(self.root)
        mask = load_mask(grid, (5, 5), g)
        store = Store(table, g)
        for mixed in (False, 'dbs'):
            network = PixelNetwork(store, np.array(FREQS)*1e9, mask, mixed=mixed)
            rng = np.random.default_rng(81)
            kinds = set()
            for step in range(56):
                old = network.mask.copy()
                before = [(state.inverse.copy(), state.observe_inverse.copy()) for state in network.states]
                cells = [divmod(int(i), 5) for i in rng.choice(25, 3 if mixed else 1, replace=False)]
                proposal = network.propose_group(cells)
                actual = network.evaluate_mask(proposal[0])
                np.testing.assert_allclose(network.result(proposal), actual, rtol=0, atol=1e-8)
                np.testing.assert_array_equal(network.mask, old)
                for state, (inv, cache), trial in zip(network.states, before, proposal[1]):
                    kinds.add(trial.kind)
                    np.testing.assert_array_equal(state.inverse, inv)
                    np.testing.assert_array_equal(state.observe_inverse, cache)
                if step % 8:
                    network.accept(proposal)
                    np.testing.assert_allclose(network.current_result(), actual, rtol=0, atol=1e-8)
            self.assertGreater(network.states[0].updates, 32)
            self.assertTrue({'add', 'remove'} <= kinds)
            if mixed:
                self.assertIn('replace', kinds)

    def test_serial_parallel_and_bv(self):
        from tests.test_desktop_bv_models import DesktopBVModelTests
        fixture = DesktopBVModelTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        with fixture.model.open_store(fixture.table, fixture.g) as store:
            cfg = replace(self.cfg, dbs_symmetry='lr', evaluation_budget=5, dbs_workers=2)
            # This 100 µm fixture has no fully covered pixel. Reserve an extra
            # contact at the corner and ensure its mirror is skipped as well.
            locked = {(0, 0)}
            with patch.object(type(fixture.model), 'locked_cells', return_value=tuple(locked)):
                result = fixture.model.search(store, FREQS, fixture.mask, cfg)
            self.assertEqual(result['evaluations'], 5)
            self.assertEqual(result['dbs_groups'], 44)
            for row in result['history']:
                self.assertFalse(locked.intersection(row['cells']))
            np.testing.assert_allclose(result['best_scattering'], PixelNetwork(
                store, np.array(FREQS)*1e9, fixture.mask).evaluate_mask(result['best_mask']), atol=1e-8, rtol=0)
        g, table, grid = tiny_setup(self.root)
        mask = load_mask(grid, (5, 5), g)
        store = Store(table, g)
        def run(workers):
            return search_mom(store, FREQS, mask, replace(cfg, dbs_workers=workers, evaluation_budget=12))
        a, b = run(1), run(2)
        self.assertEqual(a['history'], b['history'])
        np.testing.assert_array_equal(a['best_mask'], b['best_mask'])

    def test_stop_save_discard_random_and_replay(self):
        g, table, grid = tiny_setup(self.root)
        for save in (True, False):
            ctrl = RunControl()
            def observe(event):
                if event['kind'] == 'snapshot':
                    ctrl.stop(save=save)
            directory, end = run_task(None, FREQS, replace(self.cfg, dbs_random_start=True, dbs_symmetry='ud'), ctrl,
                                      observe, geometry=g, table=table, output_root=self.root/'runs')
            self.assertEqual(end['stop_reason'], 'user_stop')
            self.assertEqual(directory.exists(), save)
            if save:
                self.assertTrue(best_checkpoint(directory).is_file())
                manifest, _, _, session = read_finished_run(directory, (5, 5), g)
                self.assertEqual(session.current.step, 0)
                np.testing.assert_array_equal(session.current.mask, session.current.mask[::-1])
                self.assertTrue(Path(manifest['initial_grid']).is_file())
                self.assertTrue(end['incomplete'])

    def test_random_geometry_switch_keeps_target_and_routes_storage(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from desktop.random_start import RandomStartDialog
        from desktop.result_files import results_directory
        from simulation.mom_global_pngf import table_directory

        app = QApplication.instance() or QApplication([])
        w = MainWindow(random_start=True)
        try:
            w.method.setCurrentIndex(w.method.findData('dbs'))
            w.dbs_start.setCurrentIndex(1)
            self.assertFalse(w.random_size.isHidden())
            target, plan = w.target, w.frequency_plan
            for index, rows, pitch in [(1, 41, .05), (2, 51, .1), (0, 51, .05)]:
                def choose(dialog):
                    self.assertEqual(dialog.size_choice.currentData(), w.geometry)
                    dialog.size_choice.setCurrentIndex(index)
                    return True
                with patch.object(RandomStartDialog, 'exec', choose), patch('desktop.archive.random_records', return_value=[]):
                    w.random_size.click()
                self.assertEqual(w.shape, (rows, rows-1))
                self.assertEqual(w.geometry['pixel_size'], pitch)
                self.assertEqual(w.table_path, table_directory(w.geometry))
                self.assertEqual(w.result_root, results_directory(w.geometry))
                self.assertEqual(w.display_geometry, w.geometry)
                self.assertEqual((w.target, w.frequency_plan), (target, plan))
                self.assertTrue(w._control_config().dbs_random_start)
                self.assertIsNone(w.worker)
            for template in ('empty', 'gap'):
                w.dbs_start.setCurrentIndex(w.dbs_start.findData(template))
                cfg = w._control_config()
                self.assertFalse(cfg.dbs_random_start)
                self.assertEqual(cfg.dbs_template, template)
                self.assertIn('中间空', w.random_hint.text())
                self.assertNotIn('金属概率', w.random_hint.text())
                self.assertIsNone(w.worker)
            w.dbs_start.setCurrentIndex(0)
            self.assertTrue(w.random_size.isHidden())
        finally:
            w.close()
            app.processEvents()

    def test_template_masks_and_archives(self):
        from desktop.session import dbs_start_mask
        from geometry.pixel_design import load_geometry
        for filename, arm in [('pixel_geometry_41x40.json', 19), ('pixel_geometry_100um_51x50.json', 24)]:
            profile = load_geometry(Path(__file__).resolve().parents[1]/'config'/filename)
            for mode, n in [('gap', arm), ('empty', 1)]:
                mask = dbs_start_mask(profile, None, mode)
                self.assertEqual(mask.sum(), 2*n)
                self.assertTrue(mask[mask.shape[0]//2, :n].all())
                np.testing.assert_array_equal(mask, mask[:, ::-1])
        g, table, _ = tiny_setup(self.root)
        for mode, name in [('gap', '极简留缝'), ('empty', '空白起点')]:
            cfg = replace(self.cfg, dbs_template=mode, dc_path_policy='disconnected',
                          dbs_symmetry='ud', evaluation_budget=1)
            directory, end = run_task(None, FREQS, cfg, RunControl(), lambda e: None,
                                      geometry=g, table=table, output_root=self.root/'runs')
            self.assertIn(name, str(directory))
            manifest, _, _, session = read_finished_run(directory, (5, 5), g)
            self.assertEqual(manifest['config']['dbs_template'], mode)
            np.testing.assert_array_equal(load_mask(Path(manifest['initial_grid']), (5, 5), g),
                                          dbs_start_mask(g, None, mode))
            self.assertEqual(end['evaluations'], 1)
        with self.assertRaisesRegex(ValueError, '直通'):
            run_task(None, FREQS, replace(cfg, dc_path_policy='connected'), RunControl(), lambda e: None,
                     geometry=g, table=table, output_root=self.root/'blocked')
        self.assertFalse((self.root/'blocked').exists())

    def test_gui_real_worker_converges(self):
        from optimization.paper_ga import random_first
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from PySide6.QtTest import QTest
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from desktop.worker import SearchWorker

        app = QApplication.instance() or QApplication([])
        g, table, grid = tiny_setup(self.root)
        w = MainWindow(g, initial_grid=grid, table=table, output_root=self.root/'runs')
        try:
            w.method.setCurrentIndex(w.method.findData('dbs'))
            self.assertFalse(w.genetic.isEnabled() or w.restart_enabled.isEnabled() or w.regional.isEnabled())
            self.assertIsNone(w._control_config().evaluation_budget)
            self.assertIsNone(w.worker)
            w.dbs_cap.setValue(15)
            self.assertEqual(w._control_config().evaluation_budget, 15)
            w.dbs_cap.setValue(0)
            w.dbs_start.setCurrentIndex(1)
            self.assertTrue(w._control_config().dbs_random_start)
            w.dbs_start.setCurrentIndex(0)
            for method in ('dbs', 'dbs_two_stage', 'dbs_restart', 'dbs_multiscale'):
                w.method.setCurrentIndex(w.method.findData(method))
                for start in (0, 1, 2):
                    w.dbs_start.setCurrentIndex(start)
                    cfg = w._control_config()
                    self.assertEqual(cfg.dbs_symmetry, 'none')
                    self.assertEqual(cfg.dbs_symmetry_policy, 'free')
                    if start == 1:
                        mask, _ = random_first(cfg, TOPO, (), lambda: True, symmetry=cfg.dbs_symmetry)
                        self.assertFalse(np.array_equal(mask, mask[::-1]))
                for key in ('auto', 'staged', 'force'):
                    w.dbs_policy.setCurrentIndex(w.dbs_policy.findData(key))
                    w.dbs_start.setCurrentIndex(1)
                    cfg = w._control_config()
                    self.assertEqual(cfg.dbs_symmetry_policy, key)
                    self.assertEqual(cfg.dbs_symmetry, 'ud')
                w.dbs_policy.setCurrentIndex(0)
            w.method.setCurrentIndex(w.method.findData('dbs'))
            w.dbs_start.setCurrentIndex(0)
            w.dbs_policy.setCurrentIndex(w.dbs_policy.findData('force'))
            asymmetric = base_mask()
            asymmetric[1, 2] = True
            with self.assertRaisesRegex(ValueError, '强制对称'):
                w._control_config(asymmetric)
            for key in ('staged', 'auto'):
                w.dbs_policy.setCurrentIndex(w.dbs_policy.findData(key))
                self.assertEqual(w._control_config(asymmetric).dbs_symmetry, 'none')
            self.assertEqual(w._control_config().dbs_symmetry, 'ud')
            self.assertNotIn('→', w.dbs_symmetry.text())
            w.method.setCurrentIndex(w.method.findData('dbs_two_stage'))
            self.assertEqual(w._control_config().enhancement, 'dbs_two_stage')
            self.assertIn('上下对称 → 单像素', w.dbs_symmetry.text())
            dlg = TargetEditor(w._control_config(), w)
            self.assertFalse(dlg.restarts.isEnabled() or dlg.params['tabu_tenure'].isEnabled())
            self.assertTrue(dlg.params['dbs_workers'].isEnabled())
            dlg.close()
            w._set_frequencies(FREQS)
            w.start.click()
            self.assertIsInstance(w.worker, SearchWorker)
            deadline = time.monotonic()+60
            while w.worker is not None and time.monotonic() < deadline:
                app.processEvents()
                QTest.qWait(15)
            self.assertEqual(w.run_state, 'finished', w.state.text())
            root = w.run_directory
            self.assertIn('PNGF_DBS_先对称后单像素', str(root))
            self.assertIn('按收敛停止', str(root))
            self.assertIn('DBS 已收敛', (root/'目标与参数说明.md').read_text(encoding='utf8'))
            for name in ('manifest.json', 'summary.json'):
                data = json.loads((root/name).read_text(encoding='utf8'))
                self.assertTrue(data['dbs_converged'])
                self.assertIsNotNone(data['dbs_release'])
                self.assertEqual(data['dbs_active_symmetry'], 'none')
                self.assertEqual(data['dbs_scanned'], data['dbs_groups'])
            w.dbs_policy.setCurrentIndex(0)
            w.open_finished_run(root)
            self.assertEqual(w.dbs_policy.currentData(), 'auto')
            self.assertEqual(w.settings.dbs_symmetry, 'ud')
            self.assertIn('随后单像素试算', (root/'目标与参数说明.md').read_text(encoding='utf8'))
            self.assertIsNotNone(w.session.best)
        finally:
            if w.worker is not None:
                w.worker.control.stop()
                w.worker.wait(10000)
            w.close()

    def test_dbs_restart_escapes_one_flip_trap_and_protects_global_best(self):
        # Trap: base_mask has 0 active cells in `free`; flipping 1 cell is worse (-22 dB),
        # flipping >= 2 cells enters an improving basin where more active cells improve S21.
        free = ((0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (4, 3))

        class TrapOracle(SyntheticOracle):
            def _eval(self, mask):
                count = sum(bool(mask[c]) for c in free)
                stop_db = -25. if count == 0 else (-21. if count == 1 else -24. - 2. * count)
                return sample_s(stop_db)

            def current_result(self):
                return self._eval(self.mask)

            def propose_flip(self, *cell):
                mask = self.mask.copy()
                mask[cell] ^= True
                return mask, self._eval(mask)

            def propose_group(self, cells):
                mask = self.mask.copy()
                for cell in cells:
                    mask[cell] ^= True
                return mask, self._eval(mask)

        plain = search(TrapOracle(base_mask()), TOPO, FREQS, replace(self.cfg, enhancement='dbs'), free)
        self.assertEqual(plain['accepted_moves'], 0)
        self.assertEqual(plain['best']['worst_stop_s21_db'], -25.)

        two_stage = search(TrapOracle(base_mask()), TOPO, FREQS,
                           replace(self.cfg, enhancement='dbs_two_stage', dbs_symmetry='none'), free)
        self.assertEqual(two_stage['accepted_moves'], 0)

        events = []
        iterated = search(
            TrapOracle(base_mask()), TOPO, FREQS,
            replace(self.cfg, enhancement='dbs_restart', dbs_symmetry='none',
                    dbs_restart_patience=2, dbs_restart_candidates=2, seed=7),
            free, observe=events.append)
        self.assertEqual(iterated['stop_reason'], 'converged')
        self.assertGreaterEqual(iterated['dbs_restarts'], 1)
        self.assertEqual(iterated['dbs_stale_restarts'], 2)
        self.assertTrue(all(iterated['best_mask'][c] for c in free))
        self.assertLess(iterated['best']['rank'], plain['best']['rank'])
        self.assertTrue(any(e.get('action') == 'perturbation' for e in events))

    def test_dbs_restart_real_pngf_session_and_target_editor(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor

        g, table, grid = tiny_setup(self.root)
        app = QApplication.instance() or QApplication([])
        w = MainWindow(g, initial_grid=grid, output_root=self.root/'runs', table=table)
        try:
            w.method.setCurrentIndex(w.method.findData('dbs_restart'))
            self.assertEqual(w._control_config().enhancement, 'dbs_restart')
            self.assertIn('扰动重启', w.dbs_symmetry.text())
            dlg = TargetEditor(w._control_config(), w)
            try:
                self.assertTrue(dlg.params['dbs_restart_patience'].isEnabled())
                self.assertTrue(dlg.params['dbs_restart_candidates'].isEnabled())
                dlg.params['dbs_restart_patience'].setValue(2)
                dlg.params['dbs_restart_candidates'].setValue(2)
                updated = dlg.config(w._control_config())
                self.assertEqual(updated.dbs_restart_patience, 2)
                self.assertEqual(updated.dbs_restart_candidates, 2)
            finally:
                dlg.close()

            cfg = SearchConfig(enhancement='dbs_restart', dbs_symmetry='ud',
                               dbs_restart_patience=1, dbs_restart_candidates=2,
                               evaluation_budget=18, seed=11)
            run_dir, summary = run_task(grid, FREQS, cfg, RunControl(), lambda _: None,
                                        output_root=self.root/'runs', table=table, geometry=g,
                                        cells=((1, 1), (3, 1), (1, 3), (3, 3)))
            self.assertIn('PNGF_DBS_重启扰动', str(run_dir))
            self.assertGreaterEqual(summary['dbs_restarts'], 1)
            doc = (run_dir/'目标与参数说明.md').read_text(encoding='utf-8')
            self.assertIn('连续无改善上限 1 轮', doc)
            _, loaded_summary, _, session = read_finished_run(run_dir, (5, 5), g)
            self.assertEqual(loaded_summary['best']['rank'], list(session.best.metrics['rank']))
            w.open_finished_run(run_dir)
            self.assertEqual(w.method.currentData(), 'dbs_restart')
        finally:
            w.close()
            app.processEvents()
