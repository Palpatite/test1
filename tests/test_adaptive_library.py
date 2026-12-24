"""Adaptive ranking, physical trials, saved frames and lineage."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop.archive import discover, read_frame
from desktop.result_files import BEST, PROCESS
from desktop.session import RunControl, run_task
from optimization.adaptive import measures, mutate_lc, protections, score
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig
from tests.test_desktop_session import tiny_setup, FREQS


class AdaptiveTests(unittest.TestCase):
    def test_guard_before_minimax_and_split_stopbands(self):
        target = FilterTarget('bandpass', (7., 8.), ((.5, 6.), (9., 20.)))
        cfg = SearchConfig(enhancement='adaptive', target=target, protect_other_metrics=True,
                           reference_high_db=(-9., -21.))
        f = (.5, 3., 6., 7., 8., 9., 10., 20.)
        s = np.zeros((8, 2, 2), complex)
        s[:, 0, 0] = .1
        s[:, 1, 0] = 10**(np.array([-30., -17., -6., -2., -1., -9., -19., -24.])/20)
        vals, limits, excess = measures(f, s, target)
        self.assertAlmostEqual(vals['low_rebound'], -17.)
        self.assertAlmostEqual(vals['high_far'], -19.)
        guards = protections(cfg, vals)

        def ranked(**updates):
            m = dict(feasible=False, total=1., worst_stop_s21_db=-6., floating_islands=0)
            score(m, dict(vals, **updates), limits, excess, guards)
            return m

        self.assertEqual(ranked()['stage'], 2)
        self.assertLess(ranked()['rank'], ranked(high_far=-23., pass0_loss=2.1)['rank'])
        self.assertLess(ranked(high_far=-21.)['rank'], ranked()['rank'])
        self.assertEqual(ranked(high_far=-21.)['stage'], 1)
        self.assertLess(ranked(high_far=-21., stop0=-12., low_edge=-12.)['rank'],
                        ranked(high_far=-21.)['rank'])

    def test_bank_variants(self):
        from geometry.corner_bank import LIMITS
        from geometry.tunable_lc import ELEMENTS
        rng = np.random.default_rng(6)
        a, b = (), (0,)*len(LIMITS)
        for _ in range(60):
            a = mutate_lc(a, False, rng, False)
            b = mutate_lc(b, True, rng, False)
            self.assertTrue(set(a) <= set(ELEMENTS))
            self.assertTrue(all(0 <= v < n for v, n in zip(b, LIMITS)))

    def test_saved_front_and_parent(self):
        with TemporaryDirectory() as tmp, patch('desktop.session.export_images'):
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            cfg = SearchConfig(enhancement='adaptive', evaluation_budget=12, genetic_population=4)
            def run(path, control, emit):
                return run_task(path, FREQS, cfg, control, emit, geometry=g, table=table,
                                output_root=root/'optimization_results')
            first, summary = run(grid, RunControl(), lambda event: None)
            self.assertEqual(summary['evaluations'], 12)
            self.assertGreater(summary['refinement_evaluations'], 0)
            with np.load(first/PROCESS/'pareto_front.npz') as front:
                self.assertTrue(1 <= len(front['masks']) <= 4)
            trials = json.loads((first/PROCESS/'trials.json').read_text())
            self.assertEqual(sum(t['accepted'] for t in trials), summary['accepted_moves'])
            control = RunControl()
            second, stopped = run(first/BEST/'best.npz', control,
                                  lambda e: control.stop() if e['kind']=='progress' else None)
            self.assertEqual(stopped['stop_reason'], 'user_stop')
            with patch('desktop.archive.load_geometry', return_value=g):
                records, errors = discover(root)
            self.assertFalse(errors)
            self.assertEqual(len(records), 2)
            child = next(r for r in records if r.directory == second)
            self.assertEqual(child.status, '未完成')
            parent = child.parent(records)
            self.assertEqual(parent.directory, first)
            np.testing.assert_array_equal(read_frame(child, child.step(0)).mask,
                                          read_frame(parent, parent.checkpoint).mask)

    def test_automatic_desktop(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from desktop.app import QApplication, MainWindow
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            w = MainWindow(g, initial_grid=grid, automatic=True, table=table, output_root=root)
            try:
                self.assertTrue(w.method.isHidden())
                self.assertEqual(w._control_config().enhancement, 'adaptive')
                self.assertFalse(w._control_config().genetic_on_stall)
                self.assertIsNone(w.worker)
                from PySide6.QtTest import QTest
                from time import monotonic
                w._set_frequencies(FREQS)
                w.budget.setValue(6)
                with patch('desktop.session.export_images'):
                    w.start.click()
                    deadline = monotonic()+40
                    while w.worker is not None and monotonic() < deadline:
                        QTest.qWait(25)
                self.assertEqual(w.run_state, 'finished', w.state.text())
                self.assertIn('max_gap', w.session.best.metrics)
                self.assertIn('最大相对超标', w.metrics.verticalHeaderItem(1).text())
                self.assertTrue((w.run_directory/PROCESS/'pareto_front.npz').exists())
            finally:
                w.close()
                app.processEvents()
