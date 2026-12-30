"""Multiscale DBS desktop controls and archive metadata, with no production run."""
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from optimization.mom_search import SearchConfig
from desktop.result_files import save_target_description
from desktop.run_storage import algorithm


class MultiscaleReportTests(unittest.TestCase):
    def test_archive(self):
        config = asdict(SearchConfig(enhancement='dbs_multiscale'))
        self.assertIn('自适应多尺度', algorithm(config))
        details = dict(starts=3, pair_trials=11, added_ghz=[7.25], stages={'双像素': 11},
                       coarse_reentries=[20,40],
                       macro_cycles=[dict(branches=[dict(removed=3, trials=50)])])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_target_description(root, dict(config=config, frequencies_ghz=[7, 7.25, 8]),
                                    dict(multiscale=details))
            data = json.loads((root/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(data['multiscale'], details)
            report = (root/'优化目标.md').read_text(encoding='utf-8')
            for term in ('40%', '60%', '起点 3', '双像素 11', '补频 7.25',
                         '宏观调谐 1 轮', '拆旧建新 1 条', '恢复分块粗搜 2 次'):
                self.assertIn(term, report)


@unittest.skipUnless(importlib.util.find_spec('PySide6') and importlib.util.find_spec('pyqtgraph'),
                     'requires Qt desktop dependencies')
class MultiscaleQtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def window(self):
        from desktop.app import MainWindow
        from geometry.pixel_design import load_geometry
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch('desktop.app.PRESET_ROOT', root))
        self.enterContext(patch('desktop.presets.PRESET_ROOT', root))
        w = MainWindow(load_geometry(), random_start=True, output_root=root/'runs')
        self.addCleanup(w.close)
        w.method.setCurrentIndex(w.method.findData('dbs_multiscale'))
        return w

    def test_algorithm_specific_controls(self):
        w = self.window()
        for widget in (w.seed, w.regional, w.restart_enabled, w.genetic, w.scoring,
                       w.protect, w.bounded, w.resume, w.stop, w.result_button):
            self.assertTrue(widget.isHidden(), widget)
        self.assertFalse(w.open_run.isHidden())
        self.assertFalse(w.dbs_cap.isHidden())
        w.method.setCurrentIndex(w.method.findData('tabu'))
        for widget in (w.seed, w.regional, w.restart_enabled, w.genetic, w.scoring):
            self.assertFalse(widget.isHidden(), widget)
        self.assertTrue(w.dbs_cap.isHidden())

    def test_editor_filters_advanced_options(self):
        from desktop.target_editor import TargetEditor
        w = self.window()
        w.dbs_start.setCurrentIndex(w.dbs_start.findData('dual'))
        dialog = TargetEditor(w._control_config(), preset_root=w.preset_root)
        self.addCleanup(dialog.close)
        dialog.show()
        self.assertFalse(dialog.multiscale_options['dbs_active'].isVisible())
        dialog.advanced.setChecked(True)
        self.assertTrue(dialog.multiscale_options['dbs_active'].isVisible())
        for key in ('paper_initial_density', 'temperature', 'dbs_restart_patience'):
            self.assertFalse(dialog.params[key].isVisible(), key)
        dialog.unlimited.setChecked(False)
        self.assertTrue(dialog.params['dbs_restart_patience'].isVisible())
        w.method.setCurrentIndex(w.method.findData('anneal'))
        other = TargetEditor(w._control_config(), preset_root=w.preset_root)
        self.addCleanup(other.close)
        other.show()
        self.assertTrue(other.params['temperature'].isVisible())
        self.assertFalse(other.params['tabu_tenure'].isVisible())

    def test_screening_progress(self):
        w = self.window()
        w._state('running')
        screen = dict(index=3, count=6, style='块状', round=2, done=18, budget=30,
                      initial=1250., current=768.)
        event = dict(kind='progress', phase='dbs', dbs_screen=screen, dbs_sweep=0,
                     dbs_scanned=0, dbs_groups=0)
        w._event(event)
        for term in ('第2轮', '3/6', '块状', '18/30', '1250→768', '改善39%'):
            self.assertIn(term, w.state.text())
        self.assertNotIn('扫描', w.state.text())
        for initial in (None, 0.):
            screen.update(initial=initial, current=None)
            w._event(event)
            self.assertNotIn('改善', w.state.text())
            self.assertNotIn('None', w.state.text())

    def test_concise_stage_progress(self):
        import numpy as np
        from optimization.active_dbs import Schedule
        from optimization.mom_search import SearchConfig, search
        from optimization.pixel_topology import PixelTopology
        from tests.test_active_dbs import FREQS, SlowGain
        w = self.window()
        w._state('running')
        cases = (
            (dict(dbs_activity=dict(kind='macro', round=2, level=3, index=1, count=2,
                                    source='interdigitate', done=180, budget=600)),
             ('宏观调谐', '第2轮 第3阶段', '分支 1/2（挖槽插指）', '180/600步'), ('扫描', '空间 P1')),
            (dict(dbs_activity=dict(kind='macro', round=1, level=5, index=1, count=1,
                                    source='remote', done=900, budget=3000)),
             ('宏观调谐', '第1轮 第5阶段', '破局深挖（远端生长）', '900/3000步'), ('分支', '扫描')),
            (dict(dbs_activity=dict(kind='coarse', stage='支路粗搜', index=3, count=7,
                                    action='fold', done=8, budget=13)),
             ('支路粗搜', '候选 3/7（末端折返）', '8/13步'), ('扫描',)),
            (dict(dbs_activity=dict(kind='active', round=4, branch='paths', done=5, budget=12)),
             ('主动探索', '第4轮（路径延伸）', '5/12步'), ('扫描',)),
            (dict(dbs_activity=dict(kind='probe', done=12, budget=28)),
             ('补频检查', '频点 12/28'), ('扫描',)),
            (dict(dbs_activity=dict(kind='perturb', restart=2, stale=1, done=5, budget=12)),
             ('扰动重启', '第2次', '选点 5/12'), ('扫描',)),
            (dict(dbs_stage='单像素 · 传输', dbs_sweep=3, dbs_scanned=840, dbs_groups=2448,
                  dbs_port_trials={'P1': 100, 'P2': 90, 'both': 40}),
             ('单像素微调（传输优先）', '第3轮 840/2448'), ('空间 P1', '扫描')),
        )
        for extra, expected, excluded in cases:
            w._event({**dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9), **extra})
            text = w.state.text()
            for term in expected:
                self.assertIn(term, text)
            for term in excluded:
                self.assertNotIn(term, text)
        base = np.zeros((31, 32), bool)
        base[15, :15] = base[15, 17:] = True
        base[5:24, 7] = base[9:26, 24] = True
        top = PixelTopology(base.shape, (480,), (511,), False,
                            allow_islands=False, forbid_diagonal=True)
        cfg = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto', allow_islands=False,
                           forbid_diagonal=True, dc_path_policy='disconnected', dbs_refine_points=0,
                           dbs_starts=1, evaluation_budget=75)
        activities = []
        search(SlowGain(base), top, FREQS, cfg,
               observe=lambda e: activities.append(e['dbs_activity']) if e.get('dbs_activity') else None)
        with patch.object(Schedule, 'platform', return_value='plateau'), \
                patch('optimization.multiscale.block_groups', return_value=[]):
            search(SlowGain(base), top, FREQS, cfg,
                   observe=lambda e: activities.append(e['dbs_activity']) if e.get('dbs_activity') else None)
        kinds = {item['kind'] for item in activities}
        self.assertIn('coarse', kinds)
        self.assertIn('macro', kinds)
        macro_items = [item for item in activities if item['kind'] == 'macro' and item.get('done')]
        self.assertTrue(any(item['round'] == 1 and item['level'] == 1 for item in macro_items))

    def test_candidate_panel_follow_and_switch(self):
        import numpy as np
        from optimization.active_dbs import Schedule
        from optimization.mom_search import SearchConfig, search
        from optimization.pixel_topology import PixelTopology
        from tests.test_active_dbs import FREQS, SlowGain

        w = self.window()
        w._state('running')
        self.assertEqual(w.candidate_box.currentData(), 'follow')
        self.assertNotIn('上一接受版', w.boards[0].getPlotItem().titleLabel.text)

        m1 = np.zeros(w.shape, bool)
        m1[5:12, 10] = True
        m2 = np.zeros(w.shape, bool)
        m2[20:28, 30] = True
        m1_l2 = m1.copy()
        m1_l2[5:15, 10] = True

        w._event(dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9,
                      dbs_candidate=dict(key='macro:1:1', stage='宏观1轮 L1', index=1,
                                         action='interdigitate_trim', score=63.4, mask=m1)))
        self.assertIn('挖槽插指+拆旧', w.boards[0].getPlotItem().titleLabel.text)
        self.assertIn('63.4', w.boards[0].getPlotItem().titleLabel.text)

        w._event(dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9,
                      dbs_candidate=dict(key='macro:1:2', stage='宏观1轮 L1', index=2,
                                         action='parallel_trim', score=71.2, mask=m2)))
        self.assertIn('平行耦合+拆旧', w.boards[0].getPlotItem().titleLabel.text)

        # Pinning branch 1 keeps branch 1 displayed while background events arrive,
        # and refreshes branch 1 in place when branch 1 advances to L2.
        idx1 = w.candidate_box.findData('macro:1:1')
        self.assertGreater(idx1, 0)
        w.candidate_box.setCurrentIndex(idx1)
        self.assertIn('挖槽插指+拆旧', w.boards[0].getPlotItem().titleLabel.text)
        w._event(dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9,
                      dbs_candidate=dict(key='macro:1:2', stage='宏观1轮 L1', index=2,
                                         action='parallel_trim', score=69.0, mask=m2)))
        self.assertIn('挖槽插指+拆旧', w.boards[0].getPlotItem().titleLabel.text)
        w._event(dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9,
                      dbs_candidate=dict(key='macro:1:1', stage='宏观1轮 L2', index=1,
                                         action='interdigitate_trim', score=59.8, mask=m1_l2)))
        self.assertIn('L2', w.boards[0].getPlotItem().titleLabel.text)
        self.assertIn('59.8', w.boards[0].getPlotItem().titleLabel.text)

        # Switching back to follow shows the latest candidate (macro:1:1 @ 59.8, then macro:1:2).
        w.candidate_box.setCurrentIndex(0)
        w._event(dict(kind='progress', phase='dbs', dbs_sweep=1, dbs_scanned=0, dbs_groups=9,
                      dbs_candidate=dict(key='macro:1:2', stage='宏观1轮 L2', index=2,
                                         action='parallel_trim', score=64.5, mask=m2)))
        self.assertIn('平行耦合+拆旧', w.boards[0].getPlotItem().titleLabel.text)
        self.assertIn('64.5', w.boards[0].getPlotItem().titleLabel.text)

        base = np.zeros((31, 32), bool)
        base[15, :15] = base[15, 17:] = True
        base[5:24, 7] = base[9:26, 24] = True
        top = PixelTopology(base.shape, (480,), (511,), False,
                            allow_islands=False, forbid_diagonal=True)
        cfg = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto', allow_islands=False,
                           forbid_diagonal=True, dc_path_policy='disconnected', dbs_refine_points=0,
                           dbs_starts=1, evaluation_budget=75)
        emitted_candidates = []
        with patch.object(Schedule, 'platform', return_value='plateau'), \
                patch('optimization.multiscale.block_groups', return_value=[]):
            search(SlowGain(base), top, FREQS, cfg,
                   observe=lambda e: emitted_candidates.append(e['dbs_candidate']) if e.get('dbs_candidate') else None)
        self.assertTrue(emitted_candidates)
        self.assertEqual(emitted_candidates[-1]['mask'].shape, base.shape)

    def test_controls_and_editor(self):
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from geometry.pixel_design import load_geometry
        with TemporaryDirectory() as tmp, patch('desktop.app.PRESET_ROOT', Path(tmp)), \
                patch('desktop.presets.PRESET_ROOT', Path(tmp)):
            w = MainWindow(load_geometry(), random_start=True, output_root=Path(tmp)/'runs')
            self.addCleanup(w.close)
            w.scoring.setCurrentIndex(w.scoring.findData('pass_s11'))
            w.method.setCurrentIndex(w.method.findData('dbs_multiscale'))
            self.assertEqual(w._control_config().dbs_strategy, 'auto')
            self.assertTrue(w._control_config().dbs_auto_seed)
            self.assertTrue(w._control_config().dbs_unlimited)
            w.dbs_start.setCurrentIndex(w.dbs_start.findData('dual'))
            self.assertTrue(w._control_config().dbs_dual_growth)
            self.assertTrue(w._control_config().dbs_random_start)
            self.assertFalse(w._control_config().dbs_template)
            w.dbs_start.setCurrentIndex(2)
            strict_dialog = TargetEditor(w._control_config(), preset_root=Path(tmp))
            self.addCleanup(strict_dialog.close)
            self.assertFalse(strict_dialog.params['dbs_starts'].isEnabled())
            strict_dialog.multiscale_options['dbs_strict_start'].setChecked(False)
            self.assertTrue(strict_dialog.params['dbs_starts'].isEnabled())
            w.dbs_start.setCurrentIndex(1)
            self.assertEqual(w.method.currentText(), '自适应多尺度 DBS')
            self.assertFalse(w.scoring.isEnabled())
            cfg = w._control_config()
            self.assertTrue(cfg.dbs_random_start)
            self.assertEqual(cfg.scoring_mode, 'all')
            dialog = TargetEditor(cfg, preset_root=Path(tmp))
            self.addCleanup(dialog.close)
            self.assertFalse(dialog.scoring.isEnabled())
            dialog.strategy.setCurrentIndex(dialog.strategy.findData('deep'))
            self.assertEqual(dialog.config(cfg).dbs_strategy,'deep')
            dialog.auto_seed.setChecked(False)
            self.assertFalse(dialog.config(cfg).dbs_auto_seed)
            self.assertTrue(dialog.multiscale_options['dbs_active'].isChecked())
            self.assertEqual(dialog.params['dbs_interval'].value(), 20)
            dialog.params['dbs_interval'].setValue(15)
            self.assertEqual(dialog.config(cfg).dbs_interval, 15)
            for key in ('dbs_strict_start', 'dbs_spatial', 'dbs_s22', 'dbs_active'):
                box = dialog.multiscale_options[key]
                box.toggle()
                self.assertEqual(getattr(dialog.config(cfg), key), box.isChecked())
            dialog.params['dbs_loss_pct'].setValue(8)
            self.assertEqual(dialog.config(cfg).dbs_loss_pct, 8)
            for key in ('dbs_workers', 'dbs_restart_candidates', 'dbs_restart_patience'):
                self.assertTrue(dialog.params[key].isEnabled())
            for key, lo, hi, default in (('dbs_starts', 1, 32, 4), ('dbs_pairs', 1, 10000, 2000),
                                         ('dbs_refine_points', 0, 16, 4)):
                box = dialog.params[key]
                self.assertEqual((box.minimum(), box.maximum(), box.value()), (lo, hi, default))
                box.setValue(lo)
                self.assertEqual(getattr(dialog.config(cfg), key), lo)
            w.method.setCurrentIndex(w.method.findData('dbs_restart'))
            self.assertTrue(w.scoring.isEnabled())
            w.method.setCurrentIndex(w.method.findData('dbs_multiscale'))
            w._state('running')
            w._event(dict(kind='progress', phase='dbs', dbs_stage='双像素', dbs_sweep=4,
                          dbs_scanned=3, dbs_groups=5))
            self.assertIn('双像素', w.state.text())
            w._event(dict(kind='finished', stop_reason='converged', elapsed_seconds=1.,
                          dbs_stale_restarts=3, best={'feasible': False}))
            self.assertIn('连续 3 轮', w.state.text())
            self.assertIn('未达标', w.state.text())
            w._state('idle')
            w.model = SimpleNamespace(settings=dict(kind='fixed_stadium_bv', centre_mm=[0, 0]))
            with patch('desktop.app.bv_entries', return_value=[None]):
                w._sync_controls()
                self.assertFalse(w.method.model().item(w.method.currentIndex()).isEnabled())
                w._start()
            self.assertIn('仅支持普通平面像素', w.state.text())
            self.assertIsNone(w.worker)
