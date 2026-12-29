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
