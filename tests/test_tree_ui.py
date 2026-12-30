"""Isolated desktop checks for tree starts and structural coarse search."""
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from optimization.mom_search import SearchConfig
from desktop.result_files import save_target_description


class TreeControls(unittest.TestCase):
    def test_first_mask_before_search(self):
        self.check_first_mask('tree')

    def test_unsupported_tree_is_recorded_as_dual(self):
        with patch('optimization.tree_growth.supports_tree', return_value=False):
            self.check_first_mask('dual')

    def check_first_mask(self, expected_mode):
        from desktop.session import RunControl, run_task, validate_start
        from geometry.pixel_design import load_geometry
        from optimization.tree_growth import tree_candidates
        geometry = load_geometry()
        self.assertEqual(geometry['substrate']['material'], 'SiC')
        cfg = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto',
                           dbs_random_start=True, dbs_dual_growth=True, dbs_tree_growth=True,
                           dc_path_policy='disconnected')
        events = []
        with TemporaryDirectory() as tmp, patch('desktop.session.Store') as store, \
                patch('optimization.tree_growth.tree_candidates', wraps=tree_candidates) as generate, \
                patch('desktop.session.search_mom', side_effect=StopIteration) as search, \
                patch('desktop.session.save_completion', side_effect=lambda run, *_: run), \
                patch('desktop.session.update_catalog'):
            store.return_value.manifest = dict(identity='test')
            with self.assertRaises(StopIteration):
                run_task(None, [7., 8.], cfg, RunControl(), events.append, output_root=Path(tmp),
                         geometry=geometry, table=Path(tmp)/'unused')
            generate.assert_called_once()
            search.assert_called_once()
            mask = search.call_args.args[2]
            validate_start(geometry, None, cfg, mask)
            run = next(event['directory'] for event in events if event['kind'] == 'created')
            data = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(data['random_first']['mode'], expected_mode)

    def test_config_and_report(self):
        old = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto',
                           dbs_random_start=True, dbs_dual_growth=True)
        self.assertFalse(old.dbs_tree_growth)
        self.assertTrue(old.dbs_structural)
        tree = replace(old, dbs_tree_growth=True)
        self.assertEqual(SearchConfig(**asdict(tree)), tree)
        for invalid in (dict(dbs_dual_growth=False), dict(dbs_random_start=False),
                        dict(enhancement='none'), dict(dbs_structural=1), dict(dbs_tree_growth=1)):
            with self.assertRaises(ValueError):
                replace(tree, **invalid)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_target_description(root, dict(config=asdict(tree), frequencies_ghz=[7, 8]))
            report = (root/'优化目标.md').read_text(encoding='utf-8')
            self.assertIn('双端树状生长', report)
            self.assertIn('支路与耦合区粗搜', report)

    @unittest.skipUnless(importlib.util.find_spec('PySide6') and importlib.util.find_spec('pyqtgraph'),
                         'requires Qt desktop dependencies')
    def test_select_and_switch(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from geometry.pixel_design import load_geometry
        self.app = QApplication.instance() or QApplication([])
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch('desktop.app.PRESET_ROOT', root))
        self.enterContext(patch('desktop.presets.PRESET_ROOT', root))
        geometry = load_geometry()
        self.assertEqual(geometry['substrate']['material'], 'SiC')
        w = MainWindow(geometry, random_start=True, output_root=root/'runs')
        self.addCleanup(w.close)
        self.assertIsNone(w.model)
        w.method.setCurrentIndex(w.method.findData('dbs_multiscale'))
        tree = w.dbs_start.findData('tree')
        self.assertGreaterEqual(tree, 0)
        w.dbs_start.setCurrentIndex(tree)
        cfg = w._control_config()
        self.assertTrue(cfg.dbs_tree_growth and cfg.dbs_dual_growth and cfg.dbs_random_start)
        self.assertIn('树状', w.random_hint.text())
        dialog = TargetEditor(cfg, preset_root=root)
        self.addCleanup(dialog.close)
        dialog.advanced.setChecked(True)
        box = dialog.multiscale_options['dbs_structural']
        self.assertTrue(box.isChecked())
        box.setChecked(False)
        self.assertFalse(dialog.config(cfg).dbs_structural)
        dialog.strategy.setCurrentIndex(dialog.strategy.findData('legacy'))
        self.assertTrue(box.isHidden())
        w.settings = cfg
        w.dbs_start.setCurrentIndex(w.dbs_start.findData('dual'))
        self.assertFalse(w._control_config().dbs_tree_growth)
        self.assertTrue(w._control_config().dbs_dual_growth)
        w.dbs_start.setCurrentIndex(tree)
        w.method.setCurrentIndex(w.method.findData('tabu'))
        self.assertFalse(w.dbs_start.model().item(tree).isEnabled())
        self.assertFalse(w._control_config().dbs_tree_growth)
