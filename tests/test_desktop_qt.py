"""Offscreen GUI smoke tests; no production table or production search is used."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest


HAS_QT = (importlib.util.find_spec('PySide6') is not None
          and importlib.util.find_spec('pyqtgraph') is not None)


@unittest.skipUnless(HAS_QT, 'install requirements-desktop.txt to run GUI tests')
class DesktopQtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate, timeout=8):
        from PySide6.QtTest import QTest
        deadline = time.monotonic()+timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_target_editor_applies_bandpass_widths_and_algorithm_parameters(self):
        from unittest.mock import patch
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from optimization.mom_search import SearchConfig
        from PySide6.QtWidgets import QDialog
        from PySide6.QtCore import QEvent
        from tests.test_desktop_session import tiny_setup

        with TemporaryDirectory() as temp:
            g, _, grid = tiny_setup(Path(temp))
            window = MainWindow(g, initial_grid=grid)
            dialog = TargetEditor(SearchConfig(), window)
            try:
                self.assertFalse(dialog.external_seeds.isChecked())
                self.assertFalse(dialog.config(SearchConfig()).genetic_external_seeds)
                self.assertFalse(dialog.restarts.isChecked())
                self.assertFalse(window.restart_enabled.isChecked())
                self.assertFalse(window.restart_patience.isEnabled())
                window.restart_enabled.setChecked(True)
                window.restart_patience.setValue(75)
                self.assertTrue(window.restart_patience.isEnabled())
                window.restart_enabled.setChecked(False)
                self.assertFalse(window.restart_patience.isEnabled())
                self.assertFalse(dialog.params['restart_patience'].isEnabled())
                dialog.restarts.setChecked(True)
                self.assertTrue(dialog.params['restart_patience'].isEnabled())
                dialog.restarts.setChecked(False)
                self.assertEqual(dialog.params['restart_patience'].value(), 150)
                self.assertEqual(dialog.params['restart_candidates'].value(), 5)
                for key, box in {**dialog.boxes, **dialog.params}.items():
                    self.assertTrue(box.toolTip())
                    dialog.eventFilter(box, QEvent(QEvent.Type.FocusIn))
                    self.assertIn(box.toolTip().splitlines()[0], dialog.help.toPlainText())
                dialog.eventFilter(dialog.boxes['s11'], QEvent(QEvent.Type.Enter))
                self.assertIn('−20 dB', dialog.help.toPlainText())
                self.assertIn('更严格', dialog.help.toPlainText())
                dialog.kind.setCurrentIndex(dialog.kind.findData('bandpass'))
                dialog.boxes['width_low'].setValue(1.5)
                dialog.boxes['width_high'].setValue(2.5)
                dialog.boxes['s11'].setValue(-18)
                dialog.params['genetic_trials'].setValue(180)
                target = dialog.target()
                self.assertEqual(target.passband, (6., 10.))
                self.assertEqual(target.stopbands, ((.5, 4.5), (12.5, 20.)))
                with patch('desktop.presets.PRESET_ROOT', Path(temp)/'presets'), patch(
                        'desktop.app.TargetEditor', return_value=dialog), patch.object(
                        dialog, 'exec', return_value=QDialog.DialogCode.Accepted):
                    window._edit_target()
                self.assertEqual(window.target, target)
                self.assertEqual(window.curve.target, target)
                self.assertEqual(window.settings.genetic_trials, 180)
                self.assertFalse(window.lowband.isEnabled())
                self.assertIn('4.5', window.frequencies.text())
                self.assertIn('12.5', window.frequencies.text())
                self.assertIsNone(window.worker)
                self.assertEqual(len(window.curve.target_items), 9)  # 5 shaded regions, 4 limits
                window._start()
                self.assertIsNone(window.worker)
                self.assertEqual(window.run_state, 'error')
                self.assertIn('带通目标禁止', window.state.text())
            finally:
                dialog.close()
                window.close()

    def test_manual_start_pause_resume_stop_with_real_mom_worker(self):
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from desktop.result_files import BEST
        from tests.test_desktop_session import tiny_setup
        from PySide6.QtCore import QTimer

        with TemporaryDirectory() as temp:
            root = Path(temp)
            geometry, table, grid = tiny_setup(root)
            submitted_configs = []

            def make_worker(path, ghz, config, parent):
                submitted_configs.append(config)
                worker = SearchWorker(path, ghz, config, parent, output_root=root/'runs',
                                      table=table, geometry=geometry,
                                      cells=((1, 1), (1, 3), (2, 2)))
                worker.control.pause()  # hold at a known boundary before initializing the tiny table
                return worker

            window = MainWindow(geometry, make_worker, grid)
            window.show()
            try:
                self.app.processEvents()
                self.assertIsNone(window.worker)
                self.assertFalse((root/'runs').exists())
                self.assertIsNotNone(window.boards[1].image.image)
                self.assertIn('初始版图预览', window.boards[1].getPlotItem().titleLabel.text)
                self.assertEqual(len(window.frequencies.text().split(',')), 21)
                window.quick.click()
                self.assertEqual(len(window.frequencies.text().split(',')), 9)
                window.frequencies.setText('0.5, 8, 10, 20')
                window.genetic.setChecked(False)
                window.budget.setValue(4)
                window.restart_patience.setValue(37)
                window.start.click()
                self.wait_for(lambda: window.run_state == 'paused')
                self.assertFalse(submitted_configs[-1].restart_enabled)
                self.assertEqual(submitted_configs[-1].restart_patience, 37)
                self.assertTrue(window.genetic_patience.isEnabled())
                window.genetic_patience.setValue(51)
                self.assertEqual(window.worker.control.genetic_patience(), 51)
                ticks = []
                QTimer.singleShot(0, lambda: ticks.append(True))
                self.wait_for(lambda: bool(ticks))
                window.stop.click()
                self.wait_for(lambda: window.worker is None)
                self.assertIn('用户停止', window.state.text())
                self.assertIsNone(window.run_directory)
                self.assertIn('未保存', window.location.text())

                window.restart_enabled.setChecked(True)
                window.restart_patience.setValue(37)
                window.start.click()
                self.wait_for(lambda: window.run_state == 'paused')
                self.assertTrue(submitted_configs[-1].restart_enabled)
                self.assertEqual(submitted_configs[-1].restart_patience, 37)
                window.resume.click()
                self.wait_for(lambda: window.worker is None)
                summary = json.loads((window.run_directory/'summary.json').read_text(encoding='utf-8'))
                manifest = json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
                self.assertTrue(manifest['config']['restart_enabled'])
                self.assertEqual(manifest['config']['restart_patience'], 37)
                self.assertGreater(summary['evaluations'], 0)
                self.assertGreater(summary['accepted_moves'], 0)
                self.assertEqual(window.history.count(), 1+summary['accepted_moves'])
                self.assertEqual(window.session.current.step, summary['accepted_moves'])
                self.assertIn('当前接受版', window.boards[1].getPlotItem().titleLabel.text)
                self.assertEqual(window.session.previous.step, summary['accepted_moves']-1)
                self.assertIn('GHz', window.metrics.item(4, 1).text())
                self.assertTrue(window.curve.series[0][0].getData()[0].size)
                self.assertTrue(window.curve.series[0][1].getData()[0].size)
                (_, f, a, b), *_ = window.curve.readout(8.2)
                self.assertEqual(f, 8.)
                self.assertAlmostEqual(a, window.curve.series[0][0].getData()[1][1])
                self.assertAlmostEqual(b, window.curve.series[0][1].getData()[1][1])
                from PySide6.QtCore import QPointF, Qt
                from PySide6.QtTest import QTest
                pos = window.curve.getViewBox().mapViewToScene(QPointF(8.2, -10.))
                window.curve._moved((pos,))
                hover = window.curve.tip.textItem.toPlainText()
                self.assertIn('8 GHz', hover)
                self.assertIn('S11', hover)
                self.assertIn('S21', hover)
                thumb = window.boards[1]
                p = thumb.mapFromScene(thumb.getViewBox().mapViewToScene(QPointF(.2, 0)))
                QTest.mouseClick(thumb.viewport(), Qt.MouseButton.LeftButton, pos=p)
                self.wait_for(lambda: 1 in window.zoom_views)
                zoom, image = window.zoom_views[1]
                self.assertFalse(zoom.isModal())
                self.assertIsNotNone(image.image.image)
                zoom.close()
                self.wait_for(lambda: 1 not in window.zoom_views)
                self.assertIsNotNone(window.boards[3].image.image)
                window.history.setCurrentRow(0)
                self.assertEqual(window.selected.step, 0)
                self.assertIsNot(window.selected, window.session.current)
                window.show_best.setChecked(True)
                self.assertTrue(all(item.getData()[0] is not None for item in window.curve.series[2]))
                self.assertTrue(window.legend.keys[2][0].isVisible())
                window.show_best.setChecked(False)
                self.assertTrue(all(item.getData()[0] is None for item in window.curve.series[2]))
                self.assertTrue(window.legend.keys[2][0].isHidden())
                window.open_finished_run(window.run_directory)
                self.assertIsNone(window.worker)
                self.assertEqual(window.session.current.step, summary['accepted_moves'])
                finished_run = window.run_directory
                window.refine.click()
                self.assertEqual(len(window.frequencies.text().split(',')), 21)
                self.assertEqual(Path(window.path.text()), finished_run/BEST/'best.npz')
                self.assertIsNone(window.session.current)
                self.assertIsNotNone(window.preview_mask)
                self.assertIsNone(window.worker)
                alternate = root/'alternate.json'
                import numpy as np
                mask = window.preview_mask.copy()
                mask[1, 0] = not mask[1, 0]
                alternate.write_text(json.dumps(dict(grid=mask.astype(int).tolist())), encoding='utf-8')
                window._set_initial_grid(alternate)
                np.testing.assert_array_equal(window.preview_mask, mask)
                self.assertEqual(window.history.count(), 0)
                self.assertIsNone(window.curve.series[0][0].getData()[0])
                self.assertIn('初始版图预览', window.boards[1].getPlotItem().titleLabel.text)
            finally:
                window.close()
                self.wait_for(lambda: window.worker is None)

    def test_target_import_preserves_algorithm_and_sampling_and_autosaves_without_starting(self):
        from dataclasses import replace
        from unittest.mock import patch
        from PySide6.QtWidgets import QDialog
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from desktop.presets import save_preset, load_preset
        from desktop.session import parse_frequencies
        from optimization.filter_target import FilterTarget
        from optimization.mom_search import SearchConfig
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, _, grid = tiny_setup(root)
            config = SearchConfig(target=FilterTarget('bandpass', (7, 8.4), ((.5, 5.8), (9.6, 20))),
                                  enhancement='genetic', seed=73, evaluation_budget=2000,
                                  regional_groups=True, restart_enabled=True, restart_patience=37)
            frequencies = tuple(sorted((*config.target.endpoints, 7.123456789)))
            path = save_preset(config.target, root/'import')
            # Legacy files must also leave the current search settings untouched.
            import json
            from dataclasses import asdict
            from desktop.presets import LEGACY_SCHEMA
            path = root/'legacy.json'
            path.write_text(json.dumps(dict(schema=LEGACY_SCHEMA, config=asdict(config),
                                            frequencies_ghz=frequencies)), encoding='utf-8')
            window = MainWindow(g, initial_grid=grid)
            current = SearchConfig(enhancement='anneal', seed=41, evaluation_budget=1234,
                                   genetic_selection='scalar', genetic_patience=81,
                                   restart_enabled=True, restart_patience=92, restart_batches=7)
            window.settings = current
            window.method.setCurrentIndex(window.method.findData('anneal'))
            window.seed.setValue(41)
            window.budget.setValue(1234)
            window.restart_enabled.setChecked(True)
            window.restart_patience.setValue(92)
            window.genetic_patience.setValue(81)
            window.genetic.setChecked(current.genetic_on_stall)
            window.regional.setChecked(current.regional_groups)
            local_frequencies = (.5, 2.25, 8, 10, 20)
            window._set_frequencies(local_frequencies)
            dialog = TargetEditor(current, window, frequencies=local_frequencies)
            expected = replace(current, target=config.target)
            expected_frequencies = tuple(sorted(set((*local_frequencies, *config.target.endpoints))))
            try:
                dialog.import_file(path)
                self.assertEqual(dialog.config(current), expected)
                self.assertEqual(dialog.frequencies(), expected_frequencies)
                bad = root/'bad.json'
                bad.write_text('{}')
                with self.assertRaises(ValueError):
                    dialog.import_file(bad)
                self.assertEqual(dialog.config(current), expected)
                with patch('desktop.presets.PRESET_ROOT', root/'saved'), patch(
                        'desktop.app.TargetEditor', return_value=dialog), patch.object(
                        dialog, 'exec', return_value=QDialog.DialogCode.Accepted):
                    window._edit_target()
                self.assertEqual(window.settings, expected)
                self.assertEqual(window.method.currentData(), 'anneal')
                self.assertEqual(window.budget.value(), 1234)
                self.assertEqual(window.seed.value(), 41)
                self.assertEqual(window.restart_patience.value(), 92)
                self.assertTrue(window.restart_enabled.isChecked())
                self.assertEqual(parse_frequencies(window.frequencies.text(), config.target), expected_frequencies)
                saved = list((root/'saved').glob('*.json'))
                self.assertEqual(len(saved), 1)
                self.assertEqual(load_preset(saved[0]), config.target)
                self.assertIsNone(window.worker)
            finally:
                dialog.close()
                window.close()

    def test_map_elites_manual_start_real_worker_and_parameter_controls(self):
        from unittest.mock import patch
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from desktop.target_editor import TargetEditor
        from optimization.mom_search import SearchConfig
        from tests.test_desktop_session import tiny_setup
        from desktop.result_files import PROCESS
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)

            def factory(path, frequencies, config, parent):
                return SearchWorker(path, frequencies, config, parent,
                                    geometry=g, table=table, output_root=root/'runs')

            window = MainWindow(g, initial_grid=grid, worker_factory=factory)
            dialog = TargetEditor(SearchConfig(), window)
            try:
                dialog.selection.setCurrentIndex(dialog.selection.findData('map_elites'))
                dialog.params['map_bins'].setValue(4)
                configured = dialog.config(SearchConfig())
                self.assertEqual(configured.genetic_selection, 'map_elites')
                self.assertEqual(configured.map_bins, 4)
                window.settings = configured
                window.method.setCurrentIndex(window.method.findData('map_elites'))
                window.budget.setValue(10)
                window.genetic.setChecked(False)
                window.frequencies.setText('0.5, 8, 10, 20')
                window.show()
                self.app.processEvents()
                self.assertIsNone(window.worker)
                self.assertFalse((root/'runs').exists())
                with patch('desktop.session.export_images'):
                    window.start.click()
                    self.wait_for(lambda: window.worker is None)
                self.assertEqual(window.run_state, 'finished')
                self.assertTrue((window.run_directory/PROCESS/'diversity_archive.npz').is_file())
                self.assertIsNotNone(window.session.current)
            finally:
                dialog.close()
                window.close()

    def test_layout_history_geometry_switches_grid_feed_and_image_scale(self):
        from desktop.plots import LayoutPlot
        from geometry.pixel_design import load_geometry
        from tests.test_geometry_versions import legacy_geometry
        import numpy as np
        current = load_geometry()
        plot = LayoutPlot(current, 'history')
        try:
            plot.set_mask(np.ones((51, 50), bool))
            self.assertAlmostEqual(plot.rect.width(), 2.5)
            plot.set_geometry(legacy_geometry())
            self.assertAlmostEqual(plot.rect.width(), 4.)
            self.assertAlmostEqual(plot.image.mapRectToParent(plot.image.boundingRect()).width(), 4.)
            self.assertAlmostEqual(plot.feed_shapes[1].rect().width(), .08)
            plot.set_geometry(current)
            self.assertAlmostEqual(plot.rect.height(), 2.55)
            self.assertAlmostEqual(plot.feed_shapes[1].rect().width(), .05)
        finally:
            plot.close()
