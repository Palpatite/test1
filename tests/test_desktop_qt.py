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

    def setUp(self):
        from unittest.mock import patch
        self.presets_temp = TemporaryDirectory()
        self.addCleanup(self.presets_temp.cleanup)
        self.target_root = Path(self.presets_temp.name)/'design_targets'
        for name in ('desktop.app.PRESET_ROOT', 'desktop.presets.PRESET_ROOT'):
            patcher = patch(name, self.target_root)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_multiscale_to_greedy_uses_saved_best(self):
        from desktop.app import MainWindow
        from desktop.session import best_checkpoint
        from tests.test_desktop_session import tiny_setup
        from optimization.filter_target import FilterTarget
        import numpy as np
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            target = FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20)))
            w = MainWindow(g, initial_grid=grid, target=target, table=table, output_root=root/'runs')
            try:
                w.method.setCurrentIndex(w.method.findData('dbs_multiscale'))
                w.dbs_start.setCurrentIndex(w.dbs_start.findData('empty'))
                w.allow_islands.setChecked(False)
                w.forbid_diagonal.setChecked(True)
                w.dbs_cap.setValue(3)
                w._set_frequencies(target.endpoints)
                before_seed = w.seed.value()
                w.start.click()
                self.wait_for(lambda: w.worker is None, timeout=30)
                self.assertNotEqual(w.seed.value(),before_seed)
                self.assertEqual(json.loads((w.run_directory/'manifest.json').read_text('utf8'))['config']['seed'],
                                 w.seed.value())
                self.assertEqual(w.run_state, 'finished', w.state.text())
                best = best_checkpoint(w.run_directory)
                original = w.session.best.mask.copy()
                auto = MainWindow(g, initial_grid=best, table=table, automatic=True, output_root=root/'auto')
                try:
                    auto.open_finished_run(w.run_directory)
                    self.assertFalse(auto._random_start())
                    self.assertEqual(auto._control_config().dbs_template, '')
                    self.assertEqual(auto._control_config().enhancement, 'adaptive')
                    self.assertEqual(Path(auto.path.text()), best)
                finally:
                    auto.close()
                other = MainWindow(g, initial_grid=best, table=table, output_root=root/'reuse')
                try:
                    other.method.setCurrentIndex(other.method.findData('none'))
                    self.assertFalse(other.allow_islands.isChecked())
                    self.assertTrue(other.forbid_diagonal.isChecked())
                    self.assertTrue(other.start.isEnabled(), other.constraint_hint.text())
                finally:
                    other.close()
                w.method.setCurrentIndex(w.method.findData('none'))
                self.assertEqual(Path(w.path.text()), best)
                w.budget.setValue(2)
                w.start.click()
                self.wait_for(lambda: w.worker is None, timeout=30)
                self.assertEqual(w.run_state, 'finished', w.state.text())
                np.testing.assert_array_equal(w.session.history[0].mask, original)
                manifest = json.loads((w.run_directory/'manifest.json').read_text(encoding='utf8'))
                self.assertEqual(manifest['config']['enhancement'], 'none')
                self.assertFalse(manifest['config']['allow_islands'])
                self.assertTrue(manifest['config']['forbid_diagonal'])
                self.assertEqual(manifest['dc_path_policy'], 'disconnected')
            finally:
                w.close()

    def test_missing_plain_table_stops_before_creating_run(self):
        from desktop.app import MainWindow
        from geometry.pixel_design import load_geometry, initial_grid
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = load_geometry()
            grid = root/'grid.json'
            grid.write_text(json.dumps(dict(geometry=g, grid=initial_grid(g))), encoding='utf-8')
            w = MainWindow(g, initial_grid=grid, table=root/'missing', output_root=root/'results')
            try:
                w.start.click()
                self.assertIn('PNGF 缓存不完整', w.state.text())
                self.assertIsNone(w.worker)
                self.assertFalse((root/'results').exists())
            finally:
                w.close()

    def wait_for(self, predicate, timeout=8):
        from PySide6.QtTest import QTest
        deadline = time.monotonic()+timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_initial_response_before_start_and_during_initial_export(self):
        from threading import Event
        from unittest.mock import patch
        import numpy as np
        from desktop.app import MainWindow
        from tests.test_desktop_session import tiny_setup

        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            window = MainWindow(g, initial_grid=grid, output_root=root/'runs', table=table)
            allow_export = Event()
            export_started = Event()

            def export(*args):
                if not export_started.is_set():
                    export_started.set()
                    if not allow_export.wait(10):
                        raise RuntimeError('initial snapshot was not shown before image export')

            try:
                window.genetic.setChecked(False)
                window._set_frequencies((.5, 8, 10, 20))
                other = root/'nondefault.json'
                layout = json.loads(grid.read_text(encoding='utf-8'))
                layout['grid'][1][2] = 1
                other.write_text(json.dumps(layout), encoding='utf-8')
                window._set_initial_grid(other)
                self.assertFalse(window.legend.compute_preview.isHidden())
                window.legend.compute_preview.click()
                self.wait_for(lambda: window.preview_worker is None)
                self.assertIsNone(window.worker)
                self.assertFalse((root/'runs').exists())
                self.assertEqual(window.history.topLevelItemCount(), 0)
                frequencies = window.preview_response.frequencies
                preview = window.preview_response.snapshot
                np.testing.assert_array_equal(preview.mask, layout['grid'])
                self.assertTrue(window.legend.compute_preview.isHidden())
                self.assertEqual(frequencies, (.5, 8, 10, 20))
                np.testing.assert_array_equal(window.curve.series[0][1].getData()[0], frequencies)
                window._set_frequencies((.5, 4, 8, 10, 20))
                self.assertIsNone(window.preview_response)
                self.assertFalse(window.curve.data)
                window._set_frequencies((.5, 8, 10, 20))
                window.budget.setValue(2)
                with patch('desktop.session.export_images', side_effect=export):
                    window.start.click()
                    try:
                        self.wait_for(lambda: export_started.is_set() and window.history.topLevelItemCount() == 1)
                        np.testing.assert_allclose(window.session.history[0].scattering, preview.scattering)
                        self.assertIn('初始版图', window.curve.readout(8)[0][0])
                    finally:
                        allow_export.set()
                        self.wait_for(lambda: window.worker is None, timeout=20)
                self.assertTrue(window.legend.compute_preview.isHidden())
                window.history.setCurrentItem(window.history.topLevelItem(0))
                self.assertIs(window.selected, window.session.history[0])
                self.assertIn('初始版图', window.curve.readout(8)[0][0])
                window._latest()
                self.assertIsNone(window.selected)
                # The new import must replace step zero even if a previous run is still open.
                window._set_initial_grid(grid)
                self.assertFalse(window.legend.compute_preview.isHidden())
                self.assertEqual(window.history.topLevelItemCount(), 0)
                self.assertFalse(window.curve.data)
                window.legend.compute_preview.click()
                self.wait_for(lambda: window.preview_worker is None)
                original = json.loads(grid.read_text(encoding='utf-8'))['grid']
                np.testing.assert_array_equal(window.preview_response.snapshot.mask, original)
                self.assertFalse(np.array_equal(window.preview_response.snapshot.mask, preview.mask))
            finally:
                allow_export.set()
                window.close()

    def test_import_saved_response_uses_original_samples_without_running(self):
        import numpy as np
        from desktop.app import MainWindow
        from desktop.session import SOURCE
        from tests.test_desktop_session import tiny_setup

        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            saved_grid = json.loads(grid.read_text(encoding='utf-8'))['grid']
            frequencies = (1., 7., 9.)  # Deliberately different from the next run's sample plan.
            s = np.full((3, 2, 2), .5+.1j)
            checkpoint = root/'best.npz'
            np.savez(checkpoint, mask=saved_grid, scattering=s, frequencies_ghz=frequencies)
            window = MainWindow(g, initial_grid=grid, output_root=root/'runs', table=table)
            try:
                original_plan = window.frequency_plan
                for selected in (grid, checkpoint):
                    window._set_initial_grid(selected)
                    self.assertEqual(window.preview_response.saved_path, checkpoint)
                    self.assertTrue(window.legend.compute_preview.isHidden())
                    window.genetic.toggle()
                    self.assertEqual(window.preview_response.saved_path, checkpoint)
                    self.assertIn('历史采样', window.curve.readout(7)[0][0])
                    np.testing.assert_array_equal(window.curve.series[0][1].getData()[0], frequencies)
                    np.testing.assert_array_equal(window.preview_response.snapshot.scattering, s)
                    self.assertEqual(window.frequency_plan, original_plan)
                checkpoint.unlink()
                (root/'s_parameters_summary.json').write_text(json.dumps(dict(
                    source=SOURCE, frequencies_ghz=frequencies)), encoding='utf-8')
                import csv
                csv_path = root/'s_parameters.csv'
                with csv_path.open('w', encoding='utf-8', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['frequency_GHz', *(f'S{i}{j}_{part}' for i in (1, 2)
                                     for j in (1, 2) for part in ('real', 'imag'))])
                    writer.writerows([[freq, *([.5, .1]*4)] for freq in frequencies])
                window._set_initial_grid(grid)
                self.assertEqual(window.preview_response.saved_path, csv_path)
                np.testing.assert_array_equal(window.preview_response.snapshot.scattering, s)
                np.savez(checkpoint, mask=np.logical_not(saved_grid), scattering=s, frequencies_ghz=frequencies)
                window._set_initial_grid(grid, import_target=False)
                self.assertIsNone(window.preview_response)
                self.assertFalse(window.curve.data)
                self.assertIsNone(window.preview_worker)
                self.assertFalse((root/'runs').exists())
            finally:
                window.close()

    def test_bv_window_idle_and_exact_overlay(self):
        from desktop.app import MainWindow
        from tests.test_bv_global import BVGlobalTests
        fixture = BVGlobalTests()
        fixture.setUp()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            grid = fixture.model.generate_seed(fixture.g, root/'seed',seed=42,density=.9)
            window = MainWindow(fixture.g,initial_grid=grid,output_root=root/'runs',
                                target=fixture.config.target,model=fixture.model)
            try:
                self.assertIsNone(window.worker)
                self.assertIn('BV',window.windowTitle())
                self.assertEqual(window.model,fixture.model)
                window.show()
                self.app.processEvents()
            finally:
                window.close()

    def test_direct_pad_view_hides_connectors_and_restores_historical_geometry(self):
        from copy import deepcopy
        from desktop.plots import LayoutPlot
        from geometry.pixel_design import ROOT, load_geometry
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        legacy = deepcopy(g)
        legacy['feed']['length'] = .1
        plot = LayoutPlot(g, 'Direct pads')
        try:
            self.assertEqual(sum(item.isVisible() for item in plot.feed_shapes), 2)
            self.assertAlmostEqual(plot.port_marks[0][0].xData[0], 5.7)
            plot.set_geometry(legacy)
            self.assertEqual(sum(item.isVisible() for item in plot.feed_shapes), 4)
            self.assertAlmostEqual(plot.port_marks[0][0].xData[0], 5.6)
            plot.set_geometry(g)
            self.assertEqual(sum(item.isVisible() for item in plot.feed_shapes), 2)
            self.assertAlmostEqual(plot.port_marks[1][0].xData[0], 8.3)
        finally:
            plot.close()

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
                dialog.scoring.setCurrentIndex(dialog.scoring.findData('pass_s11'))
                self.assertTrue(dialog.protect.isEnabled())
                dialog.protect.setChecked(True)
                dialog.connection.setCurrentIndex(dialog.connection.findData('unrestricted'))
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
                self.assertEqual(window.settings.scoring_mode, 'pass_s11')
                self.assertTrue(window.settings.protect_other_metrics)
                self.assertTrue(window.protect.isChecked())
                self.assertEqual(window.settings.dc_path_policy, 'unrestricted')
                self.assertEqual(window.connection.currentData(), 'unrestricted')
                self.assertFalse(hasattr(window, 'lowband'))
                self.assertEqual(window.scoring.currentData(), 'pass_s11')
                self.assertIn(4.5, window.frequency_plan)
                self.assertIn(12.5, window.frequency_plan)
                self.assertIsNone(window.worker)
                self.assertEqual(len(window.curve.target_items), 9)  # 5 shaded regions, 4 limits
                from geometry.mom_layout import build_layout
                from optimization.pixel_topology import PixelTopology, connection_requirement
                from desktop.session import load_mask
                topology = PixelTopology.from_layout(build_layout(g), connection_requirement(target, window.connection.currentData()))
                self.assertTrue(topology.validate(load_mask(grid, (5, 5), g)).connected)
            finally:
                dialog.close()
                window.close()

    def test_bandpass_and_highpass_can_start_from_straight_layout(self):
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from optimization.filter_target import FilterTarget
        from tests.test_desktop_session import tiny_setup

        targets = (FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20))),
                   FilterTarget('highpass', (10, 20), ((.5, 8),)))
        for target, mode in zip(targets, ('pass_s11', 'pass_s21')):
            with self.subTest(kind=target.kind), TemporaryDirectory() as temp:
                root = Path(temp)
                g, table, grid = tiny_setup(root)

                def make_worker(path, ghz, config, parent):
                    return SearchWorker(path, ghz, config, parent, output_root=root/'runs',
                                        table=table, geometry=g, cells=((2, 2),))

                window = MainWindow(g, make_worker, grid, target=target)
                try:
                    window.genetic.setChecked(False)
                    window.scoring.setCurrentIndex(window.scoring.findData(mode))
                    window.protect.setChecked(True)
                    if target.kind == 'bandpass':
                        self.assertEqual(window.connection.currentData(), 'auto')
                        window._start()
                        self.assertIsNone(window.worker)
                        self.assertIn('默认禁止直通', window.state.text())
                    window.connection.setCurrentIndex(window.connection.findData('unrestricted'))
                    window.method.setCurrentIndex(window.method.findData('none'))
                    window.budget.setValue(1)
                    window._set_frequencies(target.endpoints)
                    window.start.click()
                    self.wait_for(lambda: window.worker is None, timeout=25)
                    self.assertNotEqual(window.run_state, 'error', window.state.text())
                    self.assertIsNotNone(window.run_directory)
                    manifest = json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
                    self.assertEqual(manifest['dc_path_policy'], 'unrestricted')
                    self.assertEqual(manifest['config']['scoring_mode'], mode)
                    self.assertTrue(manifest['config']['protect_other_metrics'])
                    self.assertEqual(manifest['config']['dc_path_policy'], 'unrestricted')
                    self.assertEqual(manifest['island_policy'], 'allow_all_penalized')
                    self.assertEqual(window.session.best.metrics['scoring_mode'], mode)
                    window.open_finished_run(window.run_directory)
                    self.assertEqual(window.connection.currentData(), 'unrestricted')
                    self.assertTrue(window.protect.isChecked())
                finally:
                    window.close()

    def test_explicit_disconnected_choice_rejects_straight_start_before_worker(self):
        from desktop.app import MainWindow
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            g, table, grid = tiny_setup(Path(temp))
            window = MainWindow(g, initial_grid=grid, output_root=Path(temp)/'runs', table=table)
            try:
                window.connection.setCurrentIndex(window.connection.findData('disconnected'))
                self.assertIn('禁止直通', window.connection.currentText())
                self.assertFalse(window.connection.model().item(window.connection.currentIndex()).isEnabled())
                self.assertFalse(hasattr(window, 'random_start'))
                self.assertFalse(window.start.isEnabled())
                self.assertIn('无连续金属直通', window.constraint_hint.text())
                window.start.click()
                self.assertIsNone(window.worker)
                self.assertFalse((Path(temp)/'runs').exists())
                window.connection.setCurrentIndex(window.connection.findData('unrestricted'))
                self.assertIn('允许直通或不直通', window.connection.currentText())
                self.assertTrue(window.start.isEnabled())
                self.assertFalse(window.constraint_hint.text())
            finally:
                window.close()

    def test_discard_stop_button_and_close_delete_only_current_run(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QMessageBox
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)

            def factory(path, frequencies, config, parent):
                worker = SearchWorker(path, frequencies, config, parent,
                                      geometry=g, table=table, output_root=root/'runs')
                worker.control.pause()
                return worker

            window = MainWindow(g, factory, grid)
            try:
                self.assertFalse(window.discard_stop.isEnabled())
                self.assertFalse(window.protect.isEnabled())
                window.start.click()
                self.wait_for(lambda: window.run_state == 'paused')
                directory = window.run_directory
                self.assertTrue(window.discard_stop.isEnabled())
                self.assertFalse(window.protect.isEnabled())
                with patch('desktop.app.QMessageBox.question', return_value=QMessageBox.StandardButton.No) as ask:
                    window.discard_stop.click()
                    ask.assert_called_once()
                self.assertEqual(window.run_state, 'paused')
                self.assertFalse(window.worker.control.discard_requested)
                self.assertTrue(directory.exists())
                with patch('desktop.app.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes) as ask:
                    window.discard_stop.click()
                    ask.assert_called_once()
                window.close()  # The implicit save-stop must not override explicit discard.
                self.wait_for(lambda: window.worker is None, timeout=20)
                self.assertFalse(directory.exists())
                self.assertIsNone(window.run_directory)
                self.assertIn('未保存', window.location.text())
                self.assertFalse(window.result_button.isEnabled())
                self.assertTrue(window.target_button.isEnabled())
                self.assertFalse(hasattr(window, 'refine'))
                self.assertTrue(grid.exists())
                self.assertTrue((table/'manifest.json').exists())
            finally:
                window.close()

    def test_manual_start_pause_resume_stop_with_real_mom_worker(self):
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from desktop.result_files import BEST
        from tests.test_desktop_session import tiny_setup
        from PySide6.QtCore import QTimer
        import numpy as np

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
                self.assertEqual(len(window.frequency_plan), 21)
                self.assertFalse(hasattr(window, 'quick'))
                window._set_frequencies((.5, 8, 10, 20))
                window.genetic.setChecked(False)
                self.assertFalse(window.genetic_patience.isEnabled())
                window.genetic.setChecked(True)
                window.budget.setValue(4)
                window.restart_patience.setValue(37)
                self.assertTrue(window.target_button.isEnabled())
                self.assertFalse(window.result_button.isEnabled())
                window.start.click()
                self.assertFalse(window.result_button.isEnabled())
                self.assertFalse(window.target_button.isEnabled())
                self.wait_for(lambda: window.run_state == 'paused')
                self.assertFalse(window.target_button.isEnabled())
                self.assertFalse(window.result_button.isEnabled())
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
                self.assertIsNotNone(window.run_directory)
                self.assertTrue(window.run_directory.exists())
                self.assertIn('未完成', window.location.text())
                self.assertTrue((window.run_directory/'未完成.md').is_file())
                self.assertTrue(window.target_button.isEnabled())
                self.assertTrue(window.result_button.isEnabled())

                window.genetic.setChecked(False)
                window.restart_enabled.setChecked(True)
                window.restart_patience.setValue(37)
                window.start.click()
                self.wait_for(lambda: window.run_state == 'paused')
                self.assertFalse(window.result_button.isEnabled())
                self.assertTrue(submitted_configs[-1].restart_enabled)
                self.assertEqual(submitted_configs[-1].restart_patience, 37)
                window.resume.click()
                # Includes subprocess rendering of both initial and final report artifacts.
                self.wait_for(lambda: window.worker is None, timeout=20)
                summary = json.loads((window.run_directory/'summary.json').read_text(encoding='utf-8'))
                manifest = json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
                self.assertTrue(manifest['config']['restart_enabled'])
                self.assertEqual(manifest['config']['restart_patience'], 37)
                self.assertTrue(window.target_button.isEnabled())
                self.assertTrue(window.result_button.isEnabled())
                self.assertNotIn(str(window.run_directory), window.location.text())
                from unittest.mock import patch
                with patch('desktop.app.QDesktopServices.openUrl',return_value=True) as opener:
                    window.result_button.click()
                    self.assertTrue(Path(opener.call_args.args[0].toLocalFile()).samefile(window.run_directory))
                self.assertGreater(summary['evaluations'], 0)
                self.assertGreater(summary['accepted_moves'], 0)
                self.assertEqual(window.history.topLevelItemCount(), 1+summary['accepted_moves'])
                self.assertEqual(window.session.current.step, summary['accepted_moves'])
                self.assertIn('当前接受版', window.boards[1].getPlotItem().titleLabel.text)
                self.assertEqual(window.session.previous.step, summary['accepted_moves']-1)
                self.assertIn('GHz', window.metrics.item(4, 1).text())
                window.resize(1024, 768)
                self.app.processEvents()
                table = window.metrics
                self.wait_for(lambda: all(table.rowHeight(r) >= table.sizeHintForRow(r) for r in (4, 5, 6)))
                self.assertTrue(window.curve.series[0][0].getData()[0].size)
                self.assertTrue(window.curve.series[0][1].getData()[0].size)
                self.assertEqual(len(window.curve.series), 2)
                for pair, size in zip(window.curve.series, (4.5, 6)):
                    self.assertEqual([line.opts['symbolSize'] for line in pair], [size, size])
                prior_best = window.session.best_before(window.session.current.step)
                self.assertIsNotNone(prior_best)
                np.testing.assert_allclose(window.curve.series[1][1].getData()[1],
                    20*np.log10(np.maximum(abs(prior_best.scattering[:, 1, 0]), 1e-15)))
                self.assertIn('上次最优', window.curve.readout(8)[1][0])
                (_, f, a, b), *_ = window.curve.readout(8.2)
                self.assertEqual(f, 8.)
                # The first run's genetic probes can add samples below 8 GHz.
                for series, value in zip(window.curve.series[0], (a, b)):
                    x, y = series.getData()
                    self.assertAlmostEqual(value, y[list(x).index(f)])
                from PySide6.QtCore import QPointF, Qt
                from PySide6.QtTest import QTest
                pos = window.curve.getViewBox().mapViewToScene(QPointF(8.2, -10.))
                window.curve.scene().sigMouseMoved.emit(pos)
                hover = window.curve.tip.textItem.toPlainText()
                self.assertIn('8 GHz', hover)
                self.assertIn('S11', hover)
                self.assertIn('S21', hover)
                self.assertTrue(window.curve.guide.isVisible())
                self.assertTrue(window.curve.tip.isVisible())
                # Leave before any deferred mouse event could replay, then redraw.
                from PySide6.QtCore import QEvent
                window.curve.scene().sigMouseMoved.emit(pos)
                self.app.sendEvent(window.curve.viewport(), QEvent(QEvent.Type.Leave))
                QTest.qWait(80)
                window._refresh()
                self.assertIsNone(window.curve.hover_pos)
                self.assertFalse(window.curve.guide.isVisible())
                self.assertFalse(window.curve.tip.isVisible())
                window.curve.scene().sigMouseMoved.emit(pos)
                self.assertTrue(window.curve.tip.isVisible())
                window.curve.scene().sigMouseMoved.emit(QPointF(-1, -1))
                self.assertFalse(window.curve.tip.isVisible())
                self.assertFalse(window.curve.guide.isVisible())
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
                window.history.setCurrentItem(window.history.topLevelItem(0))
                self.assertEqual(window.selected.step, 0)
                self.assertIsNot(window.selected, window.session.current)
                self.assertFalse(hasattr(window, 'show_best'))
                self.assertTrue(all(item.getData()[0] is None for item in window.curve.series[1]))
                np.testing.assert_allclose(window.curve.series[0][1].getData()[1],
                    20*np.log10(np.maximum(abs(window.selected.scattering[:, 1, 0]), 1e-15)))
                window.open_finished_run(window.run_directory)
                self.assertIsNone(window.worker)
                self.assertTrue(window.result_button.isEnabled())
                self.assertEqual(window.session.current.step, summary['accepted_moves'])
                finished_run = window.run_directory
                window._set_initial_grid(finished_run/BEST/'best.npz')
                self.assertFalse(window.result_button.isEnabled())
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
                self.assertEqual(window.history.topLevelItemCount(), 0)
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
            # Retain local samples and include the automatic bandpass quartiles and half-GHz grid.
            expected_frequencies = (.5, 2.25, 5.8, 7, 7.35, 7.5, 7.7, 8, 8.05, 8.4, 9.6, 10, 20)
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
                self.assertEqual(parse_frequencies(','.join(map(str, window.frequency_plan)), config.target), expected_frequencies)
                saved = list(self.target_root.glob('*.json'))
                self.assertEqual(len(saved), 1)
                self.assertEqual(load_preset(saved[0]), config.target)
                self.assertIsNone(window.worker)
            finally:
                dialog.close()
                window.close()

    def test_41x40_profile_starts_idle_and_uses_its_own_worker_paths(self):
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from geometry.pixel_design import ROOT, load_geometry
        from optimization.filter_target import FilterTarget
        from desktop.session import parse_frequencies
        g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        target = FilterTarget('bandpass', (7.125, 8.4), ((.5, 6.625), (8.9, 20)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            from geometry.pixel_design import export
            from geometry.mom_layout import build_layout
            from optimization.random_seed import make_independent_seed
            seed, *_ = make_independent_seed(build_layout(g), 2026112801, require_connected=False)
            export(g, seed.astype(int).tolist(), root/'seed')
            window = MainWindow(g, initial_grid=root/'seed'/'grid.json', target=target,
                                output_root=root/'new_results', table=root/'new_table')
            dialog = None
            try:
                self.assertEqual(window.shape, (41, 40))
                self.assertIn('41×40', window.windowTitle())
                self.assertIsNone(window.worker)
                self.assertEqual(window.result_root, root/'new_results')
                self.assertEqual(window.table_path, root/'new_table')
                parse_frequencies(','.join(map(str, window.frequency_plan)), target)
                self.assertFalse((root/'new_results').exists())
                from optimization.mom_search import SearchConfig
                dialog = TargetEditor(SearchConfig(target=target), window, preset_root=window.preset_root)
                dialog._save_file()
                self.assertEqual(len(list(self.target_root.glob('*.json'))), 1)
                self.assertFalse(hasattr(window, 'random_start'))
            finally:
                if dialog is not None:
                    dialog.close()
                window.close()

    def test_close_while_paused_keeps_best_and_marks_incomplete(self):
        import json
        from unittest.mock import patch
        from desktop.app import MainWindow
        from desktop.worker import SearchWorker
        from desktop.session import run_task, best_checkpoint
        from tests.test_desktop_session import tiny_setup

        def pause_on_initial(grid, frequencies, config, control, emit, **options):
            def observe(event):
                emit(event)
                if event['kind'] == 'snapshot':
                    control.pause()
            return run_task(grid, frequencies, config, control, observe, **options)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)

            def factory(path, frequencies, config, parent):
                return SearchWorker(path, frequencies, config, parent,
                                    geometry=g, table=table, output_root=root/'runs')

            window = MainWindow(g, initial_grid=grid, worker_factory=factory)
            try:
                window.show()
                window.genetic.setChecked(False)
                window._set_frequencies((.5, 8, 10, 20))
                with patch('desktop.worker.run_task', side_effect=pause_on_initial), patch('desktop.session.export_images'):
                    window.start.click()
                    self.wait_for(lambda: window.run_state == 'paused')
                    directory = window.run_directory
                    window.close()
                    self.wait_for(lambda: window.worker is None)
                self.assertFalse(window.isVisible())
                from desktop.run_storage import resolve_path
                directory = resolve_path(directory)
                self.assertTrue(best_checkpoint(directory).is_file())
                self.assertTrue(json.loads((directory/'summary.json').read_text(encoding='utf-8'))['incomplete'])
                window.open_finished_run(directory)
                self.assertIn('未完成运行', window.windowTitle())
            finally:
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
                window._set_frequencies((.5, 8, 10, 20))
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

    def initial_target_fixture(self, root, g, target):
        from dataclasses import asdict
        import numpy as np
        run = root/'source_run'
        best = run/'最优版图及S参数/best.npz'
        best.parent.mkdir(parents=True)
        mask = np.zeros((5, 5), int)
        mask[2, :2] = mask[2, 3:] = 1
        np.savez_compressed(best, mask=mask, scattering=np.zeros((2, 2, 2)),
                            summary=json.dumps(dict(geometry=g, config=dict(target=asdict(target)))))
        (run/'manifest.json').write_text(json.dumps(dict(config=dict(
            target=asdict(target), enhancement='genetic', evaluation_budget=9999, seed=999))), encoding='utf-8')
        return best

    def test_select_best_auto_imports_target_preserving_algorithm_and_manual_override(self):
        from dataclasses import replace
        from unittest.mock import patch
        from PySide6.QtWidgets import QDialog
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from desktop.session import parse_frequencies
        from optimization.filter_target import FilterTarget
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            target = FilterTarget('bandpass', (8, 9), ((.5, 6.8), (10.2, 20)), -17, -1.2, -25)
            best = self.initial_target_fixture(root, g, target)
            window = MainWindow(g, initial_grid=grid, output_root=root/'results', table=table)
            dialog = None
            try:
                window.method.setCurrentIndex(window.method.findData('anneal'))
                window.seed.setValue(77)
                window.budget.setValue(1234)
                window.restart_enabled.setChecked(True)
                window._set_frequencies((.5, 2.25, 8, 10, 20))
                window._set_initial_grid(best)
                self.assertEqual(window.target, target)
                self.assertEqual(window.settings.target, target)
                self.assertEqual(window.method.currentData(), 'anneal')
                self.assertEqual(window.seed.value(), 77)
                self.assertEqual(window.budget.value(), 1234)
                self.assertTrue(window.restart_enabled.isChecked())
                self.assertIn(2.25, parse_frequencies(','.join(map(str, window.frequency_plan)), target))
                self.assertIn('自动导入', window.location.text())
                self.assertIsNone(window.worker)
                self.assertFalse((root/'results').exists())
                changed = FilterTarget('highpass', (10, 20), ((.5, 8),))
                current = replace(window.settings, enhancement='anneal', seed=77,
                                  evaluation_budget=1234, restart_enabled=True)
                dialog = TargetEditor(current, window, preset_root=window.preset_root)
                dialog.set_target(changed)
                with patch('desktop.app.TargetEditor', return_value=dialog), patch.object(
                        dialog, 'exec', return_value=QDialog.DialogCode.Accepted):
                    window._edit_target()
                self.assertEqual(window.target, changed)
                self.assertEqual(window.method.currentData(), 'anneal')
                self.assertEqual(window.budget.value(), 1234)
                # Merely finishing edits on the same path does not undo a manual target.
                window._preview_initial()
                self.assertEqual(window.target, changed)
            finally:
                if dialog is not None:
                    dialog.close()
                window.close()

    def test_missing_target_warns_and_incompatible_lowpass_mode_is_disabled(self):
        from dataclasses import replace
        import numpy as np
        from desktop.app import MainWindow
        from optimization.filter_target import FilterTarget
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            target = FilterTarget('bandpass', (8, 9), ((.5, 6.8), (10.2, 20)))
            best = self.initial_target_fixture(root, g, target)
            window = MainWindow(g, initial_grid=grid, output_root=root/'results', table=table)
            try:
                window.settings = replace(window.settings, matching_focus=True)
                window._set_initial_grid(best)
                self.assertEqual(window.target, target)
                self.assertFalse(window.settings.matching_focus)
                self.assertFalse(window.settings.lowband_first)
                self.assertIn('关闭', window.location.text())
                missing = root/'missing_target.npz'
                np.savez(missing, mask=np.zeros((5, 5)), scattering=np.zeros((1, 2, 2)), summary='{}')
                window._set_initial_grid(missing)
                self.assertEqual(window.target, target)
                self.assertIn('未记录明确目标', window.location.text())
            finally:
                window.close()

    def test_start_after_pasting_best_path_runs_real_worker_with_inherited_target(self):
        from dataclasses import asdict
        from desktop.app import MainWindow
        from optimization.filter_target import FilterTarget
        from tests.test_desktop_session import tiny_setup
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            target = FilterTarget('bandpass', (8, 9), ((.5, 6.8), (10.2, 20)))
            best = self.initial_target_fixture(root, g, target)
            window = MainWindow(g, initial_grid=grid, output_root=root/'results', table=table)
            try:
                window.method.setCurrentIndex(window.method.findData('none'))
                window.genetic.setChecked(False)
                window.budget.setValue(1)
                window.seed.setValue(77)
                window.path.setText(str(best))
                window._start()  # No editingFinished signal or browse dialog first.
                self.wait_for(lambda: window.worker is None, timeout=20)
                self.assertEqual(window.target, target)
                manifest = json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
                from optimization.filter_target import target_from
                self.assertEqual(target_from(manifest['config']['target']), target)
                self.assertEqual(manifest['config']['enhancement'], 'none')
                self.assertEqual(manifest['config']['seed'], 77)
                self.assertEqual(manifest['config']['evaluation_budget'], 1)
            finally:
                window.close()
                self.wait_for(lambda: window.worker is None)
