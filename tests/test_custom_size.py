"""Isolated desktop custom grids, table preparation and result discovery."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from desktop.app import MainWindow
from desktop.archive import discover
from desktop.custom_size import CustomSizeDialog, prepare_table, table_bytes
from desktop.profiles import active_geometries, custom_geometry, save_custom
from desktop.random_start import RandomStartDialog
from desktop.session import RunControl
from geometry.pixel_design import load_geometry, geometry_tag
from optimization.filter_target import FilterTarget
from simulation.mom_global_pngf import Store, table_directory


class CustomSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root/'optimization_results'
        for key, value in [('desktop.profiles.CUSTOM_DIR', self.root/'config/custom'),
                           ('simulation.mom_global_pngf.ROOT', self.root),
                           ('geometry.pixel_design.ROOT', self.root)]:
            self.enterContext(patch(key, value))

    def test_dimensions_and_registration(self):
        self.assertEqual(custom_geometry('SiC', 51, 50, 50), load_geometry())
        dialog = CustomSizeDialog(load_geometry())
        dialog.rows.setValue(1000)
        self.assertFalse(dialog.ok.isEnabled())
        dialog.rows.setValue(8)
        dialog.cols.setValue(6)
        dialog.pitch.setValue(75)
        self.assertTrue(dialog.ok.isEnabled())
        self.assertIn('0.45 × 0.6', dialog.dimensions.text())
        dialog.accept()
        g = dialog.profile
        self.assertIn(g, active_geometries())
        self.assertEqual(g['feed']['width_nominal'], .075)
        self.assertNotEqual(geometry_tag(g), geometry_tag(custom_geometry('2026.12.17_SiC', 8, 6, 75)))
        picker = RandomStartDialog([], geometry=g)
        self.assertEqual(picker.size_choice.currentData(), g)
        self.assertIsNone(picker.bv.currentData())
        picker.close()

    def test_custom_button_and_preview_without_run(self):
        w = MainWindow(output_root=self.results, random_start=True)
        self.addCleanup(w.close)

        def apply():
            dialog = self.app.activeModalWidget()
            dialog.rows.setValue(8)
            dialog.cols.setValue(8)
            dialog.pitch.setValue(75)
            dialog.ok.click()

        QTimer.singleShot(0, apply)
        w.custom_size.click()
        self.assertEqual(w.shape, (8, 8))
        self.assertIsNone(w.worker)
        w.method.setCurrentIndex(w.method.findData('tabu'))
        self.assertTrue(w.initial_connected, w.state.text())
        with patch('desktop.app.QMessageBox.warning') as warning:
            w._compute_preview()
            self.assertTrue(w.preview_worker.wait(60000))
            self.app.processEvents()
            warning.assert_not_called()
        self.assertIsNotNone(w.preview_response)
        self.assertFalse(self.results.exists())

    def test_even_bandpass_and_cancel(self):
        g = custom_geometry('2026.12.17_SiC', 6, 6, 100)
        save_custom(g)
        target = FilterTarget('bandpass', (2, 3), ((.5, 1.5), (3.5, 20)))
        w = MainWindow(g, output_root=self.results, target=target)
        self.addCleanup(w.close)
        self.assertIs(w.initial_connected, False)
        table = table_directory(g)
        control = RunControl()
        control.stop(save=False)
        prepare_table(g, table, lambda _: None, lambda: control.stop_requested)
        self.assertFalse(table.exists())
        prepare_table(g, table, lambda _: None, lambda: False)
        self.assertEqual(table_bytes(g), Store(table, g).manifest['table_bytes'])
        with self.assertRaises(ValueError):
            prepare_table(custom_geometry('SiC', 6, 6, 100), table, lambda _: None, lambda: False)

    def test_manual_start_builds_verifies_and_archives(self):
        g = custom_geometry('SiC', 7, 6, 60)
        save_custom(g)
        w = MainWindow(output_root=self.results, random_start=True)
        self.addCleanup(w.close)
        w.method.setCurrentIndex(w.method.findData('dbs'))
        w.size_box.setCurrentIndex(w.size_box.findText('7×6 · 60 μm'))
        self.assertEqual(w.geometry, g)
        self.assertTrue(w.initial_connected, w.state.text())
        self.assertIsNone(w.worker)
        table = table_directory(g)
        self.assertFalse(table.exists())
        w.dbs_cap.setValue(2)
        w.start.click()
        self.assertIsNotNone(w.worker, w.state.text())
        self.assertTrue(w.worker.wait(60000))
        self.app.processEvents()
        self.assertEqual(w.run_state, 'finished', w.state.text())
        check = json.loads((table/'validation.json').read_text())
        store = Store(table, g)
        self.assertEqual(check['identity'], store.manifest['identity'])
        self.assertEqual(table_bytes(g), store.manifest['table_bytes'])
        del store
        with patch('desktop.custom_size.build', side_effect=AssertionError):
            prepare_table(g, table, lambda _: None, lambda: False)
        records, errors = discover(self.root)
        self.assertFalse(errors)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].compatible)
        self.assertEqual(records[0].geometry, g)
