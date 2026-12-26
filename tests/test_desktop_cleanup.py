"""All geometry entries share compact controls and target-only import behavior."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from geometry.pixel_design import ROOT, load_geometry
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig


class DesktopCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_four_profiles_idle_controls_and_browse_destinations(self):
        from desktop.app import MainWindow
        from desktop.target_editor import TargetEditor
        from desktop.presets import PRESET_ROOT
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('pixel_geometry.json', 'pixel_geometry_31x30.json',
                         'pixel_geometry_41x40.json', 'pixel_geometry_100um_25x25.json'):
                g = load_geometry(ROOT/'config'/name)
                path = root/(name+'.seed.json')
                path.write_text(json.dumps(dict(geometry=g, grid=[[1]*g['columns_x'] for _ in range(g['rows_y'])])))
                results = root/(name+'.results')
                window = MainWindow(g, initial_grid=path, output_root=results)
                try:
                    window.show()
                    self.app.processEvents()
                    self.assertIn('全波逆向', window.windowTitle())
                    layout = window.centralWidget().layout()
                    self.assertEqual(layout.itemAt(0).layout().itemAt(0).widget().text(), '全波逆向')
                    row = (window.path, window.browse, window.target_button, window.result_button)
                    self.assertLessEqual(max(b.geometry().center().y() for b in row)
                                         - min(b.geometry().center().y() for b in row), 1)
                    for left, right in zip(row, row[1:]):
                        self.assertLess(left.geometry().right(), right.x())
                    self.assertEqual(window.path.toolTip(), str(path))
                    self.assertTrue(window.path.compact_name().endswith(path.name))
                    self.assertLess(window.scoring.x(), window.regional.x())
                    self.assertLess(window.scoring.x(), window.genetic.x())
                    widths = (window.method.width(), window.seed.width())
                    path_width = window.path.width()
                    window.resize(window.width()+320, window.height())
                    self.app.processEvents()
                    self.assertEqual(window.path.width(), path_width)
                    self.assertLessEqual(path_width, 425)
                    self.assertLessEqual(window.browse.width(), 100)
                    self.assertEqual(widths, (window.method.width(), window.seed.width()))
                    self.assertLessEqual(window.method.width(), window.method.sizeHint().width()+2)
                    self.assertGreaterEqual(window.seed.width(), 78)
                    for box, digits in ((window.budget, 4), (window.genetic_patience, 3),
                                        (window.restart_patience, 3)):
                        for value in (1, 10**digits - 1, box.maximum()):
                            box.setValue(value)
                            self.app.processEvents()
                            editor = box.lineEdit()
                            text = '8' * max(digits, len(str(value))) + box.suffix()
                            self.assertGreaterEqual(editor.width(), editor.fontMetrics().horizontalAdvance(text) + 4)
                    board = window.boards[2].viewport()
                    self.assertLess(board.mapToGlobal(board.rect().topRight()).x(),
                                    window.history.mapToGlobal(window.history.rect().topLeft()).x())
                    self.assertEqual([window.history.headerItem().text(i) for i in range(3)],
                                     ['接受步', '试算', '总分'])
                    window.seed.setValue(window.seed.maximum())
                    self.assertGreater(window.seed.width(), widths[1])
                    self.assertGreater(window.seed.width(), window.seed.fontMetrics().horizontalAdvance(window.seed.text()))
                    self.assertIsNone(window.worker)
                    for retired in ('quick', 'fine', 'refine', 'random_start', 'generate_start',
                                    'distributed', 'show_best', 'show_previous', '_browse_external',
                                    'defaults', 'frequencies', 'corner_seed', 'lc_seed', 'target_label',
                                    'initial_response', 'response_status', 'source_label'):
                        self.assertFalse(hasattr(window, retired), retired)
                    self.assertEqual(window.preset_root, PRESET_ROOT)
                    with patch('desktop.app.QFileDialog.getOpenFileName', return_value=('', '')) as browse:
                        window._browse()
                        self.assertEqual(browse.call_args.args[2], str(results))
                    dialog = TargetEditor(window.settings, window, preset_root=window.preset_root)
                    try:
                        with patch('desktop.target_editor.QFileDialog.getOpenFileName', return_value=('', '')) as browse:
                            dialog._import_file()
                            self.assertEqual(browse.call_args.args[2], str(PRESET_ROOT))
                    finally:
                        dialog.close()
                finally:
                    window.close()

    def test_startup_uses_recent_saved_best_and_respects_explicit_layout(self):
        from dataclasses import asdict
        import numpy as np
        from desktop.app import MainWindow
        from desktop.result_files import BEST
        from desktop.session import recent_best_checkpoints
        from geometry.pixel_design import baseline_directory

        g = load_geometry()
        baseline = baseline_directory(g)/'grid.json'
        goal = FilterTarget('bandpass', (7, 8), ((.5, 6), (9, 20)))
        mask = np.array(json.loads(baseline.read_text(encoding='utf-8'))['grid'])
        mask[g['rows_y']//2 + 1, 3] = 1
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'runs'

            def saved_run(hour, status, suffix='', **changes):
                directory = Path(str(root) + suffix)/f'2026-12-14_{hour:02d}-00-00'/'目标'/'算法'/'起点'
                (directory/BEST).mkdir(parents=True)
                manifest = dict(geometry=g, started_at=f'2026-12-14T{hour:02d}:00:00+08:00',
                                config=dict(target=asdict(goal), evaluation_budget=73))
                summary = dict(completion_status=status, best_available=True, **changes)
                (directory/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                (directory/'summary.json').write_text(json.dumps(summary), encoding='utf-8')
                path = directory/BEST/'best.npz'
                np.savez(path, mask=mask)
                return path

            first = saved_run(8, 'completed')
            latest = saved_run(9, 'interrupted', stop_reason='user_stop')
            saved_run(10, 'running')
            saved_run(11, 'completed', discarded=True)
            saved_run(12, 'error')
            saved_run(13, 'completed').unlink()
            other = saved_run(14, 'completed', '_BV')
            self.assertEqual(list(recent_best_checkpoints(root, g)), [other, latest, first])
            np.savez(other, mask=np.zeros((2, 2)))
            window = MainWindow(g, output_root=root)
            try:
                self.assertEqual(Path(window.path.text()), latest)
                np.testing.assert_array_equal(window.preview_mask, mask)
                self.assertEqual(window.target, goal)
                self.assertEqual(window.budget.value(), SearchConfig.evaluation_budget)
                self.assertEqual(window.run_state, 'idle')
                self.assertIsNone(window.worker)
                self.assertIsNone(window.run_directory)
            finally:
                window.close()
            for explicit, folder in ((baseline, root), (None, Path(tmp)/'empty')):
                window = MainWindow(g, initial_grid=explicit, output_root=folder)
                try:
                    self.assertEqual(Path(window.path.text()), baseline)
                finally:
                    window.close()

    def test_average_uses_all_evaluations_and_resets_with_input(self):
        from desktop.app import MainWindow
        window = MainWindow()
        try:
            self.assertIn('平均&nbsp;<b>—', window.counts.text())
            window.started = 10.
            with patch('desktop.app.monotonic', return_value=15.):
                window._counts(dict(evaluations=20, accepted_moves=2, topology_rejections=4))
            self.assertIn('0.250&nbsp;s/版', window.counts.text())
            window.final_elapsed = 10.
            window._tick()
            self.assertIn('0.500&nbsp;s/版', window.counts.text())
            window._set_initial_grid(Path(window.path.text()))
            self.assertIn('平均&nbsp;<b>—', window.counts.text())
        finally:
            window.close()

    def test_compact_path_keeps_original_for_editing_and_solving(self):
        from desktop.app import LayoutPathEdit
        path = Path('runs')/'2026-12-14_16-03-39'/'带通'/'算法'/'起始版图'/'最优版图及S参数'/'best.npz'
        edit = LayoutPathEdit(path)
        try:
            self.assertIn('2026-12-14_16-03-39', edit.compact_name())
            self.assertIn('最优版图及S参数', edit.compact_name())
            self.assertTrue(edit.compact_name().endswith('best.npz'))
            self.assertLess(len(edit.compact_name()), len(edit.text()))
            self.assertEqual(edit.text(), str(path))
            edit.selectAll()
            self.assertEqual(edit.selectedText(), str(path))
            edit.setText('grid.json')
            self.assertEqual(edit.toolTip(), 'grid.json')
            self.assertEqual(edit.compact_name(), 'grid.json')
        finally:
            edit.close()

    def test_layout_algorithm_limits_and_target_editor(self):
        from desktop.model_selection import STRUCTURES, structure_for
        from desktop.target_editor import TargetEditor
        from simulation.branch_trial_41x40 import TARGET
        with self.assertRaisesRegex(ValueError,'尚不支持'):
            structure_for({'kind':'unregistered'})
        for kind,joint,restricted in (('four_corner_41x40_v1',False,True),
                                     ('four_corner_41x40_v1',True,True),
                                     ('hybrid_4ghz_41x40_v1',True,True),
                                     ('hybrid_4ghz_41x40_v1',False,False)):
            with self.subTest(kind=kind,joint=joint):
                structure=STRUCTURES[kind]
                cfg=SearchConfig(target=TARGET,dc_path_policy='connected',tune_lc=joint,
                                 enhancement='anneal',genetic_on_stall=not restricted)
                dialog=TargetEditor(cfg,structure=structure,connected=True)
                try:
                    self.assertFalse(dialog.kind.isEnabled())
                    self.assertFalse(dialog.import_preset.isEnabled())
                    self.assertFalse(dialog.sampling.isEnabled())
                    self.assertFalse(dialog.external_seeds.isEnabled())
                    self.assertEqual(dialog.connection.isEnabled(),not structure.connected_only)
                    self.assertFalse(dialog.connection.model().item(dialog.connection.findData('disconnected')).isEnabled())
                    self.assertEqual(dialog.selection.isEnabled(),not restricted)
                    self.assertEqual(dialog.restarts.isEnabled(),not restricted)
                    self.assertEqual(dialog.params['genetic_population'].isEnabled(),not restricted)
                    self.assertFalse(dialog.params['tabu_tenure'].isEnabled())
                    self.assertTrue(dialog.params['temperature'].isEnabled())
                    self.assertEqual(dialog.target(),TARGET)
                finally:
                    dialog.close()

    def test_automatic_structure_selection_and_reversible_controls(self):
        from desktop.app import MainWindow
        from desktop.model_selection import LOCAL_METHODS
        from geometry.pixel_design import baseline_directory
        from simulation.corner_bank import SEED as corner
        from simulation.hybrid_search_model import SEED as pair
        if not (corner.is_file() and pair.is_file()):
            self.skipTest('needs local verified resonator layouts')
        g=load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        w=MainWindow(g, initial_grid=baseline_directory(g)/'grid.json')
        def methods():
            return {w.method.itemData(i) for i in range(w.method.count())
                    if w.method.model().item(i).isEnabled()}
        try:
            all_methods=methods()
            w.method.setCurrentIndex(w.method.findData('nsga2'))
            w.budget.setValue(321)
            with patch('desktop.app.QFileDialog.getOpenFileName',return_value=(str(corner),'')):
                w.browse.click()
            self.assertEqual(w.structure.label,'四角分频')
            self.assertTrue(w.result_root.name.endswith('_LC4'))
            self.assertEqual(len(w._search_frequencies()),47)
            self.assertEqual(methods(),set(LOCAL_METHODS))
            self.assertEqual(w.method.currentData(),'tabu')
            self.assertTrue(w.tune_lc.isChecked())
            self.assertFalse(w.genetic.isChecked())
            self.assertFalse(w.genetic.isEnabled())
            self.assertFalse(w.connection.isEnabled())
            self.assertFalse(w.restart_enabled.isEnabled())
            w.tune_lc.setChecked(False)
            self.assertEqual(methods(),set(LOCAL_METHODS))
            w.method.setCurrentIndex(w.method.findData('anneal'))
            w.path.setText(str(pair))
            w.path.editingFinished.emit()
            self.assertEqual(w.structure.label,'双支路')
            self.assertEqual(w.method.currentData(),'anneal')
            self.assertEqual(methods(),set(LOCAL_METHODS))
            self.assertEqual(len(w._search_frequencies()),32)
            self.assertTrue(w.connection.isEnabled())
            w.tune_lc.setChecked(False)
            self.assertIn('dbs_multiscale', all_methods)
            self.assertEqual(methods(), all_methods - {'dbs_multiscale'})
            self.assertTrue(w.restart_enabled.isEnabled())
            w._set_initial_grid(baseline_directory(g)/'grid.json')
            self.assertEqual(w.structure.label,'普通像素')
            self.assertEqual(methods(), all_methods)
            self.assertEqual(w.method.currentData(),'nsga2')
            self.assertEqual(w.budget.value(),321)
            self.assertEqual(w.result_root,w.plain_result_root)
            self.assertTrue(w.tune_lc.isHidden())
            self.assertIsNone(w.worker)
        finally:
            w.close()

    def test_import_goal_keeps_search_and_exploration_allowances(self):
        from desktop.target_editor import TargetEditor
        from desktop.presets import save_preset
        target = FilterTarget('bandpass', (7, 8), ((.5, 6), (9, 20)))
        config = SearchConfig(target=target, scoring_mode='lower_stop_s21', bounded_exploration=True,
                              explore_pass_s21_db=.42, explore_pass_s11_db=1.23,
                              explore_upper_stop_db=.67, seed=77, evaluation_budget=321)
        with TemporaryDirectory() as temp:
            other = replace(target, pass_s11_max_db=-18)
            path = save_preset(other, temp)
            dialog = TargetEditor(config)
            try:
                dialog.import_file(path)
                self.assertEqual(dialog.config(config), replace(config, target=other))
                self.assertTrue(dialog.bounded.isChecked())
                self.assertEqual(dialog.params['explore_pass_s21_db'].value(), .42)
            finally:
                dialog.close()
