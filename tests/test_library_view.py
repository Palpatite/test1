"""Saved best-only browser and user-provided Touchstone comparison."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop.archive import Record, band_extrema
from desktop.session import load_geometry
from optimization.filter_target import FilterTarget


class BandTests(unittest.TestCase):
    def test_separate_edges_and_missing_samples(self):
        spec = FilterTarget('bandpass', (7., 8.), ((.5, 6.), (9., 20.)))
        f = np.array([.5, 6., 6.9, 7., 8., 9., 10., 20.])
        db = np.array([[-3, -22], [-2, -17], [0, 0], [-17, -2], [-14, -1],
                       [-3, -18], [-4, -8], [-2, -23]])
        rows = {p.name: p for p in band_extrema(f, db, spec)}
        self.assertEqual(rows['通带 S11 最高'].frequency, 8.)
        self.assertEqual(rows['通带 S21 最低'].value, -2.)
        self.assertEqual(rows['低侧 S21 最高'].frequency, 6.)
        self.assertEqual(rows['高侧近端 S21 最高'].value, -18.)
        self.assertEqual(rows['10 GHz 起 S21 最高'].frequency, 10.)
        self.assertIsNone(next(p for p in band_extrema(f[:2], db[:2], spec)
                               if p.name == '通带 S11 最高').value)
        self.assertTrue(all(p.limit is None for p in band_extrema(f, db, None)))

    def test_multiband(self):
        spec = FilterTarget('multiband', (0., 2.), ((3., 6.), (9., 20.)),
                            passbands=((0., 2.), (7., 8.)))
        f = np.array([1., 4., 7.5, 12.])
        rows = band_extrema(f, np.zeros((4, 2)), spec)
        self.assertEqual([r.frequency for r in rows if r.name.endswith('S21 最低')
                          and r.limit is not None], [1., 7.5])


class LibraryViewTests(unittest.TestCase):
    def test_delete_only_confirmed_leaf_and_refresh(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from desktop.archive import discover, deletion_root
        from desktop.library import Library, QApplication, QMessageBox, QMenu
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root/'optimization_results'
            seed = base/'随机初始版图/连通/随机001'
            run = base/'2026-12-21/带通/DBS/run'
            seed.mkdir(parents=True)
            run.mkdir(parents=True)
            g = load_geometry()
            mask = np.ones((g['rows_y'], g['columns_x']), dtype=int)
            (seed/'grid.json').write_text(json.dumps(dict(geometry=g, grid=mask.tolist())), encoding='utf8')
            manifest = dict(geometry=g, config={}, initial_grid=str(seed/'grid.json'))
            (run/'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            np.savez(run/'best.npz', mask=mask, frequencies_ghz=[1., 2.], scattering=np.ones((2, 2, 2)),
                     metrics=json.dumps({}))
            def trash(path):
                Path(path).rename(root/Path(path).name)
                return True
            with (patch('desktop.library.discover', side_effect=lambda: discover(root)),
                  patch('desktop.library.deletion_root', side_effect=lambda r: deletion_root(r, root)),
                  patch('desktop.library.QFile.moveToTrash', side_effect=trash) as move,
                  patch('desktop.library.QMessageBox.warning') as warn,
                  patch('desktop.library.QMessageBox.question', return_value=QMessageBox.StandardButton.No) as ask):
                w = Library()
                try:
                    w.show()
                    app.processEvents()
                    tree = w.tree
                    w.record_menu(tree.visualItemRect(tree.currentItem().parent()).center())
                    self.assertFalse(tree.findChildren(QMenu))
                    w.record_menu(tree.visualItemRect(tree.currentItem()).center())
                    menu = tree.findChild(QMenu)
                    self.assertIn('删除本轮结果', menu.actions()[0].text())
                    menu.actions()[0].trigger()
                    menu.close()
                    ask.assert_called_once()
                    move.assert_not_called()
                    ask.return_value = QMessageBox.StandardButton.Yes
                    def delete_current():
                        from PySide6.QtTest import QTest
                        import time
                        w.delete_record(w.record)
                        deadline = time.monotonic()+10
                        while w.trash_worker and time.monotonic() < deadline:
                            QTest.qWait(15)
                        self.assertIsNone(w.trash_worker)
                    (run/'summary.json').write_text('{"completion_status":"running"}', encoding='utf8')
                    delete_current()
                    warn.assert_called_once()
                    move.assert_not_called()
                    (run/'summary.json').unlink()
                    delete_current()
                    self.assertFalse(run.exists())
                    self.assertEqual(w.record.directory, seed)
                    w.pin_current()
                    delete_current()
                    self.assertIsNone(w.pinned)
                    self.assertIsNone(w.record)
                    self.assertEqual(tree.topLevelItemCount(), 0)
                    self.assertEqual(move.call_count, 2)
                    warn.assert_called_once()
                finally:
                    w.close()
                    app.processEvents()


    def test_delete_retains_neighbor_expansion_and_substrate_filter(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from desktop.library import Library, QApplication
        app = QApplication.instance() or QApplication([])
        records = []
        with TemporaryDirectory() as tmp:
            for i in range(6):
                g = load_geometry()
                if i == 5:
                    g['substrate']['material'] = 'AlN'
                target = dict(pass_s11_max_db=-15 if i < 3 else -18)
                directory = Path(tmp)/str(i)
                records.append(Record(directory, directory/'best.npz', dict(config=dict(target=target), geometry=g),
                                      {}, f'2026-12-0{i+1}_12-00-00', str(i), '8GHz低通', 'DBS',
                                      '普通像素', '完成', None, True))
            with patch('desktop.library.discover', return_value=(records, [])) as discover:
                w = Library()
                try:
                    self.assertEqual(set(w.target_labels.values()),
                                     {'8GHz低通 · 通带S11≤-15dB', '8GHz低通 · 通带S11≤-18dB'})
                    w.substrate_filter.setCurrentText('AlN')
                    self.assertEqual(w.record.code, '5')
                    w.substrate_filter.setCurrentText('SiC')
                    self.assertEqual(len(w.leaves), 5)
                    w.tree.expandAll()
                    w.tree.setCurrentItem(w.leaves[records[1].directory])
                    w._remove_record(records[1])
                    self.assertEqual(w.record.code, '0')
                    self.assertTrue(all(node.isExpanded() for node in w.branches.values()))
                    self.assertEqual(w.substrate_filter.currentText(), 'SiC')
                    self.assertEqual(len(w.leaves), 4)
                    discover.assert_called_once()
                finally:
                    w.close()
                    app.processEvents()

    def test_random_grids_have_a_separate_branch_without_curves(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.archive import discover
        from desktop.library import Library
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)/'optimization_results_100um_51x50/随机初始版图/连通/随机001'
            directory.mkdir(parents=True)
            g = load_geometry(Path(__file__).resolve().parents[1]/'config/pixel_geometry_100um_51x50.json')
            data = dict(geometry=g, grid=np.ones((51, 50), dtype=int).tolist(),
                        target={'kind': 'bandpass'})
            (directory/'随机001.json').write_text(json.dumps(data), encoding='utf-8')
            records, errors = discover(Path(tmp))
            self.assertFalse(errors)
            with patch('desktop.library.discover', return_value=(records, errors)):
                window = Library()
            try:
                window.status.setCurrentText('随机版图')
                app.processEvents()
                root = window.tree.topLevelItem(0)
                self.assertIn('未指定目标', root.text(0))
                self.assertIn('随机版图', root.child(0).text(0))
                self.assertIn('51×50 · 100 μm', root.child(0).child(0).text(0))
                self.assertEqual(window.current[1].mask.shape, (51, 50))
                self.assertFalse(window.curves)
                self.assertTrue(window.plot.isHidden())
                for automatic in (False, True):
                    if automatic:
                        window.auto_search.click()
                    window.launch.click()
                    child = window.windows[-1]
                    self.assertEqual(child.automatic, automatic)
                    self.assertEqual(child.method.isHidden(), automatic)
                    if not automatic:
                        methods = {child.method.itemData(i) for i in range(child.method.count())}
                        self.assertTrue({'none', 'tabu', 'anneal', 'genetic'} <= methods)
                    child.close()
            finally:
                window.close()

    def test_hover_uses_real_points_and_limits_follow_target(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtWidgets import QApplication
        from desktop.plots import LibraryPlot
        app = QApplication.instance() or QApplication([])
        plot = LibraryPlot()
        try:
            plot.resize(900, 370)
            plot.show()
            values = np.array([[-4., -21.], [-16., -1.2], [-3., -18.]])
            plot.set_curves([('脚本', None, np.array([1., 7., 20.]), values, '#1468b4'),
                             ('ADS', None, np.array([2., 7.5, 16.]), values-1., '#ad327b')])
            target = FilterTarget('bandpass', (7., 8.), ((.5, 6.), (9., 20.)), -16., -2., -22.)
            plot.set_reference('脚本', target)
            app.processEvents()
            limits = [(tuple(item.xData), tuple(item.yData)) for item in plot.target_items
                      if hasattr(item, 'xData')]
            self.assertEqual(limits, [((7., 8.), (-16., -16.)), ((7., 8.), (-2., -2.)),
                                      ((.5, 6.), (-22., -22.)), ((9., 20.), (-22., -22.))])
            self.assertEqual(len(plot.listDataItems()), 4)
            self.assertEqual(len(plot.readout(19)), 1)
            point = plot.getViewBox().mapViewToScene(QPointF(7.2, -10.))
            plot.scene().sigMouseMoved.emit(point)
            self.assertTrue(plot.tip.isVisible())
            self.assertTrue(plot.dots.isVisible())
            self.assertEqual(plot.guide.value(), 7.)
            text = plot.tip.textItem.toPlainText()
            self.assertIn('7 GHz', text)
            self.assertIn('7.5 GHz', text)
            self.assertIn('S11 -16.00 dB', text)
            self.assertIn('S21 -2.20 dB', text)
            plot.set_reference('ADS', target)
            self.assertFalse(plot.tip.isVisible())
            plot.scene().sigMouseMoved.emit(point)
            self.assertEqual(plot.guide.value(), 7.5)
            app.sendEvent(plot.viewport(), QEvent(QEvent.Type.Leave))
            for item in (plot.tip, plot.guide, plot.dots):
                self.assertFalse(item.isVisible())
            plot.set_reference('对照', FilterTarget())
            self.assertEqual(len(plot.target_items), 6)
            plot.set_reference(None, None)
            self.assertFalse(plot.target_items)
        finally:
            plot.close()
            app.processEvents()

    def test_run_selection_and_ads_scope(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from desktop.library import QApplication, Library
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g = load_geometry()
            records = []
            for i, limit in enumerate((-15., -18., -15., -15.)):
                if i == 3:
                    g = dict(g, pixel_size=.08)
                directory = root/str(i)
                directory.mkdir()
                path = directory/'best.npz'
                np.savez(path, mask=np.ones((g['rows_y'], g['columns_x'])),
                         scattering=np.ones((4, 2, 2)), frequencies_ghz=[.5, 8., 10., 20.])
                manifest = dict(geometry=g, config=dict(target=dict(pass_s11_max_db=limit)))
                records.append(Record(directory, path, manifest, {}, f'2026-12-0{i+1}_12-00-00', str(i),
                                      '8GHz低通', '测试', '普通像素', '完成', None, True))
            records[2].origin = records[1].checkpoint
            with patch('desktop.library.discover', return_value=(records, [])):
                w = Library()
            try:
                self.assertEqual(w.tree.topLevelItemCount(), 2)
                w.target_filter.setCurrentIndex(1)
                self.assertEqual(w.tree.topLevelItemCount(), 1)
                group = w.tree.topLevelItem(0)
                self.assertEqual(group.childCount(), 2)
                self.assertIn('80 μm', group.child(1).text(0))
                branch = group.child(0)
                self.assertEqual(branch.childCount(), 2)
                self.assertIn('2026-12-03', branch.child(0).text(0))
                self.assertIn('2026-12-01', branch.child(1).text(0))
                self.assertTrue(branch.isExpanded())
                self.assertEqual(w.current[1].path, records[2].checkpoint)
                with patch('desktop.library.QDesktopServices.openUrl', return_value=True) as opened:
                    w.tree.itemDoubleClicked.emit(branch, 0)
                    opened.assert_not_called()
                    w.tree.itemDoubleClicked.emit(branch.child(0), 0)
                    self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), records[2].directory)
                path = root/'test.s2p'
                path.write_text('# GHz S DB R 50\n1 -18 0 -1 0 -1 0 -18 0\n12 -1 0 -24 0 -24 0 -1 0\n')
                w.attach_ads(path)
                self.assertEqual(len(w.plot.listDataItems()), 4)
                np.testing.assert_equal(w.curves[1][2], [1., 12.])
                w.metric_source.setCurrentText('ADS')
                self.assertEqual(w.metrics.item(0, 1).text(), '-18.00')
                self.assertEqual(w.metrics.item(1, 2).text(), '1')
                w.tree.setCurrentItem(branch.child(1))
                self.assertFalse(w.ads.isChecked())
                self.assertEqual(len(w.curves), 1)
                w.tree.setCurrentItem(branch.child(0))
                self.assertTrue(w.ads.isChecked())
                w.ads.click()
                self.assertEqual(len(w.plot.listDataItems()), 2)
                self.assertEqual(w.metric_source.currentText(), '脚本')
                w.go_parent()
                self.assertEqual(w.record.directory, records[1].directory)
                self.assertEqual(w.plot.target.pass_s11_max_db, -18.)
                self.assertTrue(w.tree.currentItem().parent().isExpanded())
                self.assertTrue(w.tree.currentItem().parent().parent().isExpanded())
                w.search.setText('no result')
                self.assertEqual(w.tree.topLevelItemCount(), 0)
                self.assertFalse(w.folder.isEnabled())
                self.assertEqual(w.metrics.rowCount(), 0)
                self.assertFalse(w.plot.target_items)
            finally:
                w.close()
                app.processEvents()
