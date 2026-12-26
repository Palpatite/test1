"""Independent geometry, cache/output isolation, seeds and GUI worker routing."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from geometry.pixel_design import ROOT, load_geometry, geometry_tag, baseline_directory, export, initial_grid
from geometry.mom_layout import build_layout, pad_port_points_mm
from desktop.result_files import results_directory
from desktop.session import run_task, RunControl, load_mask
from simulation.mom_global_pngf import table_directory, build
from optimization.mom_search import SearchConfig
from optimization.pixel_topology import PixelTopology
from optimization.random_seed import make_independent_seed
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS


class ExperimentProfileTests(unittest.TestCase):
    def test_restored_31x30_has_independent_routing_and_original_physics(self):
        g = load_geometry(ROOT/'config/pixel_geometry_31x30.json')
        old = load_geometry()
        self.assertEqual((g['rows_y'], g['columns_x']), (31, 30))
        self.assertEqual(g['pixel_size'], .05)
        for key in ('substrate', 'metal_layer', 'feed'):
            self.assertEqual(g[key], old[key])
        self.assertEqual(geometry_tag(g), '50um_31x30')
        self.assertEqual(results_directory(g), ROOT/'optimization_results_31x30')
        self.assertEqual(table_directory(g), ROOT/'output/mom_global_pngf_v2_pad_center_50um_31x30')
        np.testing.assert_allclose(pad_port_points_mm(g), [[6.15, 0], [7.85, 0]])
        r = g['optimization_region']
        np.testing.assert_allclose([r['x_max']-r['x_min'], r['y_max']-r['y_min']], [1.5, 1.55])
        mask = np.asarray(initial_grid(g))
        self.assertEqual(mask.shape, (31, 30))
        self.assertEqual(np.flatnonzero(mask[:, 0]).tolist(), [15])
        self.assertTrue(PixelTopology.from_layout(build_layout(g)).validate(mask).connected)
        other = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        self.assertNotEqual(table_directory(g), table_directory(other))
        self.assertNotEqual(results_directory(g), results_directory(other))

    def test_100um_25x25_geometry_ports_and_paths_are_independent(self):
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        old = load_geometry()
        self.assertEqual((g['rows_y'], g['columns_x']), (25, 25))
        self.assertEqual(g['pixel_size'], .1)
        self.assertEqual(g['substrate'], old['substrate'])
        self.assertEqual(g['metal_layer'], old['metal_layer'])
        self.assertEqual(g['feed']['pad_size'], .1)
        self.assertEqual((g['feed']['length'], g['feed']['width_nominal']), (0, .1))
        np.testing.assert_allclose(pad_port_points_mm(g), [[5.7, 0], [8.3, 0]])
        self.assertEqual(geometry_tag(g), '100um_25x25_direct_pad')
        self.assertEqual(results_directory(g), ROOT/'optimization_results_100um_25x25')
        self.assertNotEqual(table_directory(g), table_directory(old))
        r = g['optimization_region']
        np.testing.assert_allclose([r['x_max']-r['x_min'], r['y_max']-r['y_min']], [2.5, 2.5])
        for subdivision in (1, 2):
            layout = build_layout(g, subdivision)
            topo = PixelTopology.from_layout(layout)
            self.assertEqual(set(topo.left), {12*25})
            self.assertEqual(set(topo.right), {12*25+24})

    def test_direct_pads_have_no_degenerate_panels_and_old_cache_stays_separate(self):
        from copy import deepcopy
        from simulation.mom_comparison import drawing_rectangles
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        legacy = deepcopy(g)
        legacy['feed']['length'] = .1
        self.assertNotEqual(table_directory(g), table_directory(legacy))
        self.assertNotEqual(baseline_directory(g), baseline_directory(legacy))
        self.assertEqual(results_directory(g), results_directory(legacy))
        for subdivision in (1, 2, 3):
            layout = build_layout(g, subdivision)
            rects = layout.rectangles_m
            self.assertTrue(np.all(rects[:, 1] > rects[:, 0]))
            self.assertTrue(np.all(rects[:, 3] > rects[:, 2]))
            self.assertEqual(len(rects), (25*25+2)*subdivision**2)
            for side, pixels in enumerate(({12*25}, {12*25+24})):
                topo = PixelTopology.from_layout(layout)
                self.assertEqual(set((topo.left, topo.right)[side]), pixels)
                self.assertTrue(len(layout.port_nodes[side]))
        fixed = [r for r in drawing_rectangles(g, np.asarray(initial_grid(g))) if r[0] != 'pixels']
        self.assertEqual([r[0] for r in fixed], ['pad', 'pad'])
        self.assertAlmostEqual(fixed[0][2], g['optimization_region']['x_min'])
        self.assertAlmostEqual(fixed[1][1], g['optimization_region']['x_max'])

    def test_100um_reference_is_centred_and_seeds_obey_topology(self):
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        mask = np.asarray(initial_grid(g))
        np.testing.assert_array_equal(mask, mask[::-1])
        self.assertEqual(np.flatnonzero(mask[:, 0]).tolist(), [12])
        layout = build_layout(g)
        self.assertTrue(PixelTopology.from_layout(layout).inspect(mask).valid)
        for connected in (True, False):
            seed, topo, *_ = make_independent_seed(layout, 2026112801, require_connected=connected)
            self.assertEqual(seed.shape, (25, 25))
            self.assertTrue(topo.valid)
            self.assertEqual(topo.connected, connected)
        # The existing odd-row references must not change.
        self.assertEqual(np.asarray(initial_grid(load_geometry())).sum(), 50)

    def test_100um_entry_rejects_old_dimensions_and_same_shape_wrong_pitch(self):
        import copy
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            old = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
            export(old, initial_grid(old), path)
            with self.assertRaisesRegex(ValueError, '25.*25'):
                load_mask(path/'grid.json', (25, 25), g)
            wrong = copy.deepcopy(g)
            wrong['pixel_size'] = .05
            wrong['optimization_region'] = dict(x_min=0, x_max=1.25, y_min=-.625, y_max=.625)
            export(wrong, initial_grid(wrong), path)
            with self.assertRaisesRegex(ValueError, '50.*100'):
                load_mask(path/'grid.json', (25, 25), g)

    def test_41x40_geometry_physics_and_paths_do_not_replace_original(self):
        old = load_geometry()
        new = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        self.assertEqual((old['rows_y'], old['columns_x']), (51, 50))
        self.assertEqual((new['rows_y'], new['columns_x']), (41, 40))
        self.assertEqual(new['pixel_size'], .05)
        for key in ('substrate', 'metal_layer', 'feed'):
            self.assertEqual(new[key], old[key])
        np.testing.assert_allclose(pad_port_points_mm(new), [[5.9, 0], [8.1, 0]])
        self.assertEqual(results_directory(new), ROOT/'optimization_results_41x40')
        self.assertEqual(results_directory(old), ROOT/'optimization_results')
        self.assertNotEqual(table_directory(old), table_directory(new))
        self.assertNotEqual(baseline_directory(old), baseline_directory(new))
        self.assertEqual(geometry_tag(old), '50um')
        self.assertEqual(geometry_tag(new), '50um_41x40')

    def test_old_masks_are_rejected_and_new_topology_seeds_keep_islands(self):
        g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        layout = build_layout(g)
        for connected in (True, False):
            mask, topo, attempt, drawn = make_independent_seed(layout, 2026112801,
                                                              require_connected=connected)
            self.assertEqual(mask.shape, (41, 40))
            self.assertTrue(topo.valid)
            self.assertEqual(topo.connected, connected)
            self.assertGreaterEqual(int(mask.sum()), drawn)
            self.assertGreater(topo.floating_islands, 0)
        with TemporaryDirectory() as tmp:
            export(load_geometry(), initial_grid(load_geometry()), Path(tmp))
            with self.assertRaisesRegex(ValueError, '41.*40'):
                load_mask(Path(tmp)/'grid.json', (41, 40), g)
            legacy = dict(g, rows_y=31, columns_x=30)
            legacy['optimization_region'] = dict(x_min=6.25, x_max=7.75, y_min=-.775, y_max=.775)
            export(legacy, initial_grid(legacy), Path(tmp))
            with self.assertRaisesRegex(ValueError, '41.*40'):
                load_mask(Path(tmp)/'grid.json', (41, 40), g)

    def test_worker_defaults_route_geometry_to_its_own_root_and_table(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, _, grid = tiny_setup(root)
            g['experiment_id'] = '41x40'
            table = root/'profile_table'
            build(table, g)
            export(g, initial_grid(g), grid.parent)
            with patch('desktop.result_files.ROOT', root), patch('desktop.session.table_directory', return_value=table) as route, patch('desktop.session.export_images'):
                directory, result = run_task(grid, FREQS, SearchConfig(evaluation_budget=2),
                                              RunControl(), lambda _: None, geometry=g,
                                              cells=((1, 1), (3, 3)))
            route.assert_called_once_with(g)
            self.assertTrue(directory.is_relative_to(root/'optimization_results_41x40'))
            self.assertFalse((root/'optimization_results').exists())
            self.assertLessEqual(result['evaluations'], 2)

    def test_experiment_identifier_cannot_escape_root(self):
        g = load_geometry()
        g['experiment_id'] = '../other'
        with self.assertRaises(ValueError):
            results_directory(g)

    def test_preparation_writes_validation_data_but_no_optimizer_run(self):
        import csv
        import json
        from desktop.prepare_experiment import prepare
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, _, _ = tiny_setup(root)
            g['experiment_id'] = 'isolated_test'
            cfg = root/'geometry.json'
            cfg.write_text(json.dumps(g), encoding='utf-8')
            with patch('desktop.prepare_experiment.results_directory', return_value=root/'results'), patch(
                    'desktop.prepare_experiment.baseline_directory', return_value=root/'baseline'), patch(
                    'desktop.prepare_experiment.table_directory', return_value=root/'profile_table'):
                report = prepare(cfg, seeds=(2026112801,))
            self.assertFalse(report['optimization_started'])
            self.assertEqual(len(report['seeds']), 2)
            self.assertEqual(len(report['checks']), 2)
            with np.load(root/'results'/'模型准备与验证'/'samples.npz') as data:
                np.testing.assert_allclose(data['scattering'], data['direct_scattering'], atol=1e-8, rtol=0)
            with (root/'results'/'模型准备与验证'/'samples.csv').open(encoding='utf-8-sig') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)
            self.assertFalse(list((root/'results').rglob('best.npz')))

    def test_2026_12_17_sic_profiles_routing_ui_and_isolated_startup(self):
        import json
        import os
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from desktop.profiles import active_geometries, active_substrates
        from desktop.random_start import RandomStartDialog
        from desktop.run_storage import archive_root

        self.assertEqual(active_substrates(), ('SiC', '2026.12.17_SiC'))
        new_profiles = tuple(g for g in active_geometries(substrate='2026.12.17_SiC') if not g.get('custom_grid'))
        self.assertEqual(len(new_profiles), 3)
        expected_tags = ('50um_2026_12_17_SiC', '50um_41x40_2026_12_17_SiC',
                         '100um_direct_pad_2026_12_17_SiC')
        dedicated_root = ROOT/'optimization_results_2026_12_17_SiC'
        for g, tag in zip(new_profiles, expected_tags):
            self.assertEqual(g['substrate']['material'], '2026.12.17_SiC')
            self.assertEqual(g['metal_layer']['name'], 'met_1')
            self.assertEqual(g['metal_layer']['thickness'], 0.003)
            self.assertEqual(geometry_tag(g), tag)
            self.assertEqual(results_directory(g), dedicated_root)
            self.assertEqual(archive_root(results_directory(g)), dedicated_root)
            self.assertNotEqual(table_directory(g), table_directory(load_geometry()))
            self.assertNotEqual(baseline_directory(g), baseline_directory(load_geometry()))

        bad = json.loads((ROOT/'config/pixel_geometry_2026_12_17_SiC.json').read_text(encoding='utf-8'))
        bad['substrate']['thickness'] = 0.06
        with TemporaryDirectory() as tmp:
            bad_path = Path(tmp)/'bad.json'
            bad_path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'thickness'):
                load_geometry(bad_path)

            root = Path(tmp)
            tiny = load_geometry(ROOT/'config/pixel_geometry_2026_12_17_SiC_41x40.json')
            tiny.update(columns_x=5, rows_y=5)
            tiny['optimization_region'] = dict(x_min=0., x_max=5*tiny['pixel_size'],
                                               y_min=-2.5*tiny['pixel_size'], y_max=2.5*tiny['pixel_size'])
            table = root/'table_2layer'
            build(table, tiny)
            grid = root/'seed_dir'
            export(tiny, initial_grid(tiny), grid)
            with patch('desktop.result_files.ROOT', root), patch(
                    'desktop.session.table_directory', return_value=table), patch(
                    'desktop.session.export_images'):
                directory, result = run_task(grid/'grid.json', FREQS, SearchConfig(evaluation_budget=2),
                                             RunControl(), lambda _: None, geometry=tiny,
                                             cells=((2, 2), (1, 2)))
            self.assertTrue(directory.is_relative_to(root/'optimization_results_2026_12_17_SiC'))
            self.assertFalse((root/'optimization_results').exists())
            self.assertLessEqual(result['evaluations'], 2)

        app = QApplication.instance() or QApplication([])
        w = MainWindow(random_start=True)
        try:
            self.assertEqual(w.substrate_box.currentData(), 'SiC')
            w.substrate_box.setCurrentIndex(w.substrate_box.findData('2026.12.17_SiC'))
            self.assertEqual(w.geometry['substrate']['material'], '2026.12.17_SiC')
            self.assertEqual(w.result_root, dedicated_root)
            self.assertEqual(w.table_path, table_directory(w.geometry))
            self.assertIn('2026.12.17_SiC', w.windowTitle())
            w.size_box.setCurrentIndex(1)
            self.assertEqual(w.shape, (41, 40))
            self.assertEqual(w.geometry['substrate']['material'], '2026.12.17_SiC')
            dlg = RandomStartDialog([], w, geometry=w.geometry)
            try:
                self.assertEqual(dlg.substrate_choice.currentData(), '2026.12.17_SiC')
                self.assertEqual(dlg.size_choice.currentData(), w.geometry)
                self.assertEqual(dlg.bv.count(), 1)
            finally:
                dlg.close()
        finally:
            w.close()
            app.processEvents()
