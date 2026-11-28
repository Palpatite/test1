"""50um current geometry, legacy input rejection and history-only geometry restoration."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from geometry.pixel_design import load_geometry, initial_grid, export, baseline_directory
from geometry.mom_layout import pad_port_points_mm
from desktop.session import load_mask, read_finished_run, run_task, RunControl
from optimization.mom_search import SearchConfig
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS


def legacy_geometry():
    g = copy.deepcopy(load_geometry())
    g['pixel_size'] = .08
    g['optimization_region'] = dict(x_min=5., x_max=9., y_min=-2.04, y_max=2.04)
    g['feed'].update(length=.08, width_nominal=.08)
    return g


class GeometryVersionTests(unittest.TestCase):
    def test_current_50um_dimensions_and_fixed_pad(self):
        g = load_geometry()
        self.assertEqual(g['pixel_size'], .05)
        self.assertEqual((g['columns_x'], g['rows_y']), (50, 51))
        r = g['optimization_region']
        np.testing.assert_allclose([r['x_max']-r['x_min'], r['y_max']-r['y_min']], [2.5, 2.55])
        self.assertEqual(g['feed']['pad_size'], .1)
        self.assertEqual(g['feed']['width_nominal'], .05)
        np.testing.assert_allclose(pad_port_points_mm(g), [[5.65, 0], [8.35, 0]])
        self.assertIn('50um', str(baseline_directory(g)))

    def test_old_grid_and_checkpoint_cannot_silently_start_50um_search(self):
        g, old = load_geometry(), legacy_geometry()
        mask = initial_grid(g)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            export(old, mask, root)
            with self.assertRaisesRegex(ValueError, '80.*50'):
                load_mask(root/'grid.json', (51, 50), g)
            # Legacy JSON without geometry is still identified through its CSV.
            (root/'grid.json').write_text(json.dumps(dict(grid=mask)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '80.*50'):
                load_mask(root/'grid.json', (51, 50), g)
            np.savez(root/'best.npz', mask=mask, summary=json.dumps(dict(geometry=old)))
            with self.assertRaisesRegex(ValueError, '80.*50'):
                load_mask(root/'best.npz', (51, 50), g)
            export(g, mask, root)
            np.testing.assert_array_equal(load_mask(root/'grid.json', (51, 50), g), mask)

    def test_history_keeps_saved_geometry_and_s_parameters(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            with patch('desktop.session.export_images'):
                run, summary = run_task(grid, FREQS, SearchConfig(evaluation_budget=2),
                                        RunControl(), lambda _: None, output_root=root/'runs',
                                        geometry=g, table=table, cells=((1, 1), (1, 3)))
            different = legacy_geometry()
            manifest, saved_summary, _, session = read_finished_run(run, (51, 50), different)
            self.assertEqual(manifest['geometry'], g)
            self.assertEqual(saved_summary, json.loads(json.dumps(summary)))
            self.assertEqual(session.current.mask.shape, (5, 5))
            self.assertEqual(session.current.scattering.shape, (4, 2, 2))
