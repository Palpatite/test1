"""Hard floating-island constraint, solver filtering, and desktop round trip."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from optimization.bv_topology import BVTopology
from optimization.mom_search import SearchConfig, search
from optimization.paper_ga import random_first
from optimization.pixel_topology import PixelTopology
from simulation.positioned_bv_model import PositionedTopology
from tests.test_mom_search import TOPO, FREQS, SyntheticOracle, base_mask


class IslandPolicyTests(unittest.TestCase):
    def test_grounded_and_floating_components(self):
        mask = base_mask()
        mask[0, :2] = True
        self.assertTrue(TOPO.inspect(mask).valid)
        strict = replace(TOPO, allow_islands=False)
        with self.assertRaisesRegex(ValueError, '孤岛'):
            strict.validate(mask)
        mask[0, 1] = False
        self.assertFalse(strict.inspect(mask).valid)
        bv = BVTopology(TOPO.shape, TOPO.left, TOPO.right, True, (0,), False, allow_islands=False)
        self.assertTrue(bv.validate(mask).valid)
        positioned = PositionedTopology(TOPO.shape, TOPO.left, TOPO.right, True, ((0,14),), allow_islands=False)
        self.assertTrue(positioned.validate(mask).valid)
        mask[0, 6] = True
        for topo in (bv, positioned):
            self.assertFalse(topo.inspect(mask).valid)

    def test_reject_before_solver(self):
        for method in ('dbs','dbs_two_stage','dbs_multiscale','dbs_restart','none'):
            cfg = SearchConfig(enhancement=method, allow_islands=False, evaluation_budget=1,
                               dbs_starts=1, dbs_refine_points=0)
            oracle = SyntheticOracle(base_mask())
            result = search(oracle, TOPO, FREQS, cfg, ((0,0),))
            self.assertEqual(result['evaluations'], 0)
            self.assertFalse(oracle.previews)
            oracle.mask[0, 0] = True
            with self.assertRaisesRegex(ValueError, '孤岛'):
                search(oracle, TOPO, FREQS, cfg, ((0,0),))

    def test_random_large_disconnected(self):
        topo = PixelTopology((51,50), (1250,), (1299,), False)
        cfg = SearchConfig(allow_islands=False, paper_initial_density=.42)
        mask, _ = random_first(cfg, topo, (), lambda: True, symmetry='ud')
        self.assertEqual(topo.validate(mask).floating_islands, 0)
        np.testing.assert_array_equal(mask, mask[::-1])

    def test_desktop_and_archive(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from desktop.session import RunControl, run_task, best_checkpoint
        from tests.test_desktop_session import tiny_setup
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            w = MainWindow(g, initial_grid=grid, table=table, output_root=root/'runs')
            try:
                self.assertTrue(w.allow_islands.isChecked())
                w.allow_islands.click()
                self.assertFalse(w._control_config().allow_islands)
                cfg = SearchConfig(enhancement='dbs', allow_islands=False, evaluation_budget=2)
                directory, end = run_task(grid, FREQS, cfg, RunControl(), lambda e: None,
                                          geometry=g, table=table, output_root=root/'runs')
                self.assertEqual(end['best']['floating_islands'], 0)
                self.assertIn('禁止浮置孤岛', (directory/'优化目标.md').read_text(encoding='utf8'))
                with np.load(best_checkpoint(directory)) as data:
                    self.assertEqual(json.loads(str(data['summary']))['island_policy'], 'forbid_floating')
                w.allow_islands.setChecked(True)
                w.open_finished_run(directory)
                self.assertFalse(w.allow_islands.isChecked())
            finally:
                w.close()
                app.processEvents()
