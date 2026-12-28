"""Diagonal-only pixel contact constraints and generated start handling."""
from dataclasses import replace
from itertools import product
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
from tests.test_mom_search import SyntheticOracle, TOPO, FREQS, base_mask


class DiagonalPolicyTests(unittest.TestCase):
    def test_every_two_by_two_pattern(self):
        for bits in product((0,1), repeat=4):
            mask = np.array(bits).reshape(2,2)
            topo = PixelTopology((2,2), (0,2), (1,3), None, forbid_diagonal=True)
            conflicts = topo.inspect(mask).diagonal_conflicts
            self.assertEqual(conflicts, int(bits in ((1,0,0,1), (0,1,1,0))), bits)

    def test_planar_bv_and_independent_island_switch(self):
        mask = base_mask()
        mask[0,1] = mask[1,2] = True
        for topo in (TOPO, BVTopology(TOPO.shape, TOPO.left, TOPO.right, True, (14,)),
                     PositionedTopology(TOPO.shape, TOPO.left, TOPO.right, True, ((14,),))):
            self.assertTrue(topo.validate(mask).valid)
            with self.assertRaisesRegex(ValueError, '对角'):
                replace(topo, forbid_diagonal=True).validate(mask)
            corner = mask.copy()
            corner[1,1] = True
            self.assertTrue(replace(topo, forbid_diagonal=True, allow_islands=False).validate(corner).valid)

    def test_reject_before_solve(self):
        mask = base_mask()
        mask[1,2] = True
        for method in ('dbs', 'dbs_two_stage','dbs_restart','dbs_multiscale','none'):
            cfg = SearchConfig(enhancement=method, forbid_diagonal=True, evaluation_budget=1,
                               dbs_starts=1, dbs_refine_points=0)
            oracle = SyntheticOracle(mask)
            result = search(oracle, TOPO, FREQS, cfg, ((0,1),))
            self.assertEqual(result['evaluations'], 0)
            self.assertFalse(oracle.previews)

    def test_symmetric_random_starts(self):
        for connected in (True, False):
            topo = PixelTopology((51,50), (1250,), (1299,), connected)
            cfg = SearchConfig(allow_islands=False, forbid_diagonal=True, paper_initial_density=.52)
            mask, _ = random_first(cfg, topo, (), lambda: True, symmetry='ud')
            replace(topo, forbid_diagonal=True, allow_islands=False).validate(mask)
            np.testing.assert_array_equal(mask, mask[::-1])

    def test_window_and_result(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        from tests.test_desktop_session import tiny_setup
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            w = MainWindow(g, initial_grid=grid, table=table, output_root=root/'runs')
            try:
                self.assertFalse(w.forbid_diagonal.isChecked())
                w.forbid_diagonal.click()
                self.assertTrue(w._control_config().forbid_diagonal)
                w.method.setCurrentIndex(w.method.findData('dbs'))
                w.dbs_cap.setValue(2)
                w.start.click()
                self.assertFalse(w.forbid_diagonal.isEnabled())
                self.assertTrue(w.worker.wait(60000))
                app.processEvents()
                self.assertEqual(w.run_state, 'finished', w.state.text())
                report = json.loads((w.run_directory/'optimization_target.json').read_text(encoding='utf8'))
                self.assertTrue(report['forbid_diagonal'])
                w.forbid_diagonal.setChecked(False)
                w.open_finished_run(w.run_directory)
                self.assertTrue(w.forbid_diagonal.isChecked())
            finally:
                w.close()
                app.processEvents()
