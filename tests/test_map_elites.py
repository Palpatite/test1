"""Geometry diversity, structural moves, actual MoM archives and safe cancellation."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from optimization.map_elites import MapElites
from optimization.mom_search import SearchConfig
from optimization.filter_target import FilterTarget
from optimization.mom_pixel_updates import PixelNetwork
from optimization.pixel_topology import PixelTopology
from simulation.mom_global_pngf import Store
from desktop.session import RunControl, run_task
from desktop.result_files import PROCESS, algorithm_folder
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS


class MapElitesTests(unittest.TestCase):
    def test_bins_keep_worse_but_different_structure_and_best_in_each_bin(self):
        pop = MapElites((20, 20), tuple(np.ndindex((20, 20))), np.random.default_rng(9), 6)
        narrow = np.zeros((20, 20), bool)
        narrow[10] = True
        spread = np.zeros_like(narrow)
        spread[[0, 19], :10] = True
        s = np.ones((4, 2, 2), complex)
        pop.offer(narrow, dict(rank=(1, 2)), s)
        pop.offer(spread, dict(rank=(1, 100)), s)
        self.assertEqual(len(pop.members), 2)
        pop.offer(narrow, dict(rank=(1, 3)), s*2)
        self.assertEqual(min(rank for rank, _ in pop.members), (1, 2))
        pop.offer(narrow, dict(rank=(1, 1)), s*3)
        self.assertEqual(min(rank for rank, _ in pop.members), (1, 1))
        self.assertEqual(pop.descriptor(np.ones((20, 20), bool))[0], 1.)
        self.assertEqual(pop.bin_key((1., 1.)), (5, 5))

    def test_moves_reproducible_multiscale_and_fixed_cells_untouched(self):
        shape = (51, 50)
        cells = tuple((r, c) for r in range(1, 50) for c in range(1, 49))
        parents = []
        for seed in (17, 17):
            pop = MapElites(shape, cells, np.random.default_rng(seed))
            mask = np.zeros(shape, bool)
            mask[10:40, 10:40] = True
            mask[0, 0] = True
            pop.offer(mask, dict(rank=(1, 4)), np.ones((4, 2, 2), complex))
            pop.offer(~mask, dict(rank=(1, 3)), np.ones((4, 2, 2), complex))
            children = []
            for _ in range(150):
                child, meta = pop.child()
                self.assertEqual(child.dtype, bool)
                children.append((child, meta))
            parents.append(children)
        for (a, ma), (b, mb) in zip(*parents):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(ma, mb)
        operators = {m['operator'] for _, m in parents[0]}
        self.assertTrue({'map_patch_redraw', 'map_slot_cut', 'map_long_branch',
                         'map_patch_shift', 'map_patch_exchange'} <= operators)
        self.assertTrue(any(m['operator'].startswith('map_') and len(m['mutation_cells']) >= 25
                            for _, m in parents[0]))
        # Single parent has unambiguous fixed metal and fixed voids.
        pop = MapElites(shape, cells, np.random.default_rng(5))
        pop.offer(mask, dict(rank=(1, 0)), np.ones((4, 2, 2), complex))
        for _ in range(100):
            child, _ = pop.child()
            np.testing.assert_array_equal(child[~pop.allowed], mask[~pop.allowed])

    def test_real_mom_archive_budget_score_and_bandpass_constraints(self):
        for bandpass in (False, True):
            with self.subTest(bandpass=bandpass), TemporaryDirectory() as tmp:
                root = Path(tmp)
                g, table, grid = tiny_setup(root)
                target = FilterTarget()
                cells = tuple(np.ndindex((5, 5)))
                if bandpass:
                    mask = np.zeros((5, 5), int)
                    mask[2, :2] = mask[2, 3:] = 1
                    grid.write_text(json.dumps(dict(grid=mask.tolist())), encoding='utf-8')
                    target = FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20)))
                    cells = tuple((r, c) for r in range(5) for c in (0, 1, 3, 4))
                cfg = SearchConfig(target=target, enhancement='map_elites', evaluation_budget=15)
                snapshots = []
                with patch('desktop.session.export_images'):
                    directory, summary = run_task(grid, target.endpoints, cfg, RunControl(), snapshots.append,
                                                  output_root=root/'runs', table=table, geometry=g, cells=cells)
                self.assertGreater(summary['genetic_evaluations'], 0)
                self.assertLessEqual(summary['evaluations'], 15)
                self.assertEqual(summary['archive_capacity'], 36)
                self.assertIn('MAPElites', str(directory))
                store = Store(table, g)
                topology = PixelTopology.from_layout(store.layout, require_connected=None if bandpass else True)
                network = PixelNetwork(store, np.array(target.endpoints)*1e9, np.zeros((5, 5), bool))
                with np.load(directory/PROCESS/'diversity_archive.npz') as archive:
                    self.assertEqual(len(archive['masks']), summary['archive_count'])
                    self.assertEqual(archive['descriptors'].shape[1], 2)
                    metrics = json.loads(str(archive['metrics']))
                    for mask, s, score in zip(archive['masks'], archive['scattering'], metrics):
                        self.assertTrue(topology.inspect(mask).valid)
                        if not bandpass:
                            self.assertTrue(topology.inspect(mask).connected)
                        np.testing.assert_allclose(network.evaluate_mask(mask), s, atol=1e-10, rtol=0)
                        self.assertLessEqual(tuple(summary['best']['rank']), tuple(score['rank']))
                self.assertEqual(sum(e['kind'] == 'snapshot' for e in snapshots), summary['accepted_moves']+1)
                del network, store

    def test_stop_retains_map_archive_and_marks_incomplete(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            control = RunControl()

            def observe(event):
                if event['kind'] == 'progress' and event['evaluations']:
                    control.stop()

            with patch('desktop.session.export_images'):
                directory, summary = run_task(grid, FREQS, SearchConfig(enhancement='map_elites'),
                                              control, observe, output_root=root/'runs', table=table, geometry=g)
            self.assertFalse(summary['discarded'])
            self.assertTrue(summary['incomplete'])
            self.assertTrue(directory.exists())
            self.assertTrue((directory/PROCESS/'diversity_archive.npz').is_file())

    def test_config_and_relay_directory(self):
        config = SearchConfig(genetic_on_stall=True, genetic_selection='map_elites')
        self.assertIn('MAPElites', algorithm_folder(config))
        for value in (1, 21, True, 2.5):
            with self.assertRaises(ValueError):
                replace(config, map_bins=value)
