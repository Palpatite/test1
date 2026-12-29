"""Disconnected, asymmetric two-port regression fixtures. No production run."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from optimization.mom_search import SearchConfig, search
from optimization.pixel_topology import PixelTopology
from tests.test_mom_search import FREQS, sample_s
from tests.test_multiscale import PairTrap


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((51, 50), bool)
        self.mask[22:27, 0] = True
        self.mask[25, 1] = True
        self.mask[22:29, 39:] = True
        self.topo = PixelTopology(self.mask.shape, (1250,), (1299,), False,
                                  allow_islands=False, forbid_diagonal=True)
        self.cfg = SearchConfig(enhancement='dbs_multiscale', dc_path_policy='disconnected',
                                allow_islands=False, forbid_diagonal=True, dbs_refine_points=0,
                                evaluation_budget=12)

    def test_replay_seed_42_port_starvation(self):
        from optimization.multiscale import start_masks
        from optimization.pixel_topology import clean_generated
        from scipy.ndimage import label
        empty = np.zeros_like(self.mask)
        empty[25, [0,-1]] = True
        rng = np.random.default_rng(42)
        groups = [(cell,) for cell in np.ndindex(empty.shape)]
        draws = (clean_generated(m, self.topo, self.cfg, rng, 'none')
                 for m in start_masks(empty, groups, rng, 4))
        seed = next(m for m in draws if self.topo.inspect(m).valid and not np.array_equal(m, empty))
        labels, _ = label(seed)
        self.assertEqual([int((labels == labels[25,x]).sum()) for x in (0,49)], [6,80])

        def replay(enabled):
            cfg = replace(self.cfg, dbs_spatial=enabled)
            rows = search(PairTrap(seed), self.topo, FREQS, cfg)['history']
            return sum(any(x < 4 for y,x in row['cells']) for row in rows)

        self.assertGreater(replay(True), replay(False))

    def test_asymmetric_first_sweep(self):
        result = search(PairTrap(self.mask), self.topo, FREQS, self.cfg)
        info = result['multiscale']
        self.assertEqual(info['starts'], 1)
        self.assertEqual(result['evaluations'], 12)
        self.assertEqual({x['side'] for x in result['history'][:2]}, {'P1', 'P2'})
        self.assertIn('both', [x.get('side') for x in result['history']])
        self.assertTrue(any(len(x['cells']) >= 8 for x in result['history']))
        self.assertEqual(np.sum(info['visits']), sum(len(x['cells']) for x in result['history']))
        for row in result['history']:
            changed = self.mask.copy()
            changed[tuple(zip(*row['cells']))] ^= True
            self.topo.validate(changed)

    def test_local_fallback_and_locked_mirror(self):
        from optimization.spatial_dbs import SpatialExplorer
        m = np.zeros_like(self.mask)
        m[25, [0, -1]] = True
        cells = [(25, 1)] + [(y,x) for y in range(51) for x in range(30,50) if (y,x)!=(24,48)]
        planner = SpatialExplorer(self.topo, cells, np.random.default_rng(5))
        batch = planner.proposals(m, 'ud', 4)
        self.assertIn((((25, 1),), 'P1', 'edge'), batch)
        for group, side, kind in batch:
            self.assertTrue(set(group) <= set(cells))
            self.assertEqual(set(group), {(50-r,c) for r,c in group})
            b = m.copy()
            b[tuple(zip(*group))] ^= True
            self.topo.validate(b)

    def test_real_pngf_strict_and_archive(self):
        from desktop.session import run_task, RunControl, best_checkpoint
        from tests.test_desktop_session import tiny_setup
        from optimization.mom_pixel_updates import PixelNetwork
        from simulation.mom_global_pngf import Store
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            cfg = replace(self.cfg, dbs_template='empty', dbs_s22=True, evaluation_budget=20)
            directory, result = run_task(None, FREQS, cfg, RunControl(), lambda event: None,
                                         geometry=g, table=table, output_root=root/'runs')
            info = result['multiscale']
            self.assertEqual(info['starts'], 1)
            self.assertGreater(info['port_trials']['P1'], 0)
            self.assertGreater(info['port_trials']['P2'], 0)
            saved = json.loads((directory/'summary.json').read_text(encoding='utf8'))
            self.assertEqual(info['visits'], saved['multiscale']['visits'])
            with np.load(best_checkpoint(directory)) as z:
                exact = PixelNetwork(Store(table, g), np.array(FREQS)*1e9, z['mask']).current_result()
                np.testing.assert_allclose(z['scattering'], exact, atol=1e-8)
                self.assertAlmostEqual(result['best']['worst_s22_db'],
                                       float(20*np.log10(abs(exact[:2,1,1]).max())), places=6)

    def test_first_batch_spreads_across_empty_space(self):
        from optimization.spatial_dbs import SpatialExplorer
        m = np.zeros_like(self.mask)
        m[25, [0, -1]] = True
        planner = SpatialExplorer(self.topo, tuple(np.ndindex(m.shape)), np.random.default_rng(42))
        batch = planner.proposals(m, 'none', 4)
        for port in ('P1', 'P2'):
            tested = [set(g) for g, side, op in batch if side == port and len(g) >= 8]
            self.assertGreaterEqual(len(set.union(*tested)), 40)
        self.assertTrue(set(batch[2][0]) - set(batch[0][0]) - set(batch[1][0]))

    def test_paths_prefer_deep_unvisited_space(self):
        from optimization.spatial_dbs import SpatialExplorer
        m = np.zeros_like(self.mask)
        m[25, :21] = True
        m[25, 40:] = True
        planner = SpatialExplorer(self.topo, tuple(np.ndindex(m.shape)), np.random.default_rng(7))
        planner.visits[:25] = 10
        planner.visits[:, 21:40] = 10
        batch = planner.proposals(m, 'none', 4)
        line = next(g for g, side, op in batch if side == 'P1' and op == 'line')
        self.assertEqual(len(line), 12)
        self.assertTrue(all(y > 25 for y, x in line))
        self.assertTrue(any(op == 'remove_line' for _, _, op in batch))

    def test_connected_boundary_and_spatial_off(self):
        from optimization.spatial_dbs import SpatialExplorer
        topo = replace(self.topo, require_connected=True)
        mask = self.mask.copy()
        mask[25] = True
        batch = SpatialExplorer(topo, tuple(np.ndindex(mask.shape)), np.random.default_rng(1)).proposals(mask, 'none', 4)
        self.assertTrue(any(op == 'line' for _, _, op in batch))
        for group, side, kind in batch:
            self.assertEqual(side, 'shared')
            b = mask.copy()
            b[tuple(zip(*group))] ^= True
            topo.validate(b)
        off = replace(self.cfg, dbs_spatial=False, dbs_starts=1)
        result = search(PairTrap(self.mask), self.topo, FREQS, off)
        self.assertNotIn('visits', result['multiscale'])

    def test_bounded_restart_keeps_checkpoint(self):
        from tests.test_mom_search import TOPO, base_mask
        class Basin(PairTrap):
            def current_result(self):
                return sample_s(-30 if np.array_equal(self.mask, base_mask()) else -25)

            def propose_group(self, group):
                mask = self.mask.copy()
                for p in group:
                    mask[p] ^= True
                return mask, Basin(mask).current_result()

            def propose_flip(self, *cell):
                return self.propose_group([cell])

        cfg = replace(self.cfg, dc_path_policy='connected', evaluation_budget=100,
                      dbs_restart_patience=1, dbs_restart_candidates=1)
        cells = ((1,1),(1,2),(1,3),(1,4))
        blocked = search(Basin(base_mask()), TOPO, FREQS, cfg, cells)
        self.assertGreater(blocked['multiscale']['loss_rejections'], 0)
        self.assertEqual(blocked['dbs_restarts'], 0)
        allowed = search(Basin(base_mask()), TOPO, FREQS, replace(cfg, dbs_loss_pct=50), cells)
        self.assertGreater(allowed['dbs_restarts'], 0)
        np.testing.assert_array_equal(allowed['best_mask'], base_mask())

    def test_restart_loss_and_s22(self):
        from optimization.multiscale import restart_allowed
        best = dict(feasible=False, total=100.)
        self.assertTrue(restart_allowed(best, dict(best, total=105.), 5))
        self.assertFalse(restart_allowed(best, dict(best, total=106.), 5))
        self.assertFalse(restart_allowed(dict(best, feasible=True), best, 5))
        class BadOutput(PairTrap):
            def current_result(self):
                s = sample_s(-30)
                s[:,1,1] = .9
                return s
        for enabled in (False, True):
            cfg = replace(self.cfg, dbs_s22=enabled)
            result = search(BadOutput(self.mask), self.topo, FREQS, cfg, can_continue=lambda:False)
            self.assertEqual(result['best']['feasible'], not enabled)
            if enabled:
                self.assertGreater(result['best']['worst_s22_db'], -1)
