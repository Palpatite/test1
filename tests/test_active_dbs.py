"""Active exploration must interrupt small gains without disturbing the incumbent."""
from dataclasses import replace
import unittest
import numpy as np

from optimization.mom_search import SearchConfig, search
from optimization.pixel_topology import PixelTopology
from tests.test_mom_search import FREQS, SyntheticOracle, sample_s


class SlowGain(SyntheticOracle):
    def current_result(self):
        return sample_s(-26 - .001 * self.mask.sum())

    def propose_group(self, group):
        changed = self.mask.copy()
        changed[tuple(zip(*group))] ^= True
        return changed, type(self)(changed).current_result()

    def propose_flip(self, *cell):
        return self.propose_group([cell])


class ActiveTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((17, 65), bool)
        self.mask[8] = True
        self.topo = PixelTopology(self.mask.shape, (520,), (584,))
        self.cells = [(r,c) for r in range(0,17,4) for c in range(0,65,4) if r != 8]
        self.cfg = SearchConfig(enhancement='dbs_multiscale', dbs_refine_points=0,
                                dbs_starts=1, island_weight=0., evaluation_budget=60, dbs_active=True)

    def test_interrupt_and_legacy_control(self):
        def run(cfg):
            return search(SlowGain(self.mask), self.topo, FREQS, cfg, self.cells)
        off = run(replace(self.cfg, dbs_active=False))
        self.assertNotIn('active', off['multiscale'])
        result = run(self.cfg)
        report = result['multiscale']['active']
        first = report['cycles'][0]
        self.assertEqual(first['cause'], 'periodic')
        self.assertEqual(sum(x['accepted'] for x in result['history'][:first['after_evaluation']]), 20)
        self.assertEqual(result['evaluations'], 60)
        self.assertEqual(result['history'], run(self.cfg)['history'])
        self.assertTrue(any('branch' in row for row in result['history']))
        self.assertTrue(all(set(row['cells']) <= set(self.cells) for row in result['history']))
        self.assertEqual(sum(result['multiscale']['stages'].values()), 60)

    def test_schedule_and_limits(self):
        from optimization.active_dbs import Schedule
        s = Schedule(self.cfg)
        s.rebase(100.)
        triggers = []
        for i in range(1, 101):
            cause = s.tick(True, 100 - i*.001)
            if cause:
                triggers.append((i,cause))
                s.plan()
                s.finish(False)
        self.assertIn((50, 'slow'), triggers)
        self.assertIn((100, 'slow'), triggers)
        self.assertEqual(s.limit, 30)
        self.assertEqual(s.weights, (40,20,20,15,5))
        self.assertEqual(Schedule(replace(self.cfg, dbs_loss_pct=0)).limit, 0)

    def test_interrupt_does_not_publish_preview(self):
        events = []
        def running():
            return not any(e.get('dbs_stage') == '主动探索' and e['evaluations'] >= 24 for e in events)
        result = search(SlowGain(self.mask), self.topo, FREQS, self.cfg, self.cells,
                        can_continue=running, observe=events.append)
        self.assertEqual(result['stop_reason'], 'user_stop')
        self.assertTrue(any('branch' in row for row in result['history']))
        np.testing.assert_array_equal(result['best_mask'], result['final_mask'])
        self.assertEqual(result['accepted_moves'], 20)
        self.assertEqual(result['best'], result['final'])

    def test_bounded_isolated_branch(self):
        from unittest.mock import patch
        class Valley(SlowGain):
            def current_result(self):
                count = self.mask.sum() - 65
                return sample_s({0:-26, 1:-26.1, 3:-25.9, 5:-29}.get(count,-22))
        def moves(kind, mask, *args):
            if kind == 'blocks':
                remaining = [p for p in self.cells if not mask[p]]
                yield tuple(remaining[:2]), None, 'bridge'
        cfg = replace(self.cfg, dbs_interval=1, evaluation_budget=5)
        with patch('optimization.active_dbs.candidates', moves):
            result = search(Valley(self.mask), self.topo, FREQS, cfg, self.cells)
        branch = [r for r in result['history'] if 'branch' in r]
        self.assertFalse(branch[0]['accepted'])
        self.assertEqual(branch[0]['branch_depth'], 0)
        self.assertEqual(branch[1]['branch_depth'], 1)
        self.assertTrue(branch[1]['accepted'])
        self.assertAlmostEqual(result['best']['worst_stop_s21_db'], -29)
        self.assertGreaterEqual(len(result['multiscale']['active']['archive']), 1)
        self.assertTrue(all(x['candidate']['rank'] <= result['history'][0]['candidate']['rank']
                            for x in result['history'] if x['accepted']))

    def test_forced_mirror_locked_cells_and_topology_in_active_cycle(self):
        mask = np.zeros((17,65), bool)
        mask[8, :22] = mask[8, -22:] = True
        cfg = replace(self.cfg, dc_path_policy='disconnected', dbs_symmetry='ud',
                      dbs_symmetry_policy='force', forbid_diagonal=True, allow_islands=False,
                      dbs_interval=1, evaluation_budget=120)
        topo = replace(self.topo, require_connected=False, allow_islands=False, forbid_diagonal=True)
        cells = [(r,c) for r in range(17) for c in range(65) if (r,c) != (7,6)]
        class Static(SlowGain):
            def current_result(self):
                return sample_s(-26)
        out = search(Static(mask), topo, FREQS, cfg, cells)
        self.assertIsNone(out['dbs_release'])
        for row in out['history']:
            b = flipped(mask, row['cells'])
            self.assertTrue(topo.inspect(b).valid)
            np.testing.assert_array_equal(b,b[::-1])
            self.assertFalse(b[7,6])
        self.assertTrue(any('branch' in row for row in out['history']))

    def test_pngf_active_cycle(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        from desktop.profiles import custom_geometry
        from simulation.mom_global_pngf import build
        from desktop.session import RunControl, run_task, best_checkpoint
        from optimization.mom_pixel_updates import PixelNetwork
        from simulation.mom_global_pngf import Store
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = custom_geometry('SiC', 9, 9, 80)
            table, grid = root/'table', root/'grid.json'
            build(table, g)
            mask = np.zeros((9,9), int)
            mask[4] = 1
            grid.write_text(json.dumps(dict(grid=mask.tolist(), row_direction='increasing y')))
            cfg = replace(self.cfg, dbs_interval=1, evaluation_budget=180, dbs_restart_patience=1)
            folder, end = run_task(grid, FREQS, cfg, RunControl(), lambda event:None,
                                   geometry=g, table=table, output_root=root/'runs')
            self.assertIn('主动探索', str(folder))
            self.assertTrue(end['multiscale']['active']['cycles'])
            self.assertGreater(end['archive_count'], 0)
            with np.load(next(folder.rglob('diversity_archive.npz'))) as archive:
                self.assertEqual(len(archive['masks']), end['archive_count'])
                self.assertLessEqual(end['archive_count'], 8)
                for mask, response in zip(archive['masks'], archive['scattering']):
                    direct = PixelNetwork(Store(table,g), np.array(FREQS)*1e9, mask).current_result()
                    np.testing.assert_allclose(response, direct, atol=1e-8)
            with np.load(best_checkpoint(folder)) as z:
                direct = PixelNetwork(Store(table,g), np.array(FREQS)*1e9, z['mask']).current_result()
                np.testing.assert_allclose(z['scattering'], direct, atol=1e-8)

    def test_long_growth_and_patch_rebuild(self):
        from optimization.active_dbs import rebuild_moves
        from optimization.spatial_dbs import SpatialExplorer
        m = np.zeros((51,50),bool)
        m[25,:16] = m[25,-16:] = True
        t = PixelTopology(m.shape, (1250,), (1299,), False, allow_islands=False, forbid_diagonal=True)
        rng = np.random.default_rng(42)
        planner = SpatialExplorer(t, tuple(np.ndindex(m.shape)), rng)
        batch = planner.proposals(m, 'none', 4, extended=True)
        self.assertTrue(any(len(g)>12 and op == 'long' for g,_,op in batch))
        changes = list(rebuild_moves(m, rng))
        self.assertTrue(any(m[tuple(zip(*g))].any() and not m[tuple(zip(*g))].all()
                            and t.inspect(flipped(m,g)).valid for g in changes))


def flipped(mask, cells):
    result = mask.copy()
    result[tuple(zip(*cells))] ^= True
    return result
