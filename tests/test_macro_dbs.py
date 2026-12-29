"""Plateau scheduling, directed reconstruction and private tuning."""
from dataclasses import replace
import unittest
import numpy as np

from optimization.active_dbs import Schedule
from optimization.mom_search import SearchConfig, search
from optimization.multiscale import Multiscale
from optimization.pixel_topology import PixelTopology
from optimization.spatial_dbs import SpatialExplorer
from tests.test_active_dbs import SlowGain, FREQS


class MacroTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((21, 24), bool)
        self.mask[10, :9] = self.mask[10, -7:] = True
        self.cfg = SearchConfig(enhancement='dbs_multiscale', allow_islands=False,
                                forbid_diagonal=True, dc_path_policy='disconnected',
                                dbs_refine_points=0, evaluation_budget=200)
        self.topo = PixelTopology(self.mask.shape, (240,), (263,), False,
                                  allow_islands=False, forbid_diagonal=True)
        self.cells = list(np.ndindex(self.mask.shape))
        self.cells.remove((0, 0))
        self.space = SpatialExplorer(self.topo, self.cells, np.random.default_rng(42))

    def test_reopen_scales_and_release_symmetry(self):
        p = Multiscale(self.mask.shape, self.cells, self.cfg, self.space.rng)
        for mode in ('ud','none'):
            p.reopen(mode)
            for size in (4,2,1):
                groups = p.next_scale(mode, [('fine',)])
                self.assertEqual(p.scale, size)
                if mode == 'ud' and size > 1:
                    for g in groups:
                        self.assertEqual(set(g), {(20-y,x) for y,x in g})

    def test_plateau_even_with_small_gains(self):
        s = Schedule(self.cfg)
        s.rebase(100.)
        events = [(i, e) for i in range(1,10001)
                  if (e := s.platform(100-i*.00001))]
        self.assertIn((2000,'plateau'), events)
        self.assertIn((10000,'stagnation'), events)
        s.rebase(100.)
        self.assertNotIn('plateau', [s.platform(100-i*.01) for i in range(1,2001)])

    def test_large_empty_area_still_has_bounded_routes(self):
        from optimization.macro_dbs import seeds
        mask = np.zeros((201, 200),bool)
        mask[100,[0,-1]] = True
        topo = PixelTopology(mask.shape,(20000,),(20199,),False,allow_islands=False)
        space = SpatialExplorer(topo,list(np.ndindex(mask.shape)),np.random.default_rng(1))
        grown = next(seeds(mask, space, 'none', 0))
        self.assertTrue(topo.inspect(grown).valid)
        self.assertGreater((grown & ~mask).sum(), 10)
        self.assertLessEqual((grown & ~mask).sum(), 64)

    def test_growth_and_rebuild_respect_locks_and_symmetry(self):
        from optimization.macro_dbs import seeds
        for mode in ('ud','none'):
            batch = list(seeds(self.mask, self.space, mode, 0))
            self.assertTrue(any((self.mask & ~m).any() for m in batch))
            self.assertTrue(any(m[:4].any() or m[-4:].any() for m in batch))
            for m in batch:
                self.assertTrue(self.topo.inspect(m).valid)
                self.assertFalse(m[0,0])
                if mode == 'ud':
                    np.testing.assert_array_equal(m,m[::-1])

    def test_relaxation_preserves_new_spine_and_old_body(self):
        from optimization.macro_dbs import relax
        seed = self.mask.copy()
        seed[2:10,6] = True
        trials = []
        def score(m, op, step):
            trials.append(m.copy())
            return (1000-len(trials),)
        tuned = relax(self.mask, seed, self.space, 'none', score, lambda:False, 18)
        self.assertGreater(len(trials), 4)
        self.assertLessEqual(len(trials),18)
        for m in trials:
            self.assertTrue(m[5,6] and m[10,22])
            self.assertTrue(self.topo.inspect(m).valid)
        np.testing.assert_array_equal(tuned,trials[-1])

    def test_branch_uses_global_budget_and_stops_without_commit(self):
        from unittest.mock import patch
        for stop in (False, True):
            events = []
            with patch.object(Schedule,'platform',return_value='plateau'), \
                    patch('optimization.multiscale.block_groups',return_value=[]):
                out = search(SlowGain(self.mask), self.topo, FREQS, self.cfg, self.cells,
                             can_continue=lambda: not stop or '宏观调谐' not in events,
                             observe=lambda e:events.append(e.get('dbs_stage')))
            self.assertIn('宏观调谐',set(events))
            self.assertLessEqual(out['evaluations'],200)
            if stop:
                self.assertEqual(out['stop_reason'],'user_stop')
                np.testing.assert_array_equal(out['best_mask'],out['final_mask'])
            else:
                self.assertTrue(any(r.get('operator')=='relax' for r in out['history']))
                self.assertEqual(sum(out['multiscale']['stages'].values()),out['evaluations'])

    def test_worse_seed_can_tune_before_comparison_but_zero_is_strict(self):
        from unittest.mock import patch
        from tests.test_mom_search import sample_s
        seed = self.mask.copy()
        seed[2:10,6] = True

        class Valley(SlowGain):
            def current_result(self):
                if not self.mask[3,6]:
                    return sample_s(-12)
                return sample_s(-4 if np.array_equal(self.mask, seed) else -28)

        for limit in (5,0):
            with patch.object(Schedule, 'platform', return_value='plateau'), \
                    patch('optimization.multiscale.block_groups', return_value=[]), \
                    patch('optimization.macro_dbs.seeds', return_value=[seed]):
                cfg = replace(self.cfg, evaluation_budget=25, dbs_loss_pct=limit)
                out = search(Valley(self.mask), self.topo, FREQS, cfg, self.cells)
            self.assertEqual(out['evaluations'],25)
            self.assertEqual(out['best']['worst_stop_s21_db'], -28 if limit else -12)
            if limit:
                self.assertTrue(any(x['accepted'] and x.get('operator') == 'relax'
                                    for x in out['history']))
            else:
                np.testing.assert_array_equal(out['final_mask'],self.mask)

    def test_macro_on_real_pngf(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from desktop.profiles import custom_geometry
        from simulation.mom_global_pngf import build, Store
        from optimization.mom_pixel_updates import PixelNetwork
        from optimization.mom_search import search_mom

        with TemporaryDirectory() as tmp:
            g = custom_geometry('SiC',9,9,80)
            table = Path(tmp)/'table'
            build(table,g)
            store = Store(table,g)
            mask = np.zeros((9,9),bool)
            mask[4] = True
            cfg = replace(self.cfg, dc_path_policy='connected', evaluation_budget=48)
            with patch.object(Schedule,'platform',return_value='plateau'), \
                    patch('optimization.multiscale.block_groups',return_value=[]):
                out = search_mom(store, FREQS, mask, cfg)
            self.assertTrue(any(r.get('operator')=='relax' for r in out['history']))
            self.assertEqual(out['evaluations'],48)
            direct = PixelNetwork(store,np.asarray(FREQS)*1e9,out['best_mask']).current_result()
            del store  # release Windows memory maps before temporary cleanup
            np.testing.assert_allclose(direct,out['best_scattering'],atol=1e-8,rtol=0)
