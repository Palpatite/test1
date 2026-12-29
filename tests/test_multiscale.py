"""Multiscale DBS contract, using synthetic traps and isolated real PNGF tables."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from desktop.session import RunControl, best_checkpoint, read_finished_run, run_task
from optimization.mom_search import SearchConfig, search, search_mom
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_global_pngf import Store
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS, CELLS, TOPO, SyntheticOracle, base_mask, sample_s


class PairTrap(SyntheticOracle):
    def propose_group(self, group):
        mask = self.mask.copy()
        for cell in group:
            mask[cell] ^= True
        return mask, SyntheticOracle(mask).current_result()


class MultiscaleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SearchConfig(enhancement='dbs_multiscale', dbs_starts=1, dbs_refine_points=0,
                                dbs_restart_patience=1, dbs_restart_candidates=2)

    def test_forced_mirror_survives_pairs_and_restarts(self):
        for method in ('dbs', 'dbs_two_stage', 'dbs_restart', 'dbs_multiscale'):
            cfg = replace(self.cfg, enhancement=method, dbs_symmetry='ud', dbs_loss_pct=-1,
                          dbs_symmetry_policy='force', evaluation_budget=500)
            editable = tuple((r, c) for r in (0, 1, 3, 4) for c in range(7))
            result = search(PairTrap(base_mask()), TOPO, FREQS, cfg, editable)
            self.assertTrue(result['history'])
            if method in ('dbs_restart', 'dbs_multiscale'):
                self.assertGreater(result['dbs_restarts'], 0)
            if method == 'dbs_multiscale':
                self.assertGreater(result['multiscale']['pair_trials'], 0)
            self.assertIsNone(result['dbs_release'])
            self.assertEqual(result['dbs_active_symmetry'], 'ud')
            for row in result['history']:
                cells = set(row['cells'])
                self.assertEqual(cells, {(TOPO.shape[0]-1-r,c) for r,c in cells})

    def test_settings_and_legacy_isolation(self):
        self.assertEqual(self.cfg.network_mode, 'dbs')
        self.assertFalse(self.cfg.genetic_on_stall)
        for params in (dict(dbs_starts=0), dict(dbs_pairs=0), dict(dbs_refine_points=17),
                       dict(scoring_mode='pass_s21'), dict(dbs_symmetry='quad')):
            with self.assertRaises(ValueError):
                replace(self.cfg, **params)
        from optimization.multiscale import blended_score
        from optimization.objective import score
        baseline = score([(.5,-15,-1), (8,-13,-1), (10,-20,-25), (20,-20,-25)])
        self.assertEqual(baseline['score'], 2.)
        baseline.update(total=2.2, island_penalty=.2)
        blended_score(baseline, self.cfg.target)
        self.assertAlmostEqual(baseline['score'], 2.8)
        self.assertAlmostEqual(baseline['total'], 3.)

    def test_pair_escape_and_total_budget(self):
        for cap in (1, 2, 3):
            result = search(PairTrap(base_mask()), TOPO, FREQS, replace(self.cfg, evaluation_budget=cap), CELLS)
            self.assertEqual(result['evaluations'], cap)
            self.assertEqual(result['stop_reason'], 'evaluation_budget')
            self.assertEqual(result['best_mask'][CELLS[0]], cap == 3)
        self.assertEqual(result['multiscale']['pair_trials'], 1)
        self.assertEqual(result['best']['worst_stop_s21_db'], -29)

    def test_restart_without_another_candidate_keeps_current_consistent(self):
        class Basin(PairTrap):
            def current_result(self):
                count = sum(self.mask[p] for p in cells)
                return sample_s({0: -30, 4: -25}.get(count, -21))

            def propose_group(self, group):
                mask = self.mask.copy()
                for p in group:
                    mask[p] ^= True
                return mask, Basin(mask).current_result()

            def propose_flip(self, *cell):
                return self.propose_group([cell])

        cells = ((1,1),(1,2),(1,3),(1,4))
        events = []
        # Keep this single-basin fixture isolated from the new path removal moves.
        cfg = replace(self.cfg, dbs_loss_pct=-1, dbs_spatial=False,
                      dbs_restart_patience=2, dbs_restart_candidates=1)
        result = search(Basin(base_mask()), TOPO, FREQS, cfg, cells, observe=events.append)
        self.assertEqual(result['stop_reason'], 'restart_no_admissible')
        last = [event for event in events if 'mask' in event][-1]
        np.testing.assert_array_equal(last['mask'], result['final_mask'])
        self.assertEqual(last['metrics'], result['final'])
        self.assertLess(result['best']['rank'], result['final']['rank'])

    def test_real_multistart_repeatable_and_stop(self):
        with TemporaryDirectory() as tmp:
            g, table, grid = tiny_setup(Path(tmp))
            store = Store(table, g)
            mask = np.zeros((5,5), bool)
            mask[2] = True
            cfg = replace(self.cfg, dbs_strict_start=False, dbs_starts=3, dbs_symmetry='ud', evaluation_budget=12)
            def run(**kw):
                return search_mom(store, FREQS, mask, cfg, **kw)
            one, two = run(), run()
            self.assertEqual(one['history'], two['history'])
            self.assertEqual(one['multiscale']['starts'], 3)
            self.assertEqual(one['evaluations'], 12)
            self.assertEqual(sum(one['multiscale']['stages'].values()), 12)
            self.assertEqual(run(can_continue=lambda: False)['stop_reason'], 'user_stop')
            del store

    def test_coarse_to_fine_and_safe_stop_at_refinement(self):
        with TemporaryDirectory() as tmp:
            g, table, grid = tiny_setup(Path(tmp))
            store = Store(table, g)
            mask = np.zeros((5,5), bool)
            mask[2] = True
            cfg = replace(self.cfg, dbs_symmetry='ud', dbs_refine_points=2, evaluation_budget=500)
            events = []
            result = search_mom(store, FREQS, mask, cfg, observe=events.append,
                                can_continue=lambda: not any(e.get('dbs_stage') == '补频检查' for e in events))
            self.assertEqual(result['stop_reason'], 'user_stop')
            self.assertEqual(result['multiscale']['added_ghz'], [])
            stages = list(dict.fromkeys(e.get('dbs_stage') for e in events))
            self.assertEqual(stages, ['起点筛选','4×4 粗搜','2×2 粗搜','对称精修','单像素','双像素','补频检查'])
            self.assertEqual(result['frequencies_ghz'], FREQS)
            del store

    def test_resample_archive_and_restart(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            cfg = replace(self.cfg, dbs_refine_points=2, dbs_workers=2)
            events = []
            directory, end = run_task(grid, FREQS, cfg, RunControl(), events.append, geometry=g,
                                      table=table, cells=((1,2),(1,3),(3,2),(3,3)), output_root=root/'runs')
            manifest, _, ghz, session = read_finished_run(directory, (5,5), g)
            self.assertEqual(len(ghz), 6)
            self.assertEqual(len(manifest['sample_plans']), 2)
            self.assertEqual(len(end['multiscale']['added_ghz']), 2)
            self.assertGreaterEqual(end['dbs_restarts'], 1)
            summary = end['multiscale']
            self.assertEqual(len(summary['coarse_reentries']), 1 + end['dbs_restarts'])
            self.assertEqual(summary['pair_trials'], summary['stages']['双像素'])
            self.assertEqual(sum(summary['stages'].values()), end['evaluations'])
            self.assertTrue(any(e['kind']=='recheck' for e in events))
            with np.load(best_checkpoint(directory)) as data:
                np.testing.assert_array_equal(data['mask'], session.best.mask)
                np.testing.assert_array_equal(data['frequencies_ghz'], ghz)
                exact = PixelNetwork(Store(table, g), np.array(ghz)*1e9, data['mask']).current_result()
                np.testing.assert_allclose(data['scattering'], exact, atol=1e-8)


class DualGrowthTests(unittest.TestCase):
    def test_balanced_reproducible(self):
        from optimization.multiscale import dual_growth
        from optimization.pixel_topology import PixelTopology
        from scipy.ndimage import label
        for h,w in [(51,50),(20,31),(5,5)]:
            top = PixelTopology((h,w), ((h//2)*w,), ((h//2+1)*w-1,), False,
                                allow_islands=False, forbid_diagonal=True)
            for mode in ('none','ud'):
                for seed in range(5):
                    m = dual_growth(top,np.random.default_rng(seed),mode)
                    top.validate(m)
                    np.testing.assert_array_equal(m,dual_growth(top,np.random.default_rng(seed),mode))
                    if mode=='ud':
                        np.testing.assert_array_equal(m,m[::-1])
                    sizes = np.bincount(label(m)[0].ravel())[1:]
                    self.assertEqual(len(sizes),2)
                    self.assertGreaterEqual(min(sizes)/sum(sizes),.25)
                    if h >= 20:
                        self.assertTrue(.15 <= m.mean() <= .4)
                connected = replace(top,require_connected=True)
                connected.validate(dual_growth(connected,np.random.default_rng(42),mode))

    def test_dual_session(self):
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g,table,_ = tiny_setup(root)
            cfg = SearchConfig(enhancement='dbs_multiscale',dbs_random_start=True,
                               dbs_dual_growth=True,dbs_starts=4,dc_path_policy='disconnected',
                               forbid_diagonal=True,allow_islands=False,evaluation_budget=5)
            folder,end = run_task(None,FREQS,cfg,RunControl(),lambda e:None,geometry=g,
                                  table=table,output_root=root/'runs')
            self.assertIn('双端随机生长',str(folder))
            self.assertEqual(end['multiscale']['starts'],4)
            self.assertEqual(end['evaluations'],5)
            self.assertEqual(json.loads((folder/'manifest.json').read_text('utf8'))['random_first']['mode'],'dual')
