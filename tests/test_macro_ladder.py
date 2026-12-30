"""Automatic DBS integration, promotion and bounded extensions."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np

from optimization import macro_dbs
from optimization.mom_search import search, SearchConfig
from optimization.multiscale import Multiscale
from optimization.spatial_dbs import SpatialExplorer
from tests.test_active_dbs import SlowGain, FREQS
from tests.test_mom_search import base_mask, TOPO


class LadderTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto',
                                evaluation_budget=10, dbs_refine_points=0)

    def test_score_version_only_for_auto(self):
        for strategy in ('auto','legacy'):
            cfg = replace(self.cfg,dbs_strategy=strategy)
            out = search(SlowGain(base_mask()), TOPO, FREQS, cfg)
            if strategy == 'auto':
                self.assertEqual(out['best']['score_version'],out['multiscale']['score_version'])
                self.assertIn('max_loss',out['best'])
            else:
                self.assertNotIn('score_version',out['best'])

    def ladder(self, cause, improving=True):
        mask = np.zeros((20,20),bool)
        cells = list(np.ndindex(mask.shape))
        policy = Multiscale(mask.shape,cells,self.cfg,np.random.default_rng(4))
        policy.spatial = SpatialExplorer(TOPO, cells, policy.rng)
        entries = []
        for i in range(8):
            trial = mask.copy()
            trial[i,:i+1] = True
            entries.append(('remote' if i==7 else 'couple', trial))
        def relax(base,seed,space,mode,evaluate,stopped,budget,radii):
            evaluate(seed,'grow',0)
            if improving:
                m = seed.copy()
                m[19,np.count_nonzero(m[19])] = True
                evaluate(m,'relax',1)
        def evaluate(m,*args):
            cost = float(100 + m[:8].sum() - m[19].sum())
            return dict(total=cost, rank=(1,cost), max_loss=cost/200,
                        worst_pass_s21_db=-cost), False, None
        with patch.object(macro_dbs,'guided_seeds',return_value=entries), \
                patch.object(macro_dbs,'relax',side_effect=relax):
            macro_dbs.tune(policy,'none',mask,dict(total=1,rank=(1,1)),cause,0,evaluate,lambda:False)
        return policy.summary['macro_cycles'][0]['branches']

    def test_schedule_and_diversity(self):
        rows = self.ladder('stagnation')
        self.assertEqual([r['budget'] for r in rows],[80]*8+[240]*4+[600]*2+[1200,3000])
        self.assertIn('remote',[r['source'] for r in rows if r['level']==3])
        self.assertEqual(self.ladder('plateau')[-1]['budget'],1200)
        self.assertEqual(self.ladder('stagnation',False)[-1]['budget'],600)

    def test_real_network_and_archive(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from desktop.profiles import custom_geometry
        from simulation.mom_global_pngf import Store, build
        from optimization.mom_pixel_updates import PixelNetwork
        from optimization.active_dbs import Schedule

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = custom_geometry('SiC', 11, 11, 100)
            table = root/'table'
            build(table, g)
            mask = np.zeros((11,11),bool)
            mask[5,:3] = mask[5,-3:] = True
            cfg = replace(self.cfg, evaluation_budget=45, dc_path_policy='disconnected',
                          allow_islands=False, forbid_diagonal=True)
            from optimization.mom_search import search_mom
            store = Store(table,g)
            with patch.object(Schedule, 'platform', return_value='plateau'), \
                    patch('optimization.multiscale.block_groups',return_value=[]):
                out = search_mom(store, FREQS, mask, cfg, checkpoint=root/'best.npz')
            self.assertEqual(out['evaluations'],45)
            self.assertTrue(out['multiscale']['macro_cycles'][0]['branches'])
            self.assertTrue(any(r.get('operator')=='relax' for r in out['history']))
            with np.load(root/'best.npz') as saved:
                self.assertEqual(json.loads(str(saved['summary']))['best']['score_version'],
                                 out['multiscale']['score_version'])
                direct = PixelNetwork(store,np.array(FREQS)*1e9,saved['mask']).current_result()
                np.testing.assert_allclose(direct,saved['scattering'],atol=1.e-8,rtol=0.)
            del store

    def test_survivors_prioritized_and_micro_tweaks_filtered(self):
        from optimization.pixel_topology import PixelTopology
        mask = np.zeros((31, 32), bool)
        mask[15, :13] = mask[15, 19:] = True
        mask[5:25, 6] = mask[6:25, 25] = True
        topo = PixelTopology(mask.shape, (480,), (511,), False,
                             allow_islands=False, forbid_diagonal=True)
        cells = list(np.ndindex(mask.shape))
        policy = Multiscale(mask.shape, cells, self.cfg, np.random.default_rng(11))
        policy.spatial = SpatialExplorer(topo, cells, policy.rng)
        survivor = mask.copy()
        survivor[5, 6:15] = True
        survivor[7, 16:25] = True
        topo.validate(survivor)
        policy.active.contenders = [survivor]
        seeds = list(macro_dbs.guided_seeds(policy, 'none', mask, {'sample_ghz': FREQS}, None, 0))
        self.assertTrue(seeds)
        self.assertEqual(seeds[0][0], 'survivor')
        np.testing.assert_array_equal(seeds[0][1], survivor)
        for source, cand in seeds[:8]:
            self.assertGreaterEqual(int(np.count_nonzero(cand != mask)), 6, source)

    def test_relax_uses_branch_trim_at_wide_radius_and_plateau_hops_working_layout(self):
        from optimization.active_dbs import Schedule
        from optimization.pixel_topology import PixelTopology
        from tests.test_mom_search import sample_s

        # 1) Wide-radius relax (L2+) should cut a multi-pixel dead stub via branch_moves
        #    even when every 1-pixel flip on that stub worsens the score.
        base = np.zeros((31, 32), bool)
        base[15, :13] = base[15, 19:] = True
        base[7:15, 8] = True  # 8-pixel old parasitic stub on P1
        seed = base.copy()
        seed[16:25, 12] = seed[16:25, 19] = True  # new arms connected to P1 and P2
        topo = PixelTopology(base.shape, (480,), (511,), False,
                             allow_islands=False, forbid_diagonal=True)
        topo.validate(seed)
        cells = list(np.ndindex(base.shape))
        space = SpatialExplorer(topo, cells, np.random.default_rng(5))

        def stub_penalty(m, op, step):
            stub_cells = int(m[7:15, 8].sum())
            # Partial 1-pixel cuts spike cost; removing >=3 stub cells at once drops cost sharply.
            cost = 50. if stub_cells == 0 else (80. if stub_cells <= 5 else (100. if stub_cells == 8 else 140.))
            return (1, cost)

        tuned = macro_dbs.relax(base, seed, space, 'none', stub_penalty, lambda: False, 45, radii=(10,))
        self.assertLessEqual(int(tuned[7:15, 8].sum()), 5)

        # 2) At plateau, when a new macro topology improves strongly during tuning and reaches
        #    within 25% of historical best (without beating best yet), working layout hops to it
        #    while best_mask stays strictly preserved; refine rebase keeps contenders & probed state.
        hop_target = seed.copy()
        hop_target[7:15, 8] = False
        topo.validate(hop_target)

        class HopOracle(SlowGain):
            def current_result(self):
                if np.array_equal(self.mask, base):
                    return sample_s(-14.0)  # best total ~ 46.25
                if np.array_equal(self.mask, hop_target):
                    return sample_s(-13.3)  # within ~18% of best, better than raw seed (-8 dB)
                if (self.mask[16:25, 12].sum() >= 5 and self.mask[16:25, 19].sum() >= 5):
                    return sample_s(-9.0)
                return sample_s(-6.0)

        cfg = replace(self.cfg, dbs_starts=1, evaluation_budget=350,
                      allow_islands=False, forbid_diagonal=True, dc_path_policy='disconnected')
        events = []
        with patch.object(Schedule, 'platform', side_effect=lambda *_: 'plateau'), \
                patch('optimization.multiscale.block_groups', return_value=[]), \
                patch.object(macro_dbs, 'guided_seeds', return_value=[('parallel_trim', seed.copy())]):
            out = search(HopOracle(base.copy()), topo, FREQS, cfg,
                         observe=lambda e: events.append(e) if e.get('action') == 'macro_hop' else None)
        self.assertTrue(events, 'Expected plateau macro_hop when tuned new topology is within 25% of best')
        np.testing.assert_array_equal(out['best_mask'], base)
        self.assertGreaterEqual(int(np.count_nonzero(out['final_mask'] != base)), 8)

        sched = Schedule(cfg)
        self.assertEqual([sched.platform(100.) for _ in range(251)][-1], 'probe')
        sched.contenders = [hop_target]
        sched.rebase(95., keep_contenders=True)
        self.assertEqual(len(sched.contenders), 1)
        self.assertNotIn('probe', [sched.platform(95.) for _ in range(260)])
