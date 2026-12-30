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
