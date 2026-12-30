"""Adaptive policy integration on synthetic and isolated physical networks."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from optimization.mom_search import search, SearchConfig
from tests.test_active_dbs import SlowGain,FREQS
from tests.test_mom_search import base_mask,TOPO,sample_s
from desktop.session import run_task,RunControl
from tests.test_desktop_session import tiny_setup


class AutomaticTests(unittest.TestCase):
    def setUp(self):
        self.cfg=SearchConfig(enhancement='dbs_multiscale',dbs_strategy='auto',
                              dbs_active=False,dbs_spatial=False,dbs_refine_points=0,
                              dbs_unlimited=True,evaluation_budget=40,island_weight=0.)

    def test_batch_and_restarts(self):
        cells=[(0,0),(0,2),(0,4),(0,6)]
        out=search(SlowGain(base_mask()),TOPO,FREQS,self.cfg,cells)
        self.assertEqual(out['evaluations'],40)
        self.assertTrue(out['history'][0]['batch_size']>1)
        self.assertTrue(out['restart_count'])
        self.assertIn('guide_rank',out['best'])
        self.assertTrue(all(r['candidate']['rank']>=out['best']['rank']
                            for r in out['history'] if r.get('accepted')))

    def test_loss_peak_and_phase(self):
        from optimization.auto_dbs import diagnostics
        f=np.array([.5,2,4,8,10,20])
        s=sample_s(-26)[[0,0,0,1,2,3]]
        s[1,0,0]=.7
        s[:4,1,0]=.2
        a=diagnostics(s,f,self.cfg)
        self.assertEqual(a['phase'],'传输')
        self.assertGreater(a['reflection_peak'],0)
        self.assertGreater(a['loss'],0)

    def test_physical_grid_and_validation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            g,table,grid=tiny_setup(root)
            cfg=replace(self.cfg,dbs_refine_points=1,evaluation_budget=100)
            folder,end=run_task(grid,FREQS,cfg,RunControl(),lambda e:None,geometry=g,
                                table=table,cells=((1,2),(1,3),(3,2),(3,3)),output_root=root/'runs')
            self.assertEqual(end['evaluations'],100)
            report=end['multiscale']
            self.assertTrue(report['dense_checks'])
            self.assertGreater(len(report['added_ghz']),1)

    def test_competition_and_continuation(self):
        from optimization.macro_dbs import tune
        from optimization.multiscale import Multiscale
        from optimization.spatial_dbs import SpatialExplorer
        from optimization.pixel_topology import PixelTopology
        mask=np.zeros((31,32),bool)
        mask[15,:5]=mask[15,-5:]=True
        cells=list(np.ndindex(mask.shape))
        policy=Multiscale(mask.shape,cells,replace(self.cfg,dbs_active=True),np.random.default_rng(42))
        policy.spatial=SpatialExplorer(PixelTopology(mask.shape,(480,),(511,),False),cells,policy.rng)
        def ev(m,*args):
            cost=float(2000-m.sum())
            return dict(total=cost,rank=(1,cost)),False,None
        for i in range(2):
            tune(policy,'none',mask,dict(total=1,rank=(1,1)),'plateau',i,ev,lambda:False)
            self.assertTrue(policy.active.contenders)
        self.assertTrue(any(b.get('resumed') for b in policy.summary['macro_cycles'][-1]['branches']))
        policy.active.rebase(1)
        self.assertFalse(policy.active.contenders)

    def test_time_limit(self):
        from unittest.mock import patch
        from itertools import count
        with patch('time.monotonic',side_effect=count()):
            cfg=replace(self.cfg,dbs_time_limit=1)
            out=search(SlowGain(base_mask()),TOPO,FREQS,cfg)
        self.assertEqual(out['stop_reason'],'time_limit')
        np.testing.assert_array_equal(out['best_mask'],base_mask())

    def test_adaptive_windows(self):
        from optimization.active_dbs import Schedule
        for strategy,expected in [('deep',500),('auto',1000),('fine',3000)]:
            schedule=Schedule(replace(self.cfg,dbs_strategy=strategy))
            schedule.rebase(100.)
            triggers=[i for i in range(1,expected+1) if schedule.platform(100.)=='plateau']
            self.assertEqual(triggers,[expected])

    def test_real_dual_pretraining(self):
        import json
        from desktop.session import read_finished_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            g,table,_=tiny_setup(root)
            cfg=replace(self.cfg,dbs_random_start=True,dbs_dual_growth=True,dbs_starts=2,
                        dc_path_policy='disconnected',allow_islands=False,forbid_diagonal=True)
            folder,end=run_task(None,FREQS,cfg,RunControl(),lambda e:None,geometry=g,
                                table=table,output_root=root/'runs')
            self.assertEqual(end['multiscale']['starts'],2)
            rows=json.loads((folder/'中间过程'/'trials.json').read_text('utf8'))
            self.assertGreater(sum(r.get('operator')=='pretrain' for r in rows),1)
            _,_,_,session=read_finished_run(folder,(5,5),g)
            self.assertAlmostEqual(session.best.metrics['total'],end['best']['total'])
