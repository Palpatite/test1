import unittest
from dataclasses import replace
import numpy as np

from optimization.mom_search import search, SearchConfig
from optimization.pixel_topology import PixelTopology
from tests.test_active_dbs import SlowGain, FREQS


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((31,32),bool)
        self.base[15,:15] = self.base[15,17:] = True
        self.base[5:24,7] = self.base[9:26,24] = True
        self.top = PixelTopology(self.base.shape,(480,),(511,),False)
        self.config = SearchConfig(enhancement='dbs_multiscale', dbs_strategy='auto',
            allow_islands=False,forbid_diagonal=True,dc_path_policy='disconnected',
            dbs_refine_points=0, dbs_starts=1, dbs_active=False, evaluation_budget=160)

    def test_two_phases_and_switch(self):
        for enabled in (True,False):
            cfg = replace(self.config,dbs_structural=enabled)
            events = []
            out = search(SlowGain(self.base.copy()),self.top,FREQS,cfg,
                         observe=lambda e: events.append(e.get('dbs_stage','')))
            self.assertEqual(out['evaluations'],160)
            stages = out['multiscale']['stages']
            if enabled:
                self.assertIn('支路粗搜', stages)
                self.assertIn('耦合粗搜', stages)
                self.assertLessEqual(stages['支路粗搜']+stages['耦合粗搜'],40)
                self.assertIn('空间探索', stages)
            else:
                self.assertTrue(any(stage.startswith('4×4 粗搜') for stage in events))
                self.assertNotIn('支路粗搜', stages)

    def test_tree_competition(self):
        from optimization.tree_growth import tree_candidates, TREE_STYLES
        cfg = replace(self.config,dbs_random_start=True,dbs_dual_growth=True,
                      dbs_starts=3,dbs_tree_growth=True)
        mask = next(tree_candidates(self.top,np.random.default_rng(12),'none',1,None))
        out = search(SlowGain(mask),self.top,FREQS,cfg)
        report = out['multiscale']
        self.assertEqual([row['style'] for row in report['screening'][0]],list(TREE_STYLES[:3]))
        early = sum(report['stages'].get(k,0) for k in ('支路粗搜','耦合粗搜'))
        self.assertLessEqual(early+sum(r.get('operator')=='pretrain' for r in out['history']),40)
