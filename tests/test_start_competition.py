"""Check staged screening, real PNGF isolation and independent trial accounting."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import search, SearchConfig
from optimization.pixel_topology import PixelTopology
from simulation.mom_global_pngf import Store
from tests.test_desktop_session import tiny_setup
from tests.test_active_dbs import SlowGain, FREQS


class CompetitionTests(unittest.TestCase):
    def test_private_network_uses_local_changes(self):
        with TemporaryDirectory() as tmp:
            g,table,_ = tiny_setup(Path(tmp))
            mask = np.zeros((5,5),bool)
            mask[2] = True
            original = mask.copy()
            net = PixelNetwork(Store(table,g),np.asarray(FREQS)*1e9,mask,mixed='dbs')
            before = net.current_result().copy()
            for start in (mask,~mask):
                branch = net.fork(start)
                self.assertIs(branch.states[0].table,net.states[0].table)
                for cell in [(0,1),(1,1),(2,1),(3,1)]:
                    branch.accept(branch.propose_flip(*cell))
                    np.testing.assert_allclose(branch.current_result(),net.evaluate_mask(branch.mask),
                                               atol=1e-8,rtol=0)
                np.testing.assert_array_equal(net.mask,original)
                np.testing.assert_array_equal(net.current_result(),before)
                del branch
            del net

    def test_rounds(self):
        from optimization.start_competition import rounds
        self.assertEqual(rounds(6,'auto',None),[(6,30),(3,150),(2,500)])
        self.assertEqual(rounds(6,'auto',24),[(6,1)])
        self.assertEqual(rounds(1,'auto',None),[])

    def test_three_stage_selection(self):
        mask = np.zeros((21,24),bool)
        mask[10,:8] = mask[10,-8:] = True
        top = PixelTopology(mask.shape,(240,),(263,),False)
        cfg = SearchConfig(enhancement='dbs_multiscale',dbs_strategy='auto',
                           dbs_dual_growth=True,dbs_random_start=True,dbs_starts=6,
                           dc_path_policy='disconnected',dbs_refine_points=0,
                           allow_islands=False,forbid_diagonal=True)
        events = []
        def progress(e):
            if e.get('dbs_screen'):
                events.append(e['dbs_screen'])
        out = search(SlowGain(mask),top,FREQS,cfg,observe=progress,
                     can_continue=lambda: not events or events[-1]['round']<3)
        self.assertEqual(out['stop_reason'],'user_stop')
        self.assertEqual(len({x['style'] for x in events if x['round']==1}),6)
        self.assertEqual({x['count'] for x in events},{6,3,2})
        self.assertTrue(any(e['done']>0 and e['initial'] is not None for e in events))
        np.testing.assert_array_equal(out['final_mask'],out['best_mask'])
