"""Stopband quadrature, mask migration and one shared physical trial budget."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop.result_files import PROCESS
from desktop.session import RunControl, read_finished_run, run_task
from optimization.cooperative import LABELS, integrate, lower_intervals, profile, rank_member
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig
from optimization.online_learning import diagnose, priority
from tests.test_desktop_session import tiny_setup


TARGET = FilterTarget('bandpass',(7.125,8.4),((.5,6.625),(8.9,20.)))
F = (.5,1.,2.1,2.5,3.5,4.,4.6,5.5,6.,6.625,7.125,8.,8.4,8.9,10.,20.)


class CooperativeTests(unittest.TestCase):
    def test_area_respects_spacing_and_crossing(self):
        for x in ([0.,2.],[0.,.1,.5,1.,2.]):
            x = np.array(x)
            b = integrate(x,10*x-30.,0.,2.,-20.,[])
            self.assertAlmostEqual(b['area_db_ghz'],5.)
            self.assertAlmostEqual(b['width_ghz'],1.)
            self.assertAlmostEqual(b['mean_db'],2.5)
        b = integrate(np.array([0.,2.]),np.array([-10.,-30.]),.25,.75,-20.,[])
        self.assertIsNone(b['worst_ghz'])
        self.assertAlmostEqual(b['area_db_ghz'],2.5)
        self.assertEqual(lower_intervals(TARGET),[(.5,2.5),(2.5,4.),(4.,5.5),(5.5,6.625)])

    def test_lower_interior_can_win_at_unchanged_worst(self):
        def graded(peak,loss=1.3):
            s = np.zeros((len(F),2,2),complex)
            s[:,0,0] = .1
            s[:,1,0] = 10**(np.array([-30,-24,-7,-10,peak,-11,-6,-10,-7,-3.4,
                                      -loss,-loss,-loss,-3.4,-22,-26])/20)
            d = diagnose(F,s,TARGET)
            p = profile(F,s,TARGET,d)
            m = dict(rank=(1,0.,0.,0.),stage=1,mean_excess=.5,floating_islands=0,stop_profile=p)
            m['rank'] = priority(d,m,TARGET)
            return rank_member(m),p
        original,p = graded(-4.)
        better,q = graded(-9.)
        self.assertEqual(p['bands']['low']['worst_db'],q['bands']['low']['worst_db'])
        self.assertAlmostEqual(p['bands']['B']['rebound']['ghz'],3.5)
        self.assertLess(q['bands']['B']['area_db_ghz'],p['bands']['B']['area_db_ghz'])
        self.assertLess(better,original)
        self.assertGreater(graded(-9.,loss=4.)[0],original)
        self.assertAlmostEqual(sum(p['bands'][k]['area_db_ghz'] for k in 'ABCD'),
                               p['bands']['low']['area_db_ghz'])

    def test_populations_share_budget_and_reevaluate(self):
        with TemporaryDirectory() as tmp, patch('desktop.session.export_images'):
            root = Path(tmp)
            g,table,grid = tiny_setup(root)
            cfg = SearchConfig(enhancement='adaptive',target=TARGET,evaluation_budget=48,
                               genetic_population=6,dc_path_policy='connected')
            events = []
            run,summary = run_task(grid,F,cfg,RunControl(),events.append,geometry=g,
                                   table=table,output_root=root/'runs')
            coop = summary['learning']['cooperation']
            self.assertEqual(summary['evaluations'],48)
            self.assertEqual(set(coop['counts']),set(LABELS))
            self.assertEqual(sum(coop['counts'].values()),48)
            self.assertGreater(min(coop['counts'].values()),0)
            self.assertEqual(coop['exchanges'],1)
            self.assertEqual(len(summary['sampling']),2)
            rows = json.loads((run/PROCESS/'trials.json').read_text(encoding='utf8'))
            self.assertEqual({r['focus'] for r in rows if r['population']=='low'},set('ABCD'))
            manifest,_,freq,state = read_finished_run(run,None)
            self.assertEqual(manifest['cooperation']['migration_period'],40)
            self.assertEqual(len(freq),len(F)+2)
            for k in 'ABCD':
                with np.load(run/PROCESS/f'specialist_{k}.npz') as p:
                    np.testing.assert_array_equal(p['frequencies_ghz'],freq)
            self.assertIn('五种群',(run/'目标与参数说明.md').read_text(encoding='utf8'))
            self.assertEqual(state.current.step,summary['accepted_moves'])
            os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
            from desktop.app import QApplication, MainWindow
            app = QApplication.instance() or QApplication([])
            w = MainWindow(g,initial_grid=grid,table=table,automatic=True,output_root=root)
            try:
                w.open_finished_run(run)
                w._show_learning()
                app.processEvents()
                self.assertIn('精英交换 1 次',w.learning_detail.text())
                self.assertIn('0.5–2.5 GHz',w.learning_detail.text())
            finally:
                w.close()
