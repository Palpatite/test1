"""Run-local diagnostic, mutation, real PNGF resampling and GUI regression tests."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop.archive import discover, read_frame
from desktop.result_files import BEST, PROCESS
from desktop.session import RunControl, read_finished_run, run_task
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig
from optimization.online_learning import ACTIONS, Learner, bounds, diagnose, extra_frequency, guard_focus, priority
from tests.test_desktop_session import tiny_setup, FREQS


class LearningTests(unittest.TestCase):
    target = FilterTarget('bandpass',(7.,8.),((.5,6.),(9.,20.)))
    f = (.5,2.,4.,5.,6.,6.5,7.,8.,8.5,9.,13.,20.)

    def sample(self, reflection=-16., insertion=-1.2, peak=-6., edge=-14.):
        s = np.zeros((len(self.f),2,2),complex)
        s[:,0,0] = 10**(reflection/20)
        s[:,1,0] = 10**(np.array([-22,-24,-30,peak,edge,-8,insertion,insertion,-9,-22,-25,-30])/20)
        return s

    def test_stages_rebound_and_edges(self):
        for kwargs,stage in [({'insertion':-7},0),({'reflection':-10},1),({'peak':-25},2),
                             ({},3),({'peak':-25,'edge':-21},4)]:
            self.assertEqual(diagnose(self.f,self.sample(**kwargs),self.target)['stage'],stage)
        d = diagnose(self.f,self.sample(),self.target)
        self.assertEqual(d['ghz'],5.)
        self.assertEqual(d['edges'][0]['crossings']['-10'],6.)
        self.assertAlmostEqual(d['edges'][0]['slope'],12.8)
        self.assertEqual(d['edges'][1]['crossings']['-20'],9.)
        self.assertAlmostEqual(bounds(d,self.target)['loss'],1.5)
        self.assertAlmostEqual(bounds(d,self.target)['stop1'],-20.)
        for step in range(3):
            new = extra_frequency(self.f,self.sample(),self.target,step)
            self.assertNotIn(new,self.f)
            self.assertFalse(self.target.is_passband(new))

    def test_high_side_reference_points_to_correct_segment(self):
        d = diagnose(self.f,self.sample(),self.target)
        guard_focus(d,'reference_high_far',self.f,self.sample(),self.target)
        self.assertEqual((d['focus'],d['ghz']),('stop1',13.))
        guard_focus(d,'notch4',self.f,self.sample(),self.target)
        self.assertEqual((d['focus'],d['ghz']),('stop0',4.))

    def test_stop_immediately_after_recheck_keeps_same_mask(self):
        with TemporaryDirectory() as tmp,patch('desktop.session.export_images'):
            root = Path(tmp)
            g,table,grid = tiny_setup(root)
            control = RunControl()
            events = []
            def observe(event):
                if event['kind'] in ('snapshot','recheck'):
                    events.append(event['snapshot'])
                if event['kind']=='recheck':
                    control.stop()
            cfg = SearchConfig(enhancement='adaptive',evaluation_budget=45,genetic_population=5)
            run,end = run_task(grid,FREQS,cfg,control,observe,geometry=g,table=table,
                               output_root=root/'optimization_results')
            self.assertEqual(end['stop_reason'],'user_stop')
            self.assertEqual(end['evaluations'],20)
            self.assertEqual(events[-1].step,events[-2].step)
            np.testing.assert_array_equal(events[-1].mask,events[-2].mask)
            _,_,freq,session = read_finished_run(run,None)
            self.assertEqual(len(session.history),end['accepted_moves']+1)
            self.assertEqual(len(freq),len(FREQS)+1)

    def test_pass_before_stop_and_guard_first(self):
        def rank(loss,peak,stage):
            d = diagnose(self.f,self.sample(insertion=loss,peak=peak),self.target)
            return priority(d,dict(rank=(stage,0,0,0),mean_excess=0,floating_islands=0),self.target)
        self.assertLess(rank(-2.,-4.,1),rank(-6.,-30.,1))
        self.assertGreater(rank(-2.,-4.,2),rank(-6.,-30.,1))

    def test_rejected_credit_and_unlocked_edits(self):
        cells = [(r,c) for r,c in np.ndindex(10,10) if r and c]
        learner = Learner((10,10),cells,np.random.default_rng(5),[(9,9)])
        before = dict(costs=dict(loss=3.,s11=-10.))
        after = dict(costs=dict(loss=1.,s11=-8.))
        learner.learn(before,after,'pixel',[(9,9)],False,False)
        self.assertGreater(learner.arrays('loss')[1][1,24],0)
        self.assertLess(learner.arrays('s11')[1][1,24],0)
        self.assertEqual(learner.stale,1)
        for action in ACTIONS:
            if action=='lc':
                continue
            a = np.zeros((10,10),bool)
            learner.change(a,action,(1,1),~a)
            self.assertFalse(a[:,0].any() or a[0].any())

    def test_real_sampling_archive_and_replay(self):
        with TemporaryDirectory() as tmp, patch('desktop.session.export_images'):
            root = Path(tmp)
            g,table,grid = tiny_setup(root)
            events = []
            cfg = SearchConfig(enhancement='adaptive',evaluation_budget=45,genetic_population=5)
            run,end = run_task(grid,FREQS,cfg,RunControl(),events.append,geometry=g,
                               table=table,output_root=root/'optimization_results')
            self.assertEqual(len(end['sampling']),2)
            self.assertEqual(sum(e['kind']=='snapshot' for e in events),1+end['accepted_moves'])
            self.assertEqual(sum(e['kind']=='recheck' for e in events),2)
            _,_,freq,session = read_finished_run(run,None)
            self.assertEqual(len(freq),len(FREQS)+2)
            self.assertEqual(session.current.step,end['accepted_moves'])
            with np.load(run/PROCESS/'pareto_front.npz') as data:
                self.assertEqual(data['scattering'].shape[1],len(freq))
            from simulation.mom_global_pngf import Store
            from optimization.mom_pixel_updates import PixelNetwork
            with np.load(run/BEST/'best.npz') as data:
                network = PixelNetwork(Store(table,g),np.asarray(freq)*1e9,data['mask'])
                expected = network.current_result()
                del network
                np.testing.assert_allclose(data['scattering'],expected,atol=1e-7)
            with patch('desktop.archive.load_geometry',return_value=g):
                records,errors = discover(root)
            self.assertFalse(errors)
            for s in session.history:
                frame = read_frame(records[0],records[0].step(s.step))
                np.testing.assert_array_equal(frame.frequency,s.metrics['sample_ghz'])
            self.assertEqual(json.loads((run/PROCESS/'learning.json').read_text(encoding='utf8'))['sampling'],end['sampling'])
            os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
            from desktop.app import QApplication, MainWindow
            app = QApplication.instance() or QApplication([])
            window = MainWindow(g,initial_grid=grid,table=table,automatic=True,output_root=root)
            try:
                window._state('initializing')
                for event in events:
                    window._event(event)
                window.heat.setChecked(True)
                window._show_learning()
                app.processEvents()
                self.assertEqual(window.boards[1].heat_image.image.shape,(5,5,4))
                self.assertIn('新增采样',window.learning_detail.text())
                self.assertEqual(len(window.curve.data[0][0]),len(freq))
                self.assertEqual(window.history.topLevelItemCount(),1+end['accepted_moves'])
            finally:
                window.close()
