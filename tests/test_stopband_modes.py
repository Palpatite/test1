"""Stopband scalar directions, fixed-start protection and all search entry points."""
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np

from optimization.mom_search import assess,SearchConfig,protection_limits,violates_protection
from optimization.genetic import BottleneckWatch
from optimization.filter_target import FilterTarget
from desktop.result_files import algorithm_folder,save_target_description


class StopbandModeTests(unittest.TestCase):
    def sample(self,pass11=-20,pass21=-3,stop21=-25,stop11=-20):
        from tests.test_scoring_modes import response
        a=response(pass11,pass21,stop21);a[2:,0,0]=10**(stop11/20)
        return a

    def metrics(self,data,mode):
        from tests.test_mom_search import FREQS,TOPO,base_mask
        return assess(FREQS,data,TOPO.inspect(base_mask()),.1,scoring_mode=mode)

    def test_directions_and_bottleneck_monitor(self):
        from tests.test_mom_search import FREQS
        for mode,changed in (('stop_s21',self.sample(stop21=-30)),('stop_s11',self.sample(stop11=-10))):
            base=self.metrics(self.sample(),mode);new=self.metrics(changed,mode)
            self.assertLess(new['total'],base['total'])
            watch=BottleneckWatch(FREQS,self.sample(),scoring_mode=mode)
            watch.update(changed,5)
            self.assertEqual(watch.last,5)
            self.assertEqual(watch.frequencies,[10,20])

    def test_all_algorithms_accept_improvement_and_reject_other_metric_damage(self):
        from tests.test_single_metric_guards import SingleMetricGuardTests
        runner=SingleMetricGuardTests()
        for mode,good,bad in (
            ('stop_s21',self.sample(stop21=-30),self.sample(pass11=-10,stop21=-30)),
            ('stop_s11',self.sample(stop11=-10),self.sample(stop11=-10,stop21=-20))):
            for algorithm in ('none','tabu','anneal','genetic','nsga2','map_elites','paper_ga'):
                with self.subTest(mode=mode,algorithm=algorithm):
                    self.assertGreater(runner.run_candidate(mode,good,algorithm=algorithm)['accepted_moves'],0)
                    protected=runner.run_candidate(mode,bad,algorithm=algorithm)
                    self.assertEqual(protected['accepted_moves'],0)
                    self.assertTrue(protected['history'][0]['guard_rejection'])
                    self.assertGreater(runner.run_candidate(mode,bad,False,algorithm)['accepted_moves'],0)

    def test_stop_s21_protects_reflection_as_well_as_passband(self):
        config=SearchConfig(scoring_mode='stop_s21',protect_other_metrics=True)
        limits=protection_limits(self.metrics(self.sample(),'stop_s21'),config)
        for data in (self.sample(stop11=-30,stop21=-30),self.sample(pass21=-4,stop21=-30)):
            self.assertTrue(violates_protection(self.metrics(data,'stop_s21'),config,limits))

    def test_two_stopbands_and_transition_exclusion(self):
        from tests.test_mom_search import TOPO,base_mask
        t=FilterTarget('bandpass',(8,9),((.5,6.8),(10.2,20)))
        f=(.5,6.8,7,8,9,10,10.2,20)
        s=np.full((8,2,2),.1,complex)
        s[:,0,0]=10**(np.array([-3,-4,-90,-20,-20,-80,-5,-40])/20)
        m=assess(f,s,TOPO.inspect(base_mask()),0,target=t,scoring_mode='stop_s11')
        self.assertAlmostEqual(m['score'],40)
        self.assertEqual(m['lowest_stop_s11_frequency_ghz'],20)
        self.assertEqual(BottleneckWatch(f,s,target=t,scoring_mode='stop_s11').frequencies,[.5,6.8,10.2,20])

    def test_saved_mode_names_and_rules(self):
        from dataclasses import asdict
        from tests.test_mom_search import FREQS
        for mode in ('stop_s11','stop_s21'):
            c=SearchConfig(scoring_mode=mode,protect_other_metrics=True)
            self.assertIn('仅阻带'+('S11' if mode.endswith('s11') else 'S21'),algorithm_folder(c))
            with TemporaryDirectory() as temp:
                save_target_description(Path(temp),dict(config=asdict(c),frequencies_ghz=FREQS),{})
                saved=json.loads((Path(temp)/'optimization_target.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['scoring_mode'],mode)
                self.assertTrue(saved['protect_other_metrics'])
