import unittest

import numpy as np

from geometry.corner_bank import (LIMITS, START,
                                  make_bank, model_settings, variant)
from geometry.four_corner_lc import SOURCE
from optimization.corner_moves import (CornerMoves, CornerState, change, corner_for,
                                       focus, region_trial, window_metrics)
from simulation.corner_bank import CACHE, SEED, OUT, FREQ
from simulation.hybrid_pngf import CACHE as UPPER, Table, response
from simulation.corner_search_model import CornerModel


class Dense(Table):
    def __init__(self):
        rng = np.random.default_rng(345)
        a = rng.normal(size=(30,30))+1j*rng.normal(size=(30,30))
        self.array = 35*np.eye(30)+a+a.T
        self.incident = self.array[2:,:2]
        self.observe = self.array[:2,2:]
        self.background = self.array[:2,:2]


class CornerTests(unittest.TestCase):
    def test_winding_replacement_and_reverse(self):
        table = Dense()
        original = np.arange(17)
        state = CornerState(table,original)
        for ids in (np.arange(3,22),np.array([25,17,14,9,3,18,24]),original):
            before = state.scattering.copy()
            trial = state.propose(ids)
            self.assertEqual(trial.kind,'replace')
            np.testing.assert_equal(before,state.scattering)
            expected = response(table,ids)
            np.testing.assert_allclose(trial.scattering,expected,atol=1e-11)
            state.commit(trial)
            np.testing.assert_allclose(state.scattering,expected,atol=1e-11)
            with self.assertRaises(ValueError):
                state.commit(trial)

    def test_every_coordinate_is_reachable(self):
        moves = CornerMoves(np.random.default_rng(3))
        steps = list(moves.interleave([((14,9),)]*80,START))
        self.assertEqual([corner_for(i) for ((r,i),) in steps if r==-1][:4],
                         ['UR','LR','UL','LL'])
        states = [change(START,(i,)) for ((r,i),) in steps if r==-1]
        for j,n in enumerate(LIMITS):
            self.assertEqual({s[j] for s in [START]+states},set(range(n)))

    def test_guard(self):
        freq = np.array([4.,5.,5.5,6.,11.,11.5,12.,12.5,16.,16.5,17.])
        s = np.zeros((len(freq),2,2),complex)
        s[:,1,0] = 10**(np.array([-25.,-19.,-19.,-19.,-21.,-21.,-21.,-11.,-12.,-12.,-12.])/20)
        initial = dict(worst_s11_db=-14.,worst_pass_s21_db=-3.,s21_4ghz_db=-25.,
                       feasible=False,total=0.,score=0.)
        focus(initial,freq,s)
        self.assertAlmostEqual(initial['window_cost'],.25*(1+64))
        s[7,1,0] *= 1.1
        trial = dict(initial,worst_s11_db=-13.,worst_pass_s21_db=-3.2)
        focus(trial,freq,s,initial)
        self.assertCountEqual(trial['corner_guard'],['worst_s11_db','worst_pass_s21_db','s21_12_5_db'])

    def test_split_window_peak_and_floor(self):
        f = [4.,5.,5.5,6.,11.,16.]
        def score(values):
            return dict(corner_windows=window_metrics(f,np.array(values)),corner_guard=[])
        start = score([-24.,-17.,-22.,-14.,-22.,-18.])
        right = start['corner_windows']['UR']
        self.assertEqual((right['minimum_ghz'],right['peak_ghz']),(5.5,6.))
        self.assertAlmostEqual(right['cost'],(36+15)/2)
        trial = score([-20.,-20.,-23.,-13.,-22.,-18.])
        self.assertEqual(region_trial(99,start,trial),dict(corner='UR',peak_change_db=1.))
        region_trial(80,start,trial)
        self.assertEqual(trial['corner_guard'],['UR_peak'])
        with self.assertRaisesRegex(ValueError,'Missing LR'):
            window_metrics(f[:-1],np.zeros(5))

    def test_compensating_pixel_only_offered_at_start(self):
        moves = CornerMoves(np.random.default_rng(3),[(2,(11,17))])
        first = next(moves.interleave([((6,8),)],START))
        self.assertEqual(first,((-1,2),(11,17)))
        self.assertNotEqual(next(moves.interleave([((6,8),)],START)),first)

    @unittest.skipUnless(SOURCE and (UPPER/'manifest.json').exists(),'needs archived geometry')
    def test_mesh_and_export(self):
        bank = make_bank()
        settings = model_settings(bank,START)
        model = CornerModel(settings)
        model.topology(bank.g).validate(bank.initial)
        if (OUT/'samples.npz').exists():
            with np.load(OUT/'samples.npz') as data:
                on = bank.active(bank.initial,START)
                rect = bank.layout.rectangles_m[on]
                self.assertEqual(set(map(tuple,np.round(rect,12))),set(map(tuple,np.round(data['panels_m'],12))))
        for i in range(4):
            state = (i,i%2,i%3,i, 3-i,i%3,(i+1)%3,5-i, i%3,3*i)
            self.assertGreaterEqual(bank.check(bank.initial,state),3-1e-6)
            v = variant(settings,state)
            self.assertEqual(variant(v,START),settings)
            on = bank.active(bank.initial,state)
            rect = bank.layout.rectangles_m[on & np.logical_or.reduce(bank.slots)]*1000
            drawing = np.array(v['lc_mm'])
            self.assertAlmostEqual(np.prod(rect[:,1::2]-rect[:,::2],1).sum(),
                                   np.prod(drawing[:,1::2]-drawing[:,::2],1).sum(),places=9)

    @unittest.skipUnless(SEED.exists() and (CACHE/'verification.json').exists(),'needs finished bank')
    def test_seed_and_reload(self):
        from desktop.model_selection import resolve_model
        from geometry.pixel_design import load_geometry, ROOT
        g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        model = resolve_model(SEED,g)
        model.check_cache(g)
        with np.load(SEED) as data,model.open_store(CACHE,g) as store:
            np.testing.assert_array_equal(data['frequencies_ghz'],FREQ)
            self.assertEqual(store.selected,START)
            mask = data['mask']
            ids = store.ids(mask)
            t = store.port_table(4e9)
            np.testing.assert_allclose(response(t,ids),data['scattering'][FREQ.index(4)],atol=2e-6)
            with self.assertRaises(ValueError):
                store.ids(mask | store.bank.reserved)
