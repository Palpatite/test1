import unittest

import numpy as np

from geometry.four_corner_lc import SOURCE, build, verify
from simulation.four_corner_trial import controls, projected, selection, sweep
from simulation.hybrid_pngf import CACHE
from simulation.mom_device import potential


class FourCorners(unittest.TestCase):
    def test_nested_constraints_equal_direct_solves(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
        z = 120*np.eye(16)+a+a.T
        ids = np.array([12,5,9,6,13,2,7,8])
        offsets = np.array([0,2,3,4,7,8])
        levels = ((0,1,2),(0,1),(0,1),(0,1))
        counts, data = sweep(projected(z.copy(),ids),offsets,levels=levels)
        self.assertEqual(len(data),24)
        for row,sample in zip(counts,data):
            keep = np.ones(16,bool)
            for first,num in zip([0,2,3,4],row):
                keep[ids[offsets[first]:offsets[first+num]]] = False
            direct = np.eye(2)-100*np.linalg.inv(z[np.ix_(keep,keep)])[:2,:2]
            np.testing.assert_allclose(sample,direct,atol=1e-12)

    def test_threaded_potential(self):
        x = np.arange(135)*12.
        y = x%31
        r = np.column_stack((x,x+7,y,y+9))*1e-6
        args = (r,100e-6,9.7,.001,3)
        np.testing.assert_allclose(potential(*args,workers=2),potential(*args),rtol=1e-8)

    @unittest.skipUnless(SOURCE and (CACHE/'manifest.json').exists(),'requires local twin LC model')
    def test_corners_isolated_and_through_path_retained(self):
        _,s,layout,mask,_,draws,slots = build()
        self.assertEqual(mask.shape,(41,40))
        self.assertEqual(len(s['centres_mm']),6)
        self.assertEqual(len(controls(layout,draws)[1]),34)
        active,removed = selection(layout,draws,(12,12,5,5))
        self.assertEqual(len(removed),34)
        self.assertGreaterEqual(verify(layout,s['centres_mm'],slots,active),3-1e-6)
