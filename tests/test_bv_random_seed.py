"""Geometry and data-safety checks for dispersed random BV seeds."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import label

from desktop.session import load_mask
from geometry.pixel_design import ROOT,load_geometry
from geometry.mom_layout import build_layout
from optimization.pixel_topology import PixelTopology
from optimization.bv_random_seed import PROFILES,make_seed,save_seed


class DispersedBVSeedTests(unittest.TestCase):
    def test_all_profiles_counts_spacing_and_signal_attachment(self):
        for index,(_,config,_) in enumerate(PROFILES):
            g = load_geometry(ROOT/'config'/config)
            topology = PixelTopology.from_layout(build_layout(g),True)
            region = g['optimization_region']
            for count in (1,2,4):
                with self.subTest(profile=config,count=count):
                    mask,vias,info = make_seed(g,1729+index*10+count,count)
                    self.assertTrue(topology.validate(mask).connected)
                    self.assertEqual(len(vias),count)
                    self.assertFalse(info['cleanup'])
                    labs,_ = label(mask)
                    main = set(labs.ravel()[list(topology.left)]) & set(labs.ravel()[list(topology.right)])-{0}
                    for via in vias:
                        self.assertIn(labs[via['anchor_row'],via['anchor_column']],main)
                        x0,x1,y0,y1 = via['contact_mm']
                        self.assertTrue(region['x_min']<x0<x1<region['x_max'])
                        self.assertTrue(region['y_min']<y0<y1<region['y_max'])
                        np.testing.assert_allclose([x1-x0,y1-y0],[.072,.102],atol=1e-12)
                    for i,a in enumerate(vias):
                        for b in vias[i+1:]:
                            self.assertGreaterEqual(np.linalg.norm(np.array(a['centre_mm'])-b['centre_mm'])+1e-12,
                                                    info['minimum_BV_centre_spacing_mm'])
                    quadrants = {v['quadrant'] for v in vias}
                    if count==4:
                        self.assertEqual(quadrants,{0,1,2,3})
                    if count==2:
                        self.assertIn(quadrants,({0,3},{1,2}))

    def test_reproducible_and_distinct_random_draws(self):
        g = load_geometry()
        a,av,ai = make_seed(g,42,4)
        b,bv,bi = make_seed(g,42,4)
        c,_,_ = make_seed(g,43,4)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(av,bv)
        self.assertEqual(ai,bi)
        self.assertFalse(np.array_equal(a,c))

    def test_exports_coordinates_and_cannot_use_single_bv_solver(self):
        g = load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        with TemporaryDirectory() as temp:
            out = Path(temp)/'seed'
            data = save_seed(g,out,42,4)
            self.assertEqual(data['model_settings']['via_count'],4)
            self.assertFalse(data['model_settings']['solver_ready'])
            self.assertTrue((out/'layout.png').is_file())
            with (out/'bv_contacts.csv').open(encoding='utf-8') as f:
                self.assertEqual(len(list(csv.DictReader(f))),4)
            self.assertFalse(list(out.glob('s_parameters*')))
            for supported in ((),('backside_via','non_grid_M1_contact')):
                with self.assertRaises(ValueError):
                    load_mask(out/'grid.json',(25,25),g,supported_model_features=supported)
            self.assertEqual(json.loads((out/'grid.json').read_text(encoding='utf-8')),data)
            with self.assertRaises(FileExistsError):
                save_seed(g,out,42,4)

    def test_invalid_inputs_fail_immediately(self):
        for kwargs in (dict(count=3),dict(count=1,density=1),dict(count=2,max_attempts=0)):
            with self.assertRaises(ValueError):
                make_seed(load_geometry(),42,**kwargs)
