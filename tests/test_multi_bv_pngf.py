"""Multi-BV matrix coupling, persistent cache and independent reassembly checks."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from geometry.backside_via import Stadium,selected_layout
from geometry.pixel_design import ROOT,load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from simulation.bv_peec import BVNetwork
from simulation.multi_bv_pngf import (MultiBVNetwork,MultiBVStore,candidate_layout,build,
    settings_from_seed,mutual_inductance)
from simulation.prepare_bv_library import verify


class MultiBVTests(unittest.TestCase):
    def setUp(self):
        self.g=load_geometry(ROOT/'config/pixel_geometry_100um_25x25.json')
        self.g.update(rows_y=9,columns_x=9)
        self.g['optimization_region']=dict(x_min=0,x_max=.9,y_min=-.45,y_max=.45)
        self.spec=Stadium()

    def settings(self,count):
        points=((.25,-.2),(.65,.2),(.65,-.2),(.25,.2))[:count]
        data=dict(geometry=self.g,model_settings=dict(kind='positioned_stadium_bv_seed',
            via_dimensions=asdict(self.spec),via_count=count,vias=[dict(centre_mm=list(p)) for p in points]))
        return settings_from_seed(data,dict(separate_wall_plating_enabled=False,
            substrate_thickness_um=100,conductivity_S_m=4.1e7,source_files={}))

    def test_single_bv_backward_physical_equivalence(self):
        settings=self.settings(1)
        layout=candidate_layout(self.g,self.spec,settings['centres_mm'])
        old=BVNetwork(layout,self.g,self.spec,settings['centres_mm'][0],4.1e7,allow_signal_ground=True)
        new=MultiBVNetwork(layout,self.g,settings)
        for frequency in (.5e9,8.5e9,20e9):
            np.testing.assert_allclose(new.impedance(frequency),old.impedance(frequency),atol=1e-9,rtol=1e-10)
            np.testing.assert_allclose(new.solve(frequency),old.solve(frequency)[0],atol=1e-10,rtol=0)

    def test_two_and_four_cached_flips_and_mutual_terms(self):
        for count in (2,4):
            with self.subTest(count=count),TemporaryDirectory() as temp:
                settings=self.settings(count)
                manifest=build(temp,self.g,settings)
                self.assertTrue(manifest['includes_via_mutual_inductance'])
                with MultiBVStore(temp,self.g,settings) as store:
                    mask=np.ones((9,9),bool)
                    network=PixelNetwork(store,[.5e9,8.5e9,20e9],mask)
                    for cell in ((0,0),(8,8),(0,0)):
                        proposal=network.propose_flip(*cell)
                        direct=MultiBVNetwork(selected_layout(store.layout,proposal[0]),self.g,settings)
                        expected=np.asarray([direct.solve(f) for f in (.5e9,8.5e9,20e9)])
                        np.testing.assert_allclose(network.result(proposal),expected,atol=1e-9,rtol=0)
                        self.assertTrue(np.all(np.linalg.svd(expected,compute_uv=False)<=1+1e-6))
                        np.testing.assert_allclose(expected,expected.transpose(0,2,1),atol=1e-9,rtol=0)
                        network.accept(proposal)
                    self.assertGreater(abs(store.e[-1,-2]),0)
                    self.assertGreater(store.l[-1,-2],0)
                    self.assertTrue(np.all(np.linalg.eigvalsh(direct.via_l)>0))
                moved=copy.deepcopy(settings)
                moved['centres_mm'][0][0]+=.01
                with self.assertRaisesRegex(ValueError,'fingerprint'):
                    MultiBVStore(temp,self.g,moved)

    def test_mutual_decay_and_translation(self):
        near=mutual_inductance(self.spec,.0001,[0,0],[.4,0])
        far=mutual_inductance(self.spec,.0001,[0,0],[.8,0])
        self.assertTrue(0<far<near<mutual_inductance(self.spec,.0001,[0,0],[0,0]))
        self.assertAlmostEqual(near,mutual_inductance(self.spec,.0001,[1,2],[1.4,2]),places=20)

    def test_exact_reuse_of_unchanged_planar_branches(self):
        from simulation.mom_global_pngf import build as build_planar
        from simulation.mom_device import impedance_at
        with TemporaryDirectory() as temp:
            planar=Path(temp)/'planar'
            build_planar(planar,self.g)
            for count in (1,2,4):
                settings=self.settings(count)
                out=Path(temp)/f'bv{count}'
                with patch('simulation.mom_global_pngf.table_directory',return_value=planar):
                    manifest=build(out,self.g,settings)
                self.assertGreater(manifest['reused_planar_branches'],0)
                self.assertGreater(manifest['reintegrated_planar_branches'],0)
                with MultiBVStore(out,self.g,settings) as store:
                    direct=MultiBVNetwork(store.layout,self.g,settings)
                    for frequency in (.5e9,8.5e9,20e9):
                        ids=np.arange(len(store.r))
                        cached=store.port_table(frequency).raw(ids,ids)
                        # Near-zero mutual entries have cancellation-sensitive relative errors.
                        # Bound the complete operator residual and the resulting observable S.
                        expected=direct.impedance(frequency)
                        self.assertLess(np.linalg.norm(cached-expected,np.inf)/np.linalg.norm(expected,np.inf),1e-8)
                        np.testing.assert_allclose(PixelNetwork(store,[frequency],np.ones((9,9),bool)).current_result()[0],
                                                   direct.solve(frequency),atol=1e-8,rtol=0)

    def test_real_cache_verification_and_reuse(self):
        with TemporaryDirectory() as temp:
            settings=self.settings(4)
            first=build(temp,self.g,settings)
            second=build(temp,self.g,settings)
            self.assertEqual(first,second)
            result=verify(temp,self.g,settings,np.ones((9,9),bool))
            self.assertTrue(result['validated'])
            self.assertFalse(result['ads_validated'])
            self.assertTrue((Path(temp)/'verification_samples.npz').is_file())

    def test_contact_outside_or_overlap_rejected(self):
        settings=self.settings(1)
        data=dict(geometry=self.g,model_settings=dict(kind='positioned_stadium_bv_seed',
            via_dimensions=asdict(self.spec),via_count=2,vias=[dict(centre_mm=[.25,0])]*2))
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            settings_from_seed(data,{})

    def test_fresh_rebuild_preserves_verified_cache(self):
        with TemporaryDirectory() as temp:
            settings=self.settings(2)
            first=build(temp,self.g,settings)
            fresh=build(temp,self.g,settings,reuse_planar=False,force=True)
            self.assertEqual(first['identity'],fresh['identity'])
            result=verify(temp,self.g,settings,np.ones((9,9),bool))
            (Path(temp)/'verification.json').write_text(json.dumps(result),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'verified'):
                build(temp,self.g,settings,force=True)
