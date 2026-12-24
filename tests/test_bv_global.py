"""Fixed BV full-area cache, direct solution and existing search integration."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from geometry.pixel_design import ROOT, load_geometry
from geometry.backside_via import selected_layout
from simulation.bv_global_pngf import build, model_settings, BVStore
from simulation.bv_search_model import FixedBVModel
from simulation.bv_peec import BVNetwork
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import SearchConfig
from optimization.filter_target import FilterTarget
from desktop.session import load_mask, run_task, RunControl, best_checkpoint


class BVGlobalTests(unittest.TestCase):
    def setUp(self):
        self.g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        self.g.update(rows_y=7, columns_x=7)
        p = self.g['pixel_size']
        self.g['optimization_region'] = dict(x_min=0, x_max=7*p, y_min=-3.5*p, y_max=3.5*p)
        via = json.loads((ROOT/'config/bv_stadium_41x40.json').read_text(encoding='utf-8'))
        via.update(anchor_row=3, anchor_column=3)
        self.model = FixedBVModel(model_settings(self.g, via))
        self.mask = np.zeros((7,7), bool)
        self.mask[3] = True
        self.config = SearchConfig(target=FilterTarget('bandpass',(8,9),((.5,6.8),(10.2,20))),
                                   dc_path_policy='connected', evaluation_budget=2)

    def test_ground_attachment_and_fixed_contact(self):
        topology = self.model.topology(self.g)
        self.assertTrue(topology.validate(self.mask).signal_ground_connected)
        self.assertIn((3,3), self.model.locked_cells(self.g))
        detached = np.zeros_like(self.mask)
        detached[1] = True
        self.assertFalse(topology.inspect(detached).valid)
        self.model.validate_config(self.config)
        for policy in ('connected','disconnected','unrestricted','auto'):
            self.model.validate_config(SearchConfig(dc_path_policy=policy))

    def test_fixed_bv_random_generation_respects_explicit_path_policy(self):
        from dataclasses import replace
        with TemporaryDirectory() as temp:
            for number,requirement in enumerate((True,False,None)):
                path=self.model.generate_seed(self.g,Path(temp)/str(number),seed=42+number,
                                              require_connected=requirement)
                data=json.loads(path.read_text(encoding='utf-8'))
                result=replace(self.model.topology(self.g),require_connected=requirement).validate(data['grid'])
                if requirement is not None:
                    self.assertEqual(result.connected,requirement)

    def test_full_area_direct_low_rank_and_identity(self):
        with TemporaryDirectory() as temp:
            build(temp,self.g,self.model.settings)
            with BVStore(temp,self.g,self.model.settings) as store:
                network = PixelNetwork(store,[.5e9,8.5e9,20e9],self.mask)
                for cell in ((2,3),(2,2),(4,3)):
                    proposal = network.propose_flip(*cell)
                    direct = BVNetwork(selected_layout(store.layout,proposal[0]),self.g,store.spec,
                                       self.model.settings['centre_mm'],4.1e7,allow_signal_ground=True)
                    expected = [direct.solve(f)[0] for f in (.5e9,8.5e9,20e9)]
                    np.testing.assert_allclose(network.result(proposal),expected,atol=1e-9,rtol=0)
                    network.accept(proposal)
                self.assertEqual(store.fixed[-1],len(store.r)-1)
                self.assertTrue(np.all(np.isfinite(network.current_result())))
            changed = copy.deepcopy(self.model.settings)
            changed['conductivity_S_m'] *= .9
            with self.assertRaisesRegex(ValueError,'fingerprint'):
                BVStore(temp,self.g,changed)

    def test_real_session_exports_features_and_preserves_initial(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            table = root/'table'
            build(table,self.g,self.model.settings)
            grid = root/'grid.json'
            grid.write_text(json.dumps(dict(grid=self.mask.astype(int).tolist(),
                requires_model_features=list(self.model.features),model_settings=self.model.settings)),encoding='utf-8')
            with self.assertRaises(ValueError):
                load_mask(grid,self.mask.shape)
            events = []
            run, end = run_task(grid,[.5,6.8,8,8.5,9,10.2,20],self.config,RunControl(),events.append,
                output_root=root/'runs',geometry=self.g,table=table,model=self.model,cells=((2,3),(4,3)))
            self.assertGreater(end['evaluations'],0)
            saved = best_checkpoint(run)
            with self.assertRaises(ValueError):
                load_mask(saved,self.mask.shape)
            loaded = load_mask(saved,self.mask.shape,supported_model_features=self.model.features)
            self.assertEqual(loaded.shape,self.mask.shape)
            manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['model_settings'],self.model.settings)
            self.assertTrue(list(run.rglob('s_parameters.csv')))
            self.assertTrue(any(e['kind']=='finished' for e in events))

