"""Unified ordinary/BV selection, topology, real search and result round trips."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

from desktop.model_selection import resolve_model
from desktop.session import run_task,RunControl,best_checkpoint,read_finished_run
from geometry.pixel_design import export,load_geometry,ROOT
from optimization.mom_search import SearchConfig
from simulation.multi_bv_pngf import build,table_directory,FEATURES,fingerprint
from simulation.positioned_bv_model import PositionedBVModel,PositionedTopology
from simulation.prepare_bv_library import verify


class DesktopBVModelTests(unittest.TestCase):
    def setUp(self):
        from tests.test_multi_bv_pngf import MultiBVTests
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.patch=patch('simulation.multi_bv_pngf.ROOT',self.root)
        self.patch.start();self.addCleanup(self.patch.stop)
        fixture=MultiBVTests();fixture.setUp()
        self.g=fixture.g;self.settings=fixture.settings(2)
        self.model=PositionedBVModel(self.settings)
        self.mask=np.ones((9,9),bool)
        self.table=table_directory(self.g,self.settings)
        build(self.table,self.g,self.settings)
        result=verify(self.table,self.g,self.settings,self.mask)
        (self.table/'verification.json').write_text(json.dumps(result),encoding='utf-8')
        self.grid=self.root/'bv/grid.json'
        self.grid.parent.mkdir()
        self.grid.write_text(json.dumps(dict(grid=self.mask.astype(int).tolist(),geometry=self.g,
            requires_model_features=list(FEATURES),model_settings=self.settings)),encoding='utf-8')
        self.plain=self.root/'plain'
        export(self.g,self.mask.astype(int).tolist(),self.plain)

    def test_model_detection_and_missing_physical_metadata_rejected(self):
        self.assertIsNone(resolve_model(self.plain/'grid.json',self.g))
        model=resolve_model(self.grid,self.g)
        self.assertEqual(model.settings,self.settings)
        model.check_cache(self.g)
        broken=self.root/'bad.json'
        broken.write_text(json.dumps(dict(grid=self.mask.tolist(),requires_model_features=list(FEATURES))),encoding='utf-8')
        with self.assertRaises(ValueError): resolve_model(broken,self.g)
        wrong=dict(self.g,pixel_size=.05)
        with self.assertRaises(ValueError): resolve_model(self.grid,wrong)
        (self.table/'verification.json').unlink()
        with self.assertRaises(ValueError): model.check_cache(self.g)

    def test_backside_ground_never_counts_as_m1_connection(self):
        topology=PositionedTopology((7,7),(7,),(41,),False,((9,),(39,)))
        mask=np.zeros((7,7),bool);mask[1]=True;mask[5]=True
        result=topology.validate(mask)
        self.assertFalse(result.connected)
        self.assertTrue(result.signal_ground_connected)
        disconnected_bv=PositionedTopology((7,7),(7,),(41,),False,((9,),(24,)))
        self.assertFalse(disconnected_bv.inspect(mask).valid)

    def test_random_generation_keeps_bv_positions_and_path_choice(self):
        from dataclasses import replace
        for number,requirement in enumerate((True,False,None)):
            path=self.model.generate_seed(self.g,self.root/f'random{number}',seed=105+number,
                                          require_connected=requirement)
            data=json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(data['model_settings'],self.settings)
            result=replace(self.model.topology(self.g),require_connected=requirement).validate(data['grid'])
            if requirement is not None: self.assertEqual(result.connected,requirement)

    def test_real_run_export_and_checkpoints_keep_bv_model(self):
        directory,summary=run_task(self.grid,(.5,8,10,20),SearchConfig(evaluation_budget=2),
            RunControl(),lambda _:None,geometry=self.g,model=self.model,
            output_root=self.root/'runs_BV',cells=((0,0),(8,8)))
        self.assertEqual(summary['evaluations'],2)
        self.assertIn('_2个BV__',directory.name)
        best=best_checkpoint(directory)
        self.assertEqual(resolve_model(best,self.g).settings,self.settings)
        manifest,_,_,_=read_finished_run(directory,(9,9),self.g)
        self.assertEqual(manifest['model_settings'],self.settings)
        generated=list(directory.rglob('bv_contacts.csv'))
        self.assertTrue(generated)
        self.assertTrue(list(directory.rglob('s_parameters.csv')))
        exported=next(directory.rglob('grid.json'))
        self.assertEqual(resolve_model(exported,self.g).settings,self.settings)
        accepted=next(directory.rglob('accepted_00000.npz'))
        self.assertEqual(resolve_model(accepted,self.g).settings,self.settings)

    def test_gui_switches_both_ways_and_actual_worker_uses_bv(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtWidgets import QApplication
        from PySide6.QtTest import QTest
        from desktop.app import MainWindow
        from simulation.mom_global_pngf import build as planar_build
        app=QApplication.instance() or QApplication([])
        planar=self.root/'planar';planar_build(planar,self.g)
        window=MainWindow(self.g,initial_grid=self.plain/'grid.json',table=planar,output_root=self.root/'runs')
        try:
            self.assertIsNone(window.worker)
            self.assertIsNone(window.model)
            window._set_initial_grid(self.grid)
            self.assertEqual(window.model.settings,self.settings)
            self.assertEqual(window.table_path,self.table)
            self.assertEqual(window.result_root,self.root/'runs_BV')
            self.assertEqual(len(window.boards[1].bv_items),6)
            self.assertIn('BV=2',window.windowTitle())
            window.budget.setValue(2)
            window._set_frequencies((.5, 8, 10, 20))
            window.method.setCurrentIndex(window.method.findData('none'))
            with patch('desktop.session.export_images'):
                window._start()
                deadline=time.monotonic()+45
                while window.worker is not None and time.monotonic()<deadline:
                    app.processEvents();QTest.qWait(10)
            self.assertIsNone(window.worker)
            self.assertEqual(window.run_state,'finished',window.state.text())
            self.assertIsNotNone(window.session.best)
            manifest=json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['model_identity'],fingerprint(self.g,self.settings))
            window.open_finished_run(window.run_directory)
            self.assertEqual(window.model.settings,self.settings)
            disconnected=self.model.generate_seed(self.g,self.root/'disconnected',seed=106,require_connected=False)
            window._set_initial_grid(disconnected)
            window.connection.setCurrentIndex(window.connection.findData('disconnected'))
            with patch('desktop.session.export_images'):
                window._start()
                deadline=time.monotonic()+45
                while window.worker is not None and time.monotonic()<deadline:
                    app.processEvents();QTest.qWait(10)
            self.assertIsNone(window.worker)
            self.assertEqual(window.run_state,'finished',window.state.text())
            self.assertFalse(window.session.best.metrics['connected'])
            manifest=json.loads((window.run_directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['config']['dc_path_policy'],'disconnected')
            window._set_initial_grid(self.plain/'grid.json')
            self.assertIsNone(window.model)
            self.assertEqual(window.table_path,planar)
            self.assertEqual(window.result_root,self.root/'runs')
            self.assertEqual(len(window.boards[1].bv_items),0)
        finally:
            if window.worker is not None:
                window.worker.control.stop();window.worker.wait(15000)
            window.close()
