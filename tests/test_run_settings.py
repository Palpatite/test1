"""Explicit topology choices and reproducible per-run parameter descriptions."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from desktop.result_files import save_target_description
from desktop.session import RunControl, run_task
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig, search
from optimization.pixel_topology import PixelTopology, connection_requirement, path_policy
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS, SyntheticOracle


class RunSettingsTests(unittest.TestCase):
    def test_explicit_choices_override_every_filter_type_and_validate(self):
        for kind in ('lowpass', 'bandpass', 'highpass'):
            for policy, required in (('connected', True), ('disconnected', False), ('unrestricted', None)):
                self.assertIs(connection_requirement(kind, policy), required)
                self.assertEqual(path_policy(kind, policy), policy)
        self.assertIs(connection_requirement('lowpass'), True)
        self.assertIs(connection_requirement('bandpass'), False)
        self.assertIsNone(connection_requirement('bandpass', has_bv=True))
        self.assertEqual(path_policy('bandpass', has_bv=True), 'unrestricted')
        self.assertFalse(connection_requirement('bandpass', 'disconnected', has_bv=True))
        self.assertIsNone(connection_requirement('highpass'))
        with self.assertRaises(ValueError):
            SearchConfig(dc_path_policy='typo')

    def test_disconnected_choice_rejects_bridge_before_solver_unrestricted_allows_it(self):
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        mask[2, 2] = False
        topology = PixelTopology((5, 5), (10,), (14,))
        cfg = SearchConfig(enhancement='none', dc_path_policy='disconnected', evaluation_budget=1)
        oracle = SyntheticOracle(mask)
        result = search(oracle, topology, FREQS, cfg, cells=((2, 2),))
        self.assertEqual(result['evaluations'], 0)
        self.assertEqual(result['topology_rejections'], 1)
        self.assertFalse(oracle.previews)
        result = search(SyntheticOracle(mask), topology, FREQS,
                        replace(cfg, dc_path_policy='unrestricted'), cells=((2, 2),))
        self.assertEqual(result['evaluations'], 1)
        self.assertTrue(result['history'][0]['candidate']['connected'])

    def test_initial_layout_must_match_explicit_choice(self):
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        with self.assertRaisesRegex(ValueError, '无连续金属直通'):
            search(SyntheticOracle(mask), PixelTopology((5, 5), (10,), (14,)), FREQS,
                   SearchConfig(dc_path_policy='disconnected'), cells=((0, 0),))

    def test_report_preserves_complete_config_and_runtime_changes(self):
        cfg = SearchConfig(dc_path_policy='disconnected', scoring_mode='pass_s21', seed=81,
                           regional_groups=True, evaluation_budget=2000, genetic_population=9,
                           temperature=2.5, restart_enabled=True, restart_patience=45)
        manifest = dict(config=asdict(cfg), frequencies_ghz=FREQS, dc_path_policy='disconnected',
                        island_policy='allow_all_penalized', run_id='example', initial_grid='chosen.npz',
                        geometry={'pixel_size': .1, 'rows_y': 25, 'columns_x': 25}, source='PNGF',
                        model_identity='example-model')
        changes = [dict(evaluation=3, parameter='genetic_patience', previous=250, value=17)]
        summary = dict(completion_status='completed', stop_reason='evaluation_budget', evaluations=2000,
                       accepted_moves=12, best_updates=4, elapsed_seconds=10.5,
                       effective_genetic_patience=17, genetic_patience_changes=changes)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            save_target_description(root, manifest, summary)
            text = (root/'目标与参数说明.md').read_text(encoding='utf-8')
            self.assertEqual(text, (root/'优化目标.md').read_text(encoding='utf-8'))
            for value in ('禁止直通', '仅优化通带 S21', '2000', 'chosen.npz', '250改为17', 'example-model'):
                self.assertIn(value, text)
            data = json.loads((root/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(data['search_config'], json.loads(json.dumps(asdict(cfg))))
            self.assertEqual(data['effective_genetic_patience'], 17)
            self.assertEqual(data['completion']['evaluations'], 2000)
            self.assertEqual(manifest['config']['genetic_patience'], 250)

    def test_completed_real_run_refreshes_description(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            cfg = SearchConfig(enhancement='none', dc_path_policy='unrestricted', evaluation_budget=1)
            directory, end = run_task(grid, FREQS, cfg, RunControl(), lambda _: None,
                                     output_root=root/'runs', geometry=g, table=table, cells=((2, 2),))
            record = json.loads((directory/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(record['dc_path_policy'], 'unrestricted')
            self.assertEqual(record['completion']['stop_reason'], end['stop_reason'])
            self.assertEqual(record['completion']['evaluations'], 1)
            self.assertIn('允许直通或不直通', (directory/'目标与参数说明.md').read_text(encoding='utf-8'))

    def test_stopped_before_solver_still_saves_actual_settings_and_status(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control = RunControl()
            control.stop()
            cfg = SearchConfig(dc_path_policy='disconnected', scoring_mode='pass_s11', seed=99)
            directory, _ = run_task(grid, FREQS, cfg, control, lambda _: None,
                                   output_root=root/'runs', geometry=g, table=table)
            record = json.loads((directory/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(record['search_config']['seed'], 99)
            self.assertEqual(record['completion']['completion_status'], 'interrupted')
            self.assertEqual(record['completion']['stop_reason'], 'user_stop')
            self.assertTrue((directory/'目标与参数说明.md').is_file())
