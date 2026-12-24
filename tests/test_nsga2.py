"""NSGA-II survival, retry operators, live thresholds and real MoM archive checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from optimization.nsga2 import NSGAPopulation, rank_and_crowding
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig, search
from optimization.mom_pixel_updates import PixelNetwork
from desktop.session import RunControl, run_task
from desktop.result_files import PROCESS
from simulation.mom_global_pngf import Store
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS
from tests.test_restart_search import PlateauOracle
from tests import test_restart_search as restart_fixtures


class NSGAIITests(unittest.TestCase):
    def test_fronts_feasibility_and_crowding(self):
        vectors = [(0, 3, 3), (3, 0, 3), (3, 3, 0), (4, 4, 4), (1, 1, 1)]
        ranks, crowding = rank_and_crowding(vectors, [1]*5)
        self.assertEqual(ranks.tolist(), [0, 0, 0, 1, 0])
        self.assertTrue(np.isfinite(crowding[4]))
        self.assertTrue(np.isinf(crowding[:3]).all())
        ranks, _ = rank_and_crowding(vectors, [1, 1, 1, 0, 1])
        self.assertEqual(ranks[3], 0)
        self.assertTrue((ranks[[0, 1, 2, 4]] > 0).all())
        _, flat = rank_and_crowding([(1, 1, 1)]*3, [1]*3)
        self.assertFalse(np.isnan(flat).any())

    def test_population_retains_tradeoffs_instead_of_only_scalar_score(self):
        pop = NSGAPopulation((3, 3), tuple(np.ndindex((3, 3))), np.random.default_rng(43), 3, FilterTarget())
        masks = []
        for i, (a, b, c, total) in enumerate(((-20, -4, -25, 1), (-8, -1, -30, 100),
                                               (-14, -2, -15, 2), (-5, -8, -3, 0))):
            mask = np.zeros((3, 3), bool)
            mask.flat[i] = True
            masks.append(mask)
            pop.offer(mask, dict(worst_s11_db=a, worst_pass_s21_db=b, worst_stop_s21_db=c,
                                 rank=(1, total)), np.ones((4, 2, 2), complex)*i)
        self.assertEqual(len(pop.front()), 3)
        self.assertTrue(any(np.array_equal(m, masks[1]) for _, m in pop.members))
        self.assertFalse(any(np.array_equal(m, masks[3]) for _, m in pop.members))

    def test_failed_restart_batch_switches_operator_and_continues(self):
        mask, topology, cells, cfg = restart_fixtures.RestartTests().setup_search()
        result = search(PlateauOracle(mask, reject=True), topology, FREQS, cfg, cells)
        self.assertGreater(result['evaluations'], 7)
        self.assertNotEqual(result['stop_reason'], 'restart_no_admissible')
        self.assertTrue(any(e['operator'] == 'local' for e in result['restart_events']))
        self.assertTrue(any(e['outcome'] == 'perturbed' and e['retry_batch'] > 1
                            for e in result['restart_events']))

    def test_live_patience_enters_nsga_and_saves_real_pareto_samples(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            control = RunControl()
            events = []

            def observe(event):
                events.append(event)
                if event['kind'] == 'progress':
                    control.set_genetic_patience(1)

            cfg = SearchConfig(enhancement='none', genetic_on_stall=True, genetic_patience=250,
                               evaluation_budget=12, genetic_trials=3, refinement_trials=2)
            with patch('desktop.session.export_images'):
                directory, summary = run_task(grid, FREQS, cfg, control, observe,
                                              output_root=root/'runs', table=table, geometry=g,
                                              cells=((1, 1), (1, 2), (1, 3), (3, 1), (3, 3)))
            self.assertEqual(summary['effective_genetic_patience'], 1)
            self.assertGreater(summary['genetic_evaluations'], 0)
            self.assertEqual(summary['genetic_selection'], 'nsga2')
            self.assertTrue(any(e['kind'] == 'parameter_change' for e in events))
            self.assertTrue((directory/PROCESS/'runtime_parameters.jsonl').is_file())
            store = Store(table, g)
            network = PixelNetwork(store, np.array(FREQS)*1e9, np.zeros((5, 5), bool))
            with np.load(directory/PROCESS/'pareto_front.npz') as archive:
                self.assertEqual(len(archive['masks']), summary['pareto_count'])
                self.assertEqual(archive['objectives'].shape[1], 3)
                for mask, s in zip(archive['masks'], archive['scattering']):
                    np.testing.assert_allclose(network.evaluate_mask(mask), s, atol=1e-10, rtol=0)
            manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['config']['genetic_patience'], 250)
            settings_record = json.loads((directory/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(settings_record['effective_genetic_patience'], 1)
            self.assertTrue(settings_record['runtime_parameter_changes'])
            self.assertIn('改为1', (directory/'目标与参数说明.md').read_text(encoding='utf-8'))
            self.assertTrue(Path(manifest['final_parameter_preset']).is_file())
            del network, store

    def test_direct_nsga_uses_one_budget_and_keeps_original_best_ranking(self):
        from dataclasses import replace
        mask, topology, cells, cfg = restart_fixtures.RestartTests().setup_search()
        cfg = replace(cfg, enhancement='nsga2', evaluation_budget=10, restart_enabled=False)
        result = search(PlateauOracle(mask), topology, FREQS, cfg, cells)
        self.assertEqual(result['genetic_selection'], 'nsga2')
        self.assertLessEqual(result['evaluations'], 10)
        self.assertTrue(result['pareto_front'])
        self.assertTrue(topology.inspect(result['best_mask']).valid)

    def test_exhausted_restart_batches_handoff_to_genetic_before_budget(self):
        from dataclasses import replace
        from tests.test_mom_search import sample_s
        mask, topology, cells, cfg = restart_fixtures.RestartTests().setup_search()

        class RejectRestarts(PlateauOracle):
            def propose_flip(self, r, c):
                child, _ = super().propose_flip(r, c)
                return child, sample_s(-1)

        cfg = replace(cfg, evaluation_budget=35, genetic_on_stall=True, genetic_patience=1000)
        result = search(RejectRestarts(mask, reject=True), topology, FREQS, cfg, cells)
        self.assertEqual(result['genetic_trigger'], 'restart_batches_exhausted')
        self.assertGreater(result['genetic_evaluations'], 0)
        self.assertNotEqual(result['stop_reason'], 'restart_no_admissible')
        self.assertLessEqual(result['evaluations'], 35)

    def test_real_bandpass_nsga_front_keeps_ports_and_islands_valid(self):
        from optimization.pixel_topology import PixelTopology
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            mask = np.zeros((5, 5), int)
            mask[2, :2] = mask[2, 3:] = 1
            grid.write_text(json.dumps(dict(grid=mask.tolist())), encoding='utf-8')
            target = FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20)))
            cfg = SearchConfig(target=target, enhancement='nsga2', evaluation_budget=8)
            with patch('desktop.session.export_images'):
                directory, summary = run_task(grid, target.endpoints, cfg, RunControl(), lambda _: None,
                                              output_root=root/'runs', table=table, geometry=g,
                                              cells=tuple((r, c) for r in range(5) for c in (0, 1, 3, 4)))
            self.assertGreater(summary['genetic_evaluations'], 0)
            store = Store(table, g)
            topology = PixelTopology.from_layout(store.layout, require_connected=None)
            with np.load(directory/PROCESS/'pareto_front.npz') as archive:
                self.assertTrue(len(archive['masks']))
                for candidate in archive['masks']:
                    self.assertTrue(topology.inspect(candidate).valid)
            del store
