from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from optimization.filter_target import FilterTarget, target_from
from optimization.genetic import BottleneckWatch
from optimization.mom_search import SearchConfig
from optimization.mom_search import search
from optimization.pixel_topology import PixelTopology
from optimization.random_seed import make_independent_seed
from geometry.mom_layout import build_layout
from geometry.pixel_design import load_geometry
from optimization.objective import score
from desktop.session import RunControl, extrema, parse_frequencies, read_finished_run, run_task
from tests.test_desktop_session import tiny_setup
from desktop.result_files import target_folder


TARGETS = (
    FilterTarget(),
    FilterTarget('highpass', (10, 20), ((.5, 8),), -18, -2, -25),
    FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20)), -16, -1, -30),
)


def measurements(target):
    f = np.array(sorted(set((*target.endpoints, *(sum(t)/2 for t in target.transitions)))))
    samples = []
    for freq in f:
        if target.passband[0] <= freq <= target.passband[1]:
            samples.append((freq, target.pass_s11_max_db-2, target.pass_s21_min_db+.2))
        elif any(a <= freq <= b for a, b in target.stopbands):
            samples.append((freq, -1, target.stop_s21_max_db-3))
        else:
            samples.append((freq, 0, 0))  # ignored transition samples
    return f, samples


class FilterTargetTests(unittest.TestCase):
    def test_planar_bandpass_defaults_to_disconnected_highpass_allows_either(self):
        from dataclasses import replace
        from optimization.pixel_topology import connection_requirement
        topology = PixelTopology((5, 5), (10,), (14,))
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        self.assertTrue(topology.inspect(mask).valid)
        bandpass = replace(topology, require_connected=connection_requirement('bandpass'))
        highpass = replace(topology, require_connected=connection_requirement('highpass'))
        self.assertFalse(bandpass.inspect(mask).valid)
        self.assertTrue(highpass.inspect(mask).valid)
        mask[2, 2] = False
        self.assertTrue(bandpass.inspect(mask).valid)
        self.assertTrue(highpass.inspect(mask).valid)
        self.assertFalse(topology.inspect(mask).valid)
        mask[2, :2] = False
        self.assertFalse(bandpass.inspect(mask).valid)  # Missing input contact.
        mask[2, :2] = True
        mask[0, 2] = True
        self.assertTrue(bandpass.inspect(mask).valid)  # Floating singletons are allowed.
        self.assertEqual(bandpass.inspect(mask).singletons, 1)
        mask[0, 1] = True
        self.assertTrue(bandpass.inspect(mask).valid)
        self.assertEqual(bandpass.inspect(mask).floating_islands, 1)

    def test_bridge_rejected_for_planar_bandpass_unless_overridden(self):
        topology = PixelTopology((5, 5), (10,), (14,))
        target = TARGETS[2]
        f, samples = measurements(target)
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        mask[2, 2] = False

        class Oracle:
            def __init__(self):
                self.mask = mask.copy()

            def current_result(self):
                s = np.zeros((len(f), 2, 2), complex)
                s[:, 0, 0] = 10**(np.array(samples)[:, 1]/20)
                s[:, 1, 0] = 10**(np.array(samples)[:, 2]/20)
                return s

            def propose_flip(self, *cell):
                changed = self.mask.copy()
                changed[cell] = not changed[cell]
                return changed, self.current_result()

            @staticmethod
            def result(proposal):
                return proposal[1]

            def accept(self, proposal):
                self.mask = proposal[0]

        cfg = SearchConfig(target=target, enhancement='none', evaluation_budget=2)
        oracle = Oracle()
        result = search(oracle, topology, f, cfg, cells=((2, 2),))
        self.assertEqual(result['evaluations'], 0)
        self.assertGreater(result['topology_rejections'], 0)
        from dataclasses import replace
        cfg = replace(cfg, dc_path_policy='unrestricted')
        result = search(oracle, topology, f, cfg, cells=((2, 2),))
        self.assertGreater(result['evaluations'], 0)
        self.assertEqual(result['topology_rejections'], 0)
        self.assertTrue(result['history'][0]['candidate']['connected'])
        self.assertFalse(result['best']['connected'])
        self.assertTrue(result['best']['valid'])
        np.testing.assert_array_equal(oracle.mask, mask)
        for other in TARGETS[:1]:
            with self.assertRaisesRegex(ValueError, '必须共边连通'):
                search(Oracle(), topology, f, SearchConfig(target=other))
        oracle.mask[2, 2] = True
        result = search(oracle, topology, f, cfg, cells=((2, 2),))
        self.assertFalse(result['history'][0]['candidate']['connected'])
        high = SearchConfig(target=TARGETS[1], enhancement='none', evaluation_budget=1)
        f, samples = measurements(high.target)
        result = search(Oracle(), topology, f, high, cells=((2, 2),))
        self.assertEqual(result['topology_rejections'], 0)
        self.assertTrue(result['history'][0]['candidate']['connected'])

    def test_random_bandpass_start_is_reproducible_and_retains_floating_metal(self):
        layout = build_layout(load_geometry())
        for seed in (41, 43, 73):
            mask, topology, attempt, count = make_independent_seed(
                layout, seed, require_connected=False)
            other = make_independent_seed(layout, seed, require_connected=False)
            np.testing.assert_array_equal(mask, other[0])
            self.assertTrue(topology.valid)
            self.assertFalse(topology.connected)
            self.assertTrue(topology.ports_attached)
            self.assertGreater(topology.floating_islands, 0)
            self.assertGreaterEqual(mask.sum(), count)

    def test_unrestricted_random_start_keeps_ports_and_singleton_rules(self):
        layout = build_layout(load_geometry())
        for seed in (41, 43):
            mask, topology, _, count = make_independent_seed(layout, seed, require_connected=None)
            other = make_independent_seed(layout, seed, require_connected=None)
            np.testing.assert_array_equal(mask, other[0])
            self.assertIsNone(topology.require_connected)
            self.assertTrue(topology.valid)
            self.assertTrue(topology.ports_attached)
            self.assertGreater(topology.singletons, 0)
            self.assertEqual(mask.sum(), count)

    def test_storage_target_categories_are_distinct_and_parameter_independent(self):
        names = [target_folder(t) for t in TARGETS]
        self.assertEqual(len(set(names)), 3)
        from dataclasses import replace
        self.assertEqual(target_folder(TARGETS[0]), target_folder(replace(TARGETS[0], pass_s11_max_db=-22)))

    def test_all_types_respect_thresholds_transitions_and_worst_stop(self):
        for target in TARGETS:
            with self.subTest(kind=target.kind):
                f, samples = measurements(target)
                m = score(samples, target)
                self.assertTrue(m['feasible'])
                self.assertAlmostEqual(m['score'], -3)
                self.assertEqual(target_from(json.loads(json.dumps(asdict(target)))), target)
                self.assertEqual(SearchConfig(target=asdict(target)).target, target)
                parse_frequencies(','.join(map(str, f)), target)
                fail = list(samples)
                for i, (freq, s11, s21) in enumerate(fail):
                    if any(a <= freq <= b for a, b in target.stopbands):
                        fail[i] = freq, s11, target.stop_s21_max_db+1
                        break
                self.assertFalse(score(fail, target)['feasible'])
                with self.assertRaisesRegex(ValueError, 'endpoints'):
                    score(samples[1:], target)
                s = np.zeros((len(f), 2, 2), complex)
                s[:, 0, 0] = 10**(np.array(samples)[:, 1]/20)
                s[:, 1, 0] = 10**(np.array(samples)[:, 2]/20)
                worst = extrema(f, s, target)
                self.assertAlmostEqual(worst[0][0], target.pass_s11_max_db-2)
                self.assertAlmostEqual(worst[2][0], target.stop_s21_max_db-3)
                watch = BottleneckWatch(f, s, target=target)
                self.assertEqual(len(watch.best), len(target.probes[0]))

    def test_invalid_specs_and_legacy_lowband_guard(self):
        self.assertFalse(SearchConfig().genetic_external_seeds)
        for kwargs in (dict(kind='bandpass'), dict(passband=(.5, 11)),
                       dict(kind='highpass'), dict(stopbands=((10, 25),)),
                       dict(pass_s11_max_db=float('nan'))):
            with self.assertRaises(ValueError):
                FilterTarget(**kwargs)
        self.assertFalse(SearchConfig(target=TARGETS[1], lowband_first=True).lowband_first)
        self.assertEqual(SearchConfig().target, FilterTarget())

    def test_bandpass_real_mom_search_persists_and_reloads_target(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, table, grid = tiny_setup(root)
            target = TARGETS[2]
            f, _ = measurements(target)
            config = SearchConfig(target=target, enhancement='none', evaluation_budget=2)
            mask = np.zeros((5, 5), int)
            mask[2, :2] = mask[2, 3:] = 1
            grid.write_text(json.dumps(dict(grid=mask.tolist(), row_direction='increasing y')), encoding='utf-8')
            directory, summary = run_task(grid, tuple(f), config, RunControl(), lambda _: None,
                                          output_root=root/'runs', table=table, geometry=g,
                                          cells=((1, 1), (1, 3)))
            from desktop.run_storage import target_name
            from desktop.run_storage import target_description
            name = target_name({'config': {'target': asdict(target)}})
            self.assertEqual(directory.parents[3].name, name+'_'+target_description(target))
            target_file = json.loads((directory/'optimization_target.json').read_text(encoding='utf-8'))
            self.assertEqual(target_from(target_file['target']), target)
            self.assertFalse(target_file['inferred_default'])
            self.assertEqual(target_file['dc_path_policy'], 'disconnected')
            self.assertTrue((directory/'优化目标.md').is_file())
            self.assertEqual(target_from(summary['target']), target)
            manifest, _, loaded_f, state = read_finished_run(directory, (5, 5), g)
            self.assertEqual(target_from(manifest['config']['target']), target)
            self.assertEqual(tuple(f), loaded_f)
            self.assertGreater(summary['evaluations'], 0)
            self.assertTrue(summary['best']['valid'])
            self.assertFalse(summary['best']['connected'])
            expected = extrema(f, state.best.scattering, target)
            self.assertAlmostEqual(expected[0][0], state.best.metrics['worst_s11_db'])

    def test_bandpass_sample_plan_and_alignment_supplement_interior_points(self):
        from desktop.initial_target import align_frequencies
        narrow = FilterTarget('bandpass', (2., 3.), ((.5, 1.5), (3.5, 20.)))
        plan = narrow.sample_plan()
        for f in (2., 2.25, 2.5, 2.75, 3.):
            self.assertIn(f, plan)
        aligned, reset = align_frequencies('0.5, 1, 1.5, 2, 3, 3.5, 20', narrow)
        self.assertFalse(reset)
        for f in (2., 2.25, 2.5, 2.75, 3.):
            self.assertIn(f, aligned)

        wide = TARGETS[2]  # 6-10 GHz bandpass
        wide_plan = wide.sample_plan()
        for f in (6., 6.5, 7., 7.5, 8., 8.5, 9., 9.5, 10.):
            self.assertIn(f, wide_plan)
