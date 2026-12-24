"""Disjoint passbands, DC boundary honesty, old presets and actual search routing."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from optimization.filter_target import FilterTarget, target_from
from optimization.objective import score
from optimization.pixel_topology import connection_requirement
from optimization.mom_search import SearchConfig
from desktop.session import extrema, parse_frequencies, RunControl, run_task
from desktop.presets import save_preset, load_preset, SCHEMA
from desktop.initial_target import align_frequencies
from desktop.run_storage import target_name
from desktop.result_files import save_target_description, BEST
from desktop.sparameter_report import summarize


def target():
    return FilterTarget('multiband', (0, 2.4), ((3.4, 6), (9, 20)),
                        passbands=((0, 2.4), (7, 8)))


def sample_data(t):
    f = np.asarray(t.sample_plan())
    s = np.zeros((len(f), 2, 2), complex)
    s[:, 0, 0] = 10**(-20/20)
    s[:, 1, 0] = [10**((-1 if t.is_passband(x) else -25)/20) for x in f]
    return f, s


class MultibandTests(unittest.TestCase):
    def test_disjoint_masks_and_dc_boundary_are_not_a_passband_envelope(self):
        t = target()
        self.assertEqual(t.pass_intervals, ((0, 2.4), (7, 8)))
        self.assertEqual(t.span, (0, 20))
        self.assertEqual(t.transitions, ((2.4, 3.4), (6, 7), (8, 9)))
        self.assertFalse(t.is_passband(4))
        self.assertTrue(t.is_passband(7.5))
        self.assertNotIn(0, t.endpoints)
        samples = t.sample_plan()
        self.assertEqual(min(samples), .1)
        self.assertTrue(all(x in samples for x in (2.4, 3.4, 6, 7, 7.25, 7.5, 7.75, 8, 9, 20)))
        self.assertEqual(parse_frequencies(','.join(map(str, samples)), t), samples)
        with self.assertRaises(ValueError):
            parse_frequencies('0,'+','.join(map(str, samples)), t)
        self.assertIsNone(connection_requirement(t))
        self.assertTrue(connection_requirement(t, 'connected'))

    def test_malformed_overlap_missing_middle_stop_and_mismatched_first_band_rejected(self):
        for changes in (dict(passbands=((0, 2.4), (2, 3))), dict(stopbands=((9, 20),)),
                        dict(passband=(.5, 2.4)), dict(stopbands=((2.4, 6), (9, 20))),
                        dict(passbands=((0, 2.4), (7, 8), (7.5, 9)))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(target(), **changes)
        t = FilterTarget('multiband', (4, 5), ((.5, 3), (6, 7), (10, 20)),
                         passbands=((4, 5), (8, 9)))
        self.assertEqual(len(t.transitions), 4)
        triple = FilterTarget('multiband', (0, 2), ((3, 4), (7, 8), (11, 20)),
                              passbands=((0, 2), (5, 6), (9, 10)))
        f, s = sample_data(triple)
        self.assertEqual(len(summarize(f, s, triple)['metrics']), 9)
        self.assertTrue(triple.is_passband(9.5))

    def test_each_passband_and_each_stopband_can_fail_and_transitions_are_unscored(self):
        t = target()
        f, s = sample_data(t)
        def scored(data):
            db = 20*np.log10(np.maximum(abs(data[:, (0, 1), 0]), 1e-15))
            return score(zip(f, db[:, 0], db[:, 1]), t)
        self.assertTrue(scored(s)['feasible'])
        for frequency, channel, bad_db in ((1, 0, -5), (7.5, 0, -5), (7.5, 1, -8),
                                            (3.4, 1, -10), (9, 1, -10)):
            changed = s.copy()
            changed[np.flatnonzero(np.isclose(f, frequency))[0], channel, 0] = 10**(bad_db/20)
            self.assertFalse(scored(changed)['feasible'])
        changed = s.copy()
        changed[np.isclose(f, 3), 0, 0] = 1
        changed[np.isclose(f, 3), 1, 0] = 1
        self.assertEqual(scored(changed), scored(s))
        changed = s.copy()
        index = np.flatnonzero(np.isclose(f, 7.5))[0]
        changed[index, 0, 0], changed[index, 1, 0] = 10**(-5/20), 10**(-8/20)
        values = extrema(f, changed, t)
        self.assertEqual([pair[1] for pair in values[:2]], [7.5, 7.5])

    def test_bottleneck_watch_covers_both_passbands_for_single_metric(self):
        from optimization.genetic import BottleneckWatch
        t = target()
        f, s = sample_data(t)
        for mode in ('pass_s11', 'pass_s21'):
            watch = BottleneckWatch(f, s, target=t, scoring_mode=mode)
            self.assertIn(1., watch.frequencies)
            self.assertIn(7.5, watch.frequencies)
            self.assertNotIn(4., watch.frequencies)

    def test_presets_history_and_names_keep_all_bands_and_accept_old_six_field_targets(self):
        from desktop.initial_target import read_initial_target
        t = target()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            p = save_preset(t, root)
            self.assertEqual(load_preset(p), t)
            self.assertIn('0-2.4', p.name)
            self.assertIn('7-8', p.name)
            self.assertIn('7-8', target_name(dict(config=dict(target=asdict(t)))))
            legacy = asdict(FilterTarget())
            legacy.pop('passbands')
            p.write_text(json.dumps(dict(schema=SCHEMA, target=legacy)), encoding='utf-8')
            self.assertEqual(load_preset(p), FilterTarget())
            grid = root/'grid.json'
            grid.write_text(json.dumps(dict(grid=[[1]], target=asdict(t))), encoding='utf-8')
            self.assertEqual(read_initial_target(grid).target, t)
            grid.write_text(json.dumps(dict(grid=[[1]], target=legacy)), encoding='utf-8')
            self.assertEqual(read_initial_target(grid).target, FilterTarget())
        self.assertEqual(target_from(json.loads(json.dumps(asdict(t)))), t)
        samples, reset = align_frequencies('.5,1,2,8,10,20', t)
        self.assertFalse(reset)
        self.assertIn(.1, samples)
        self.assertIn(7.5, samples)

    def test_reports_list_each_passband_and_record_dc_exclusion(self):
        t = target()
        f, s = sample_data(t)
        r = summarize(f, s, t, 'synthetic unit-test fixture')
        self.assertEqual(len(r['metrics']), 6)
        self.assertEqual([row['band_ghz'] for row in r['metrics'][:4]], [(0, 2.4)]*2+[(7, 8)]*2)
        self.assertTrue(r['sampled_requirements_passed'])
        self.assertFalse(r['dc_evaluated'])
        self.assertEqual(r['lowest_sample_frequency_ghz'], .1)
        missing = summarize([.1, 1], s[:2], t)
        self.assertIsNone(missing['sampled_requirements_passed'])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            save_target_description(root, dict(config=asdict(SearchConfig(target=t)), frequencies_ghz=list(f)))
            text = (root/'optimization_target.json').read_text(encoding='utf-8')
            self.assertEqual(json.loads(text)['target']['passbands'], [[0, 2.4], [7, 8]])

    def test_real_tiny_pngf_search_and_save_with_dual_band_target(self):
        from tests.test_desktop_session import tiny_setup
        t = target()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            cfg = SearchConfig(target=t, enhancement='paper_ga', evaluation_budget=2,
                               paper_population=4, paper_tournament=2, paper_elites=1)
            run, summary = run_task(grid, t.sample_plan(), cfg, RunControl(), lambda _: None,
                                    geometry=g, table=table, output_root=root/'runs')
            self.assertGreater(summary['evaluations'], 2)
            self.assertEqual(summary['stop_reason'], 'generation_budget')
            with np.load(run/BEST/'best.npz') as saved:
                self.assertGreater(min(saved['frequencies_ghz']), 0)
                self.assertEqual(saved['scattering'].shape, (len(t.sample_plan()), 2, 2))
            r = json.loads((run/BEST/'s_parameters_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(len(r['metrics']), 6)
            self.assertFalse(r['dc_evaluated'])

    def test_editor_roundtrip_validation_plot_regions_and_idle_window(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication, QDialogButtonBox
        from desktop.target_editor import TargetEditor
        from desktop.app import MainWindow
        from tests.test_desktop_session import tiny_setup
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, _, grid = tiny_setup(root)
            window = MainWindow(g, initial_grid=grid, target=target())
            editor = TargetEditor(SearchConfig(target=target()))
            try:
                self.assertIsNone(window.worker)
                self.assertEqual(editor.target(), target())
                self.assertEqual(min(editor.frequencies()), .1)
                self.assertTrue(editor.multi_pass.isEnabled())
                self.assertFalse(editor.boxes['width_low'].isEnabled())
                self.assertEqual(len(window.curve.target_items), 13)
                editor.multi_stop.setText('2.4-6;9-20')
                self.assertFalse(editor.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
                p = save_preset(target(), root)
                editor.import_file(p)
                self.assertEqual(editor.target(), target())
                self.assertEqual(min(editor.frequencies()), .1)
            finally:
                editor.close()
                window.close()
