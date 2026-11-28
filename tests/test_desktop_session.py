"""Exercise the desktop data and cancellation path without starting Qt."""
import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np

from desktop.session import (RunControl, Session, best_checkpoint, extrema, load_mask,
                             load_touchstone, parse_frequencies, run_task)
from desktop.batch import run_batch
from desktop.result_files import BEST, INITIAL, PROCESS, snapshot_path, algorithm_folder, target_folder, discard_run
from geometry.pixel_design import load_geometry
from optimization.mom_search import SearchConfig, _save_best, search
from simulation.mom_global_pngf import build
from tests.test_mom_search import FREQS, CELLS, TOPO, SyntheticOracle, base_mask


def tiny_setup(root):
    g = load_geometry()
    g.update(columns_x=5, rows_y=5)
    g['optimization_region'] = dict(x_min=0, x_max=5*g['pixel_size'],
                                      y_min=-2.5*g['pixel_size'], y_max=2.5*g['pixel_size'])
    table = root/'table'
    build(table, g)
    mask = np.zeros((5, 5), int)
    mask[2] = 1
    grid = root/'grid.json'
    grid.write_text(json.dumps(dict(grid=mask.tolist(), row_direction='increasing y')), encoding='utf-8')
    return g, table, grid


class DesktopSessionTests(unittest.TestCase):
    def test_stop_after_real_trial_removes_all_run_files_but_keeps_preset(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control = RunControl()
            events = []

            def observe(event):
                events.append(event)
                if event['kind'] == 'progress' and event['evaluations']:
                    control.stop()

            with patch('desktop.session.export_images'):
                directory, summary = run_task(grid, FREQS, SearchConfig(evaluation_budget=5),
                                              control, observe, output_root=root/'runs',
                                              geometry=g, table=table, cells=((1, 1), (1, 3)))
            self.assertEqual(summary['stop_reason'], 'user_stop')
            self.assertTrue(summary['discarded'])
            self.assertGreater(summary['evaluations'], 0)
            self.assertFalse(directory.exists())
            self.assertIsNone(summary['best_checkpoint'])
            self.assertTrue(list((root/'runs'/'目标与算法参数').glob('*.json')))
            self.assertFalse(list((root/'runs').rglob('*.npz')))
            self.assertTrue(events[-1]['discarded'])

    def test_stop_during_final_image_export_also_discards_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control = RunControl()
            calls = []

            def export(*args):
                calls.append(args)
                if len(calls) == 2:
                    control.stop()

            with patch('desktop.session.export_images', side_effect=export):
                directory, summary = run_task(grid, FREQS, SearchConfig(evaluation_budget=2),
                                              control, lambda _: None, output_root=root/'runs',
                                              geometry=g, table=table, cells=((1, 1), (1, 3)))
            self.assertEqual(len(calls), 2)
            self.assertTrue(summary['discarded'])
            self.assertFalse(directory.exists())

    def test_discard_boundary_and_batch_skip_stopped_results(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                discard_run(root, root)
            with self.assertRaises(ValueError):
                discard_run(root.parent/'20261122-123456-12345678', root)

            def task(grid, ghz, config, control, emit, output_root):
                return output_root/'stopped', dict(stop_reason='user_stop', discarded=True,
                                                  best=dict(rank=[0, -100]))

            output = root/'batch'
            result = run_batch(['start'], FREQS, SearchConfig(), RunControl(), output,
                               emit=lambda _: None, task=task)
            self.assertEqual(result['runs'], [])
            self.assertIsNone(result['winner'])
            self.assertFalse((output/'batch_summary.json').exists())

    def test_batch_compares_distinct_starts_under_same_frequency_plan(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            seen = []

            def task(grid, ghz, cfg, control, emit, output_root):
                seen.append((grid, ghz, cfg.seed))
                return output_root/grid, dict(stop_reason='evaluation_budget',
                                              best=dict(rank=[0, -cfg.seed]))

            result = run_batch(['a', 'b'], iter(FREQS), SearchConfig(seed=12), RunControl(),
                               root/'batch', emit=lambda _: None, task=task)
            self.assertEqual(seen, [('a', FREQS, 12), ('b', FREQS, 13)])
            self.assertEqual(result['winner'], 'b')
            self.assertTrue((root/'batch'/'batch_summary.json').is_file())

    def test_windows_checkpoint_lock_preserves_new_and_previous_best(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = root/'best.npz'
            mask = base_mask()
            s = SyntheticOracle(mask).current_result()
            cfg = SearchConfig()
            _save_best(target, mask, s, FREQS, {'score': 1.}, cfg, 2)
            original = target.read_bytes()
            error = PermissionError('simulated sharing violation')
            error.winerror = 5
            with patch.object(Path, 'replace', side_effect=error) as replace, patch('optimization.mom_search.sleep'):
                saved = _save_best(target, mask, s, FREQS, {'score': 0.}, cfg, 8)
            self.assertEqual(replace.call_count, 4)
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(saved.name, 'best-00000008.npz')
            with np.load(saved, allow_pickle=False) as data:
                self.assertEqual(json.loads(str(data['summary']))['evaluation'], 8)
            (root/'summary.json').write_text(json.dumps(dict(best_checkpoint=saved.name)), encoding='utf-8')
            self.assertEqual(best_checkpoint(root), saved)

    def test_cooperative_pause_resume_and_stop(self):
        control = RunControl()
        control.pause()
        events = Queue()
        t = Thread(target=lambda: events.put(control.boundary(events.put)))
        t.start()
        try:
            self.assertEqual(events.get(timeout=3), 'paused')
            control.resume()
            self.assertEqual(events.get(timeout=3), 'running')
            self.assertIs(events.get(timeout=3), True)
        finally:
            control.stop()
            t.join(timeout=3)
        self.assertFalse(control.boundary(events.put))

    def test_stop_after_trial_never_commits_it_or_changes_last_snapshot(self):
        mask = base_mask()
        mask[CELLS[0]] = True  # the offered flip would improve, but stop wins before commit
        oracle = SyntheticOracle(mask)
        go = True
        states = Session()

        def observe(event):
            nonlocal go
            if event['kind'] == 'progress':
                go = False
            else:
                states.accept_event(event)

        result = search(oracle, TOPO, FREQS, cells=CELLS[1:], observe=observe, can_continue=lambda: go)
        self.assertEqual(result['stop_reason'], 'user_stop')
        self.assertEqual(result['evaluations'], 1)
        self.assertEqual(result['accepted_moves'], 0)
        self.assertFalse(result['history'][0]['accepted'])
        self.assertEqual(len(states.history), 1)
        np.testing.assert_array_equal(result['final_mask'], mask)

    def test_tiny_real_worker_saves_isolated_runs_and_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            kwargs = dict(output_root=root/'runs', table=table, geometry=g, cells=((1, 1), (1, 3), (2, 2)))
            ctrl = RunControl()
            events = []
            a, _ = run_task(grid, FREQS, SearchConfig(evaluation_budget=2), ctrl, events.append, **kwargs)
            ctrl.stop()
            b, result = run_task(grid, FREQS, SearchConfig(evaluation_budget=2), ctrl, events.append, **kwargs)
            self.assertNotEqual(a, b)
            self.assertEqual(result['stop_reason'], 'user_stop')
            self.assertTrue(result['discarded'])
            self.assertFalse(b.exists())
            self.assertEqual(a.parent.parent.name, algorithm_folder(SearchConfig(evaluation_budget=2)))
            self.assertEqual(a.parent.name, target_folder(None))
            self.assertTrue((a/BEST/'best.npz').is_file())
            self.assertFalse((b/BEST/'best.npz').exists())
            self.assertTrue((a/PROCESS/'trials.json').is_file())
            for part in (INITIAL, BEST):
                self.assertTrue((a/part/'layout.png').is_file())
                self.assertTrue((a/part/'s_parameters.png').is_file())
                self.assertTrue((a/part/'response.s2p').is_file())
            with np.load(snapshot_path(a, 0), allow_pickle=False) as data:
                self.assertEqual(data['scattering'].shape, (4, 2, 2))
                self.assertEqual(json.loads(str(data['summary']))['evaluation'], 0)
                self.assertEqual(extrema(FREQS, data['scattering'])[2][1] in (10, 20), True)
            np.testing.assert_array_equal(load_mask(grid, (5, 5)), load_mask(snapshot_path(a, 0), (5, 5)))
            failures = []
            with self.assertRaises(FileNotFoundError):
                run_task(root/'missing.json', FREQS, SearchConfig(), RunControl(), failures.append, **kwargs)
            failed_run = failures[0]['directory']
            self.assertIn('FileNotFoundError', (failed_run/'error.log').read_text(encoding='utf-8'))
            self.assertEqual(json.loads((failed_run/'summary.json').read_text(encoding='utf-8'))['stop_reason'],
                             'error')

    def test_ranked_history_and_frequency_import(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/'external.s2p'
            p.write_text('# MHz S DB R 50\n500 -20 0 -1 90 -3 0 -10 0\n', encoding='ascii')
            f, s = load_touchstone(p)
            self.assertEqual(f.tolist(), [.5])
            self.assertAlmostEqual(s[0, 1, 0].imag, 10**(-1/20))
        self.assertEqual(parse_frequencies('20，8, .5, 10'), FREQS)
        with self.assertRaises(ValueError):
            parse_frequencies('0.5, 8, 10, 10, 20')
        oracle = SyntheticOracle(base_mask())
        states = Session()
        search(oracle, TOPO, FREQS, SearchConfig(seed=5, enhancement='anneal', temperature=100, escape_steps=1),
               CELLS, observe=lambda e: states.accept_event(e) if e['kind'] != 'progress' else None)
        self.assertEqual(states.best.step, 0)
        self.assertEqual(states.previous.step, 0)
        self.assertEqual(states.current.step, 1)
