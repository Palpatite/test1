"""Explicit save/discard choices at cooperative stop boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from desktop.session import RunControl, run_task, save_completion
from desktop.result_files import BEST
from optimization.mom_search import SearchConfig
from tests.test_desktop_session import tiny_setup
from tests.test_mom_search import FREQS


class DiscardStopTests(unittest.TestCase):
    def test_discard_request_survives_subsequent_default_stop_or_window_close(self):
        control = RunControl()
        control.pause()
        control.stop(save=False)
        control.stop()
        self.assertTrue(control.discard_requested)
        self.assertFalse(control.boundary(lambda _: None))
        self.assertFalse(RunControl().discard_requested)

    def check_deleted(self, root, grid, table, events, directory, end):
        self.assertTrue(end['discarded'])
        self.assertFalse(end['best_available'])
        self.assertIsNone(end['best_checkpoint'])
        self.assertFalse(directory.exists())
        original = next(e['directory'] for e in events if e['kind'] == 'created')
        self.assertFalse(original.parent.exists())
        self.assertTrue(grid.is_file())
        self.assertTrue((table/'manifest.json').is_file())
        self.assertTrue(list((root/'runs'/'目标与算法参数').glob('*.json')))
        self.assertEqual(json.loads((root/'runs'/'结果索引.json').read_text(encoding='utf-8'))['runs'], [])
        self.assertTrue(events[-1]['discarded'])
        from desktop.run_storage import ALIASES
        if (root/'runs'/ALIASES).is_file():
            aliases = json.loads((root/'runs'/ALIASES).read_text(encoding='utf-8'))
            self.assertNotIn(str(directory), aliases['paths'].values())

    def test_discard_before_initialization_deletes_only_this_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            history = root/'runs'/'old-result'/'keep.bin'
            history.parent.mkdir(parents=True)
            history.write_bytes(b'old result')
            control = RunControl()
            control.stop(save=False)
            events = []
            directory, end = run_task(grid, FREQS, SearchConfig(), control, events.append,
                                     geometry=g, table=table, output_root=root/'runs')
            self.check_deleted(root, grid, table, events, directory, end)
            self.assertEqual(history.read_bytes(), b'old result')

    def test_discard_after_real_candidate(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control, events = RunControl(), []

            def observe(event):
                events.append(event)
                if event['kind'] == 'progress' and event['evaluations']:
                    control.stop(save=False)

            with patch('desktop.session.export_images'):
                directory, end = run_task(grid, FREQS, SearchConfig(evaluation_budget=5), control, observe,
                    geometry=g, table=table, output_root=root/'runs', cells=((1, 1), (1, 3)))
            self.assertGreater(end['evaluations'], 0)
            self.check_deleted(root, grid, table, events, directory, end)

    def test_discard_during_final_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control, events = RunControl(), []

            def export(run, checkpoint, destination):
                if destination.name == BEST:
                    control.stop(save=False)

            with patch('desktop.session.export_images', side_effect=export):
                directory, end = run_task(grid, FREQS, SearchConfig(enhancement='none', evaluation_budget=1),
                    control, events.append, geometry=g, table=table, output_root=root/'runs', cells=((1, 1),))
            self.check_deleted(root, grid, table, events, directory, end)

    def test_discard_request_during_archive_deletes_final_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control, events = RunControl(), []

            def archive(*args):
                directory = save_completion(*args)
                control.stop(save=False)
                return directory

            with patch('desktop.session.save_completion', side_effect=archive), patch('desktop.session.export_images'):
                directory, end = run_task(grid, FREQS, SearchConfig(enhancement='none', evaluation_budget=1),
                    control, events.append, geometry=g, table=table, output_root=root/'runs', cells=((1, 1),))
            self.check_deleted(root, grid, table, events, directory, end)

    def test_delete_failure_is_reported_and_not_falsely_marked_discarded(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control = RunControl()
            control.stop(save=False)
            with patch('desktop.result_files.shutil.rmtree', side_effect=PermissionError('in use')):
                with self.assertRaises(PermissionError):
                    run_task(grid, FREQS, SearchConfig(), control, lambda _: None,
                             geometry=g, table=table, output_root=root/'runs')
            manifest, = (root/'runs').rglob('manifest.json')
            summary = json.loads((manifest.parent/'summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['discarded'])
            self.assertEqual(summary['stop_reason'], 'error')
            self.assertTrue((manifest.parent/'error.log').is_file())

    def test_discard_arriving_during_final_catalog_refresh_is_honored(self):
        from desktop.run_storage import update_catalog
        with TemporaryDirectory() as temp:
            root = Path(temp)
            g, table, grid = tiny_setup(root)
            control, events = RunControl(), []

            def catalog(path):
                result = update_catalog(path)
                control.stop(save=False)
                return result

            with patch('desktop.session.update_catalog', side_effect=catalog), patch('desktop.session.export_images'):
                directory, end = run_task(grid, FREQS, SearchConfig(enhancement='none', evaluation_budget=1),
                    control, events.append, geometry=g, table=table, output_root=root/'runs', cells=((1, 1),))
            self.check_deleted(root, grid, table, events, directory, end)
