"""Target inheritance reads explicit saved data and never imports search settings."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from desktop.initial_target import read_initial_target, align_frequencies
from desktop.run_storage import write_json, ALIASES
from optimization.filter_target import FilterTarget

TARGET = FilterTarget('bandpass', (8., 9.), ((.5, 6.8), (10.2, 20.)), -17., -1.2, -25.)


class InitialTargetTests(unittest.TestCase):
    def test_random_grid_ignores_legacy_target(self):
        with TemporaryDirectory() as tmp:
            grid = Path(tmp)/'随机初始版图/连通/随机001/随机001.json'
            grid.parent.mkdir(parents=True)
            write_json(grid, dict(grid=[[1]], target=asdict(TARGET)))
            info = read_initial_target(grid)
            self.assertIsNone(info.target)
            self.assertFalse(info.is_result)

    def save(self, root, target=TARGET):
        run = root/'run'
        best = run/'最优版图及S参数/best.npz'
        best.parent.mkdir(parents=True)
        np.savez(best, mask=np.array([[1, 0], [0, 1]]), scattering=np.zeros((2, 2, 2)),
                 summary=json.dumps(dict(config=dict(target=asdict(target), evaluation_budget=9999))))
        write_json(run/'manifest.json', dict(config=dict(target=asdict(target), enhancement='genetic', seed=999)))
        return run, best

    def test_best_and_grid_read_explicit_target_not_algorithm(self):
        with TemporaryDirectory() as temp:
            run, best = self.save(Path(temp))
            info = read_initial_target(best)
            self.assertEqual(info.target, TARGET)
            self.assertEqual(info.source, run/'manifest.json')
            self.assertTrue(info.is_result)
            grid = best.parent/'grid.json'
            write_json(grid, dict(grid=[[1, 0], [0, 1]]))
            self.assertEqual(read_initial_target(grid).target, TARGET)

    def test_standalone_checkpoint_and_copied_grid_folder_work(self):
        with TemporaryDirectory() as temp:
            run, best = self.save(Path(temp))
            (run/'manifest.json').unlink()
            self.assertEqual(read_initial_target(best).target, TARGET)
            grid = best.parent/'grid.json'
            write_json(grid, dict(grid=[[1, 0], [0, 1]]))
            self.assertEqual(read_initial_target(grid).target, TARGET)
            write_json(grid, dict(grid=[[1, 1], [0, 1]]))
            with self.assertRaisesRegex(ValueError, '不一致'):
                read_initial_target(grid)

    def test_missing_or_inferred_target_is_not_replaced_with_default(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            best = root/'best.npz'
            np.savez(best, mask=[[1]], scattering=np.zeros((1, 2, 2)), summary='{}')
            write_json(root/'optimization_target.json', dict(target=asdict(FilterTarget()), inferred_default=True))
            info = read_initial_target(best)
            self.assertIsNone(info.target)
            self.assertTrue(info.is_result)
            grid = root/'random/grid.json'
            write_json(grid, dict(grid=[[1]]))
            # The explicitly inferred parent target is ignored for both files.
            self.assertIsNone(read_initial_target(grid).target)

    def test_conflicting_or_invalid_target_raises_instead_of_guessing(self):
        with TemporaryDirectory() as temp:
            run, best = self.save(Path(temp))
            write_json(run/'manifest.json', dict(config=dict(target=asdict(FilterTarget()))))
            with self.assertRaisesRegex(ValueError, '不一致'):
                read_initial_target(best)
            write_json(run/'manifest.json', dict(config=dict(target=dict(kind='bad'))))
            with self.assertRaisesRegex(ValueError, '无效'):
                read_initial_target(best)

    def test_old_paths_resolve_after_storage_migration(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run, best = self.save(root)
            new = root/'moved'
            run.rename(new)
            write_json(root/ALIASES, dict(paths={str(run): str(new)}))
            self.assertEqual(read_initial_target(best).target, TARGET)

    def test_partial_target_does_not_silently_fill_default_thresholds(self):
        with TemporaryDirectory() as temp:
            run, best = self.save(Path(temp))
            partial = asdict(TARGET)
            del partial['pass_s21_min_db']
            write_json(run/'manifest.json', dict(config=dict(target=partial)))
            with self.assertRaisesRegex(ValueError, '不完整'):
                read_initial_target(best)

    def test_sampling_keeps_current_values_adds_boundaries_and_resets_invalid(self):
        values, reset = align_frequencies('.5,2.25,8,10,20', TARGET)
        self.assertFalse(reset)
        self.assertIn(2.25, values)
        self.assertTrue(set(TARGET.endpoints).issubset(values))
        values, reset = align_frequencies('bad samples', TARGET)
        self.assertTrue(reset)
        self.assertTrue(set(TARGET.endpoints).issubset(values))
