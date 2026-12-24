"""Seed renaming keeps old paths usable; consolidated files contain only targets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from desktop.library_maintenance import organize
from desktop.presets import save_preset, load_preset
from desktop.run_storage import resolve_path
from optimization.filter_target import FilterTarget


class LibraryMaintenanceTests(unittest.TestCase):
    def test_rename_files_aliases_deduplicate_and_repeat(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            grids = []
            for name in ('optimization_results', 'optimization_results_41x40_BV'):
                results = root/name
                old = results/'随机初始版图'/'连通'/'verbose_seed_20261203'
                old.mkdir(parents=True)
                grid = old/'grid.json'
                grid.write_text(json.dumps(dict(grid=[[1]], model_settings=dict(identity='unchanged'))))
                (old/'layout.png').write_bytes(b'picture')
                grids.append(grid)
                save_preset(FilterTarget(), results/'目标与算法参数')
            report = organize(root)
            self.assertEqual(len(report['seeds']), 2)
            self.assertEqual(len(report['targets']), 2)
            self.assertEqual(len(list((root/'design_targets').glob('*.json'))), 1)
            self.assertEqual(load_preset(next((root/'design_targets').glob('*.json'))), FilterTarget())
            for old in grids:
                new = resolve_path(old)
                self.assertEqual(new.name, '随机001.json')
                self.assertTrue(new.is_file())
                self.assertEqual(resolve_path(old.parent/'layout.png').read_bytes(), b'picture')
                self.assertEqual(json.loads(new.read_text())['model_settings']['identity'], 'unchanged')
            self.assertEqual(organize(root)['seeds'], [])
