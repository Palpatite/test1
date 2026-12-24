"""Design-target isolation, legacy extraction, deduplication and validation."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from desktop.presets import load_preset, save_preset, SCHEMA, LEGACY_SCHEMA
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig


class PresetTests(unittest.TestCase):
    def test_all_target_types_round_trip_only_design_goals(self):
        targets = (FilterTarget(), FilterTarget('bandpass', (7, 8.4), ((.5, 5.8), (9.6, 20))),
                   FilterTarget('highpass', (10, 20), ((.5, 8),)))
        with TemporaryDirectory() as tmp:
            for target in targets:
                config = SearchConfig(target=target, enhancement='nsga2', seed=73,
                                      evaluation_budget=2000, regional_groups=True,
                                      restart_enabled=True, restart_patience=37,
                                      genetic_patience=81, restart_batches=3)
                path = save_preset(config.target, tmp)
                self.assertEqual(load_preset(path), target)
                data = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(set(data), {'schema', 'target'})
                self.assertEqual(set(data['target']), set(asdict(target))-{'passbands'})
                self.assertNotIn('预算', path.name)
                self.assertNotIn('回退', path.name)
                self.assertIn('S11-15', path.name)
                self.assertIn(f'通{target.passband[0]:g}-{target.passband[1]:g}GHz', path.name)

    def test_identical_presets_deduplicate_and_changes_never_overwrite(self):
        with TemporaryDirectory() as tmp:
            config = SearchConfig()
            first = save_preset(config.target, tmp)
            before = first.read_bytes()
            self.assertEqual(first, save_preset(replace(config, restart_patience=38).target, tmp))
            other = save_preset(replace(config.target, pass_s11_max_db=-18), tmp)
            self.assertNotEqual(first, other)
            self.assertEqual(first.read_bytes(), before)
            self.assertEqual(len(list(Path(tmp).glob('*.json'))), 2)
            first.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '未覆盖'):
                save_preset(config.target, tmp)
            self.assertEqual(first.read_text(), '{}')

    def test_bad_files_are_rejected_without_silent_default_target(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'bad.json'
            for data in ({}, dict(schema=SCHEMA, config={}),
                         dict(schema=SCHEMA, config={'target': {}}, frequencies_ghz=[.5, 8, 20]),
                         dict(schema=SCHEMA, config={'target': {}, 'restart_enabled': 'false'},
                              frequencies_ghz=[.5, 8, 10, 20])):
                p.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_preset(p)

    def test_legacy_import_ignores_even_invalid_algorithm_and_sampling_fields(self):
        target = FilterTarget('bandpass', (7, 8.4), ((.5, 5.8), (9.6, 20)))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'old.json'
            p.write_text(json.dumps(dict(schema=LEGACY_SCHEMA,
                                        config=dict(target=asdict(target), enhancement='obsolete',
                                                    genetic_patience=-99, seed='broken'),
                                        frequencies_ghz='not a sampling plan')), encoding='utf-8')
            self.assertEqual(load_preset(p), target)
            data = json.loads(save_preset(load_preset(p), tmp).read_text(encoding='utf-8'))
            self.assertEqual(set(data), {'schema', 'target'})

    def test_library_migration_deduplicates_and_preserves_run_config_and_backup(self):
        from zipfile import ZipFile
        from desktop.migrate_targets import organize_library
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root/'results'/'targets'
            library.mkdir(parents=True)
            old = {}
            for i in range(2):
                path = library/f'old{i}.json'
                path.write_text(json.dumps(dict(schema=LEGACY_SCHEMA,
                                               config=asdict(SearchConfig(seed=i)))), encoding='utf-8')
                old[path] = path.read_bytes()
            run = root/'results'/'algorithm'/'run'
            run.mkdir(parents=True)
            data = dict(config=asdict(SearchConfig(seed=73)), parameter_preset=str(next(iter(old))))
            manifest = run/'manifest.json'
            manifest.write_text(json.dumps(data), encoding='utf-8')
            audit, report = organize_library(library, root/'audit')
            self.assertEqual(report['input_files'], 2)
            self.assertEqual(report['unique_targets'], 1)
            self.assertEqual(report['updated_manifests'], 1)
            self.assertEqual(len(list(library.glob('*.json'))), 1)
            updated = json.loads(manifest.read_text(encoding='utf-8'))
            self.assertEqual(updated['config'], json.loads(json.dumps(data['config'])))
            self.assertEqual(load_preset(updated['parameter_preset']), FilterTarget())
            with ZipFile(audit/'originals.zip') as archive:
                for path, content in old.items():
                    self.assertEqual(archive.read(path.relative_to(library.parent).as_posix()), content)
            # An invalid file prevents any destructive conversion.
            bad = library/'broken.json'
            bad.write_text('{}')
            before = {p.name: p.read_bytes() for p in library.glob('*.json')}
            with self.assertRaises(ValueError):
                organize_library(library, root/'audit')
            self.assertEqual(before, {p.name: p.read_bytes() for p in library.glob('*.json')})
