"""Run provenance, numbering and lossless completed-run migration."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop.run_storage import (source_info, new_run, finalize, read_json, write_json,
                                 plan_migration, apply_migration, resolve_path, completed,
                                 contained, target_name, rename_run, prune_empty_parents)
from desktop.session import load_mask
from geometry.pixel_design import load_geometry, export
from optimization.mom_search import SearchConfig


class RunStorageTests(unittest.TestCase):
    def setUp(self):
        self.g = load_geometry()
        self.mask = np.array([[1, 0], [1, 1]])

    def test_random_number_is_mask_identity_not_search_seed_or_filename(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root/'随机初始版图/a', root/'随机初始版图/b'
            export(self.g, self.mask.tolist(), a)
            export(self.g, self.mask.tolist(), b)
            first = source_info(root, a/'grid.json', self.g)
            repeated = source_info(root, b/'grid.json', self.g)
            self.assertEqual(first['number'], repeated['number'])
            self.assertEqual(first['label'], '随机初始版图_001')
            export(self.g, (1-self.mask).tolist(), b)
            self.assertEqual(source_info(root, b/'grid.json', self.g)['number'], 2)

    def test_prior_best_under_random_source_label_is_not_a_fresh_seed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prior = root/'随机初始版图_002_2个BV__49a11906'
            checkpoint = prior/'最优版图及S参数'/'best.npz'
            checkpoint.parent.mkdir(parents=True)
            np.savez(checkpoint, mask=self.mask)
            write_json(prior/'manifest.json', dict(config=asdict(SearchConfig(enhancement='adaptive')),
                       started_at='2026-12-15T20:51:50+08:00'))
            source = source_info(root,checkpoint,self.g)
            self.assertEqual(source['kind'],'previous_run')
            self.assertTrue(source['label'].endswith('_best'))

    def test_bv_count_in_source_directory_for_each_supported_model(self):
        from desktop.run_storage import run_path
        with TemporaryDirectory() as temp:
            root=Path(temp)
            seed=root/'随机初始版图/a'
            export(self.g,self.mask.tolist(),seed)
            config=asdict(SearchConfig(evaluation_budget=1000))
            for count in (1,2,4):
                settings=(dict(kind='fixed_stadium_bv') if count==1 else
                          dict(kind='positioned_stadium_bv',via_count=count,centres_mm=[[i,0] for i in range(count)]))
                directory,info,_=new_run(root,seed/'grid.json',self.g,config,model_settings=settings)
                self.assertIn(f'随机初始版图_001_{count}个BV__',directory.name)
                self.assertEqual(info['initial_source']['bv_count'],count)
                self.assertIn(f'_{count}个BV__',run_path(root,info,1000,'已完成').name)
                self.assertIn(f'_{count}个BV__',run_path(root,info,12,'未完成').name)

    def test_bv_suffix_and_unique_token_survive_long_import_source(self):
        from desktop.run_storage import layout_metadata,run_path
        with TemporaryDirectory() as temp:
            manifest=dict(run_id='20261201-230000-1234abcd',geometry=self.g,
                config=asdict(SearchConfig()),model_settings=dict(kind='fixed_stadium_bv'))
            with patch('desktop.run_storage.source_info',return_value=dict(label='a'*200)):
                info=layout_metadata(temp,manifest,'initial.json')
            name=run_path(temp,info).name
            self.assertTrue(name.endswith('_1个BV__1234abcd'))
            self.assertLessEqual(len(name),110)

    def test_bv_name_comes_from_physics_not_source_filename(self):
        from desktop.run_storage import model_bv_count
        self.assertEqual(model_bv_count(None),0)
        with self.assertRaises(ValueError):
            model_bv_count(dict(kind='positioned_stadium_bv',via_count=4,centres_mm=[[0,0]]))

    def test_missing_random_source_is_numbered_but_not_fabricated(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            info = source_info(root, root/'随机初始版图/missing/grid.json', self.g)
            self.assertEqual(info['number'], 1)
            self.assertIsNone(info['fingerprint'])
            self.assertIn('未核验', info['label'])

    def test_actual_initial_snapshot_takes_precedence_over_changed_source(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            export(self.g, self.mask.tolist(), root/'随机初始版图/a')
            fallback = root/'initial.npz'
            np.savez(fallback, mask=1-self.mask)
            info = source_info(root, root/'随机初始版图/a/grid.json', self.g, fallback)
            direct = source_info(root, root/'随机初始版图/missing/grid.json', self.g, fallback)
            self.assertEqual(info['number'], direct['number'])

    def test_new_run_finalizes_with_actual_count_and_keeps_relative_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            export(self.g, self.mask.tolist(), root/'random/a')
            run, info, start = new_run(root, root/'random/a/grid.json', self.g, asdict(SearchConfig(evaluation_budget=1000)))
            initial_run = run
            checkpoint = run/'最优版图及S参数/best.npz'
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b'checkpoint-bytes')
            manifest = dict(run_layout=info, started_at=start, config=asdict(SearchConfig(evaluation_budget=1000)))
            summary = dict(evaluations=37, accepted_moves=4, completion_status='completed')
            run = finalize(run, manifest, summary)
            self.assertIn('_实算37_预算1000', run.parent.name)
            self.assertEqual((run/'最优版图及S参数/best.npz').read_bytes(), b'checkpoint-bytes')
            self.assertEqual(resolve_path(initial_run), run)
            self.assertFalse(initial_run.parent.exists())
            self.assertEqual(read_json(run/'归档信息.json')['initial_source']['number'], 1)
            self.assertEqual(read_json(run/'归档信息.json')['candidate_evaluations'], 37)
            self.assertEqual(read_json(run/'归档信息.json')['accepted_moves'], 4)

    def make_legacy(self, root, name, source, status=None, reason='evaluation_budget'):
        run = root/'旧方法/带通'/name
        run.mkdir(parents=True)
        config = asdict(SearchConfig(evaluation_budget=1000))
        manifest = dict(config=config, initial_grid=str(source), geometry=self.g)
        summary = dict(evaluations=42, stop_reason=reason, best_checkpoint='最优版图及S参数/best.npz')
        if status:
            manifest['completion_status'] = summary['completion_status'] = status
        write_json(run/'manifest.json', manifest)
        write_json(run/'summary.json', summary)
        best = run/'最优版图及S参数/best.npz'
        best.parent.mkdir()
        np.savez_compressed(best, mask=self.mask)
        return run

    def test_target_description_uses_transition_width(self):
        from desktop.run_storage import target_description
        from optimization.filter_target import FilterTarget
        specs = [FilterTarget('bandpass', (7.125, 8.4), ((.5, 7.125-w), (8.4+w, 20)))
                 for w in (.5, 1)]
        for peers in (None, specs):
            self.assertEqual([target_description(t, peers) for t in specs],
                             ['两侧过渡带各0.5GHz', '两侧过渡带各1GHz'])

    def test_library_tree_move_and_legacy_redirects(self):
        from desktop.organize_tree import plan, apply
        from desktop.archive import discover
        from desktop.session import recent_best_checkpoints
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = self.make_legacy(root/'optimization_results_BV', '20261129-090000-1234abcd', root/'input.json')
            active = self.make_legacy(root/'optimization_results_BV', '20261130-100000-22222222',
                                      old/'最优版图及S参数/best.npz', 'running')
            old_best = old/'最优版图及S参数/best.npz'
            moves = plan(root)
            self.assertEqual(len(moves), 1)
            backup = apply(moves, root)
            self.assertTrue((backup/'metadata.zip').is_file())
            self.assertTrue(active.exists())
            self.assertFalse(old.exists())
            new = resolve_path(old_best)
            self.assertTrue(new.is_file())
            self.assertEqual(new.relative_to(root).parts[2:4], ('51×50 · 50 μm', '2026-11-29_09-00-00'))
            self.assertEqual(discover(root)[0][0].checkpoint, new)
            self.assertIn(new, list(recent_best_checkpoints(root/'optimization_results', self.g)))
            self.assertEqual(plan(root), [])

    def test_completed_migration_preserves_data_and_rewrites_child_source(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            export(self.g, self.mask.tolist(), root/'随机初始版图/a')
            first = self.make_legacy(root, '20261129-090000-1234abcd', root/'随机初始版图/a/grid.json')
            second = self.make_legacy(root, '20261130-080000-abcd1234', first/'最优版图及S参数/best.npz')
            stopped = self.make_legacy(root, '20261130-090000-11111111', first/'最优版图及S参数/best.npz', 'interrupted', 'user_stop')
            active = self.make_legacy(root, '20261130-100000-22222222', first/'最优版图及S参数/best.npz', 'running')
            original = (first/'最优版图及S参数/best.npz').read_bytes()
            plan = plan_migration(root)
            self.assertEqual(len(plan['entries']), 2)
            self.assertEqual(len(plan['skipped']), 2)
            apply_migration(plan)
            a, b = resolve_path(first), resolve_path(second)
            self.assertEqual((a/'最优版图及S参数/best.npz').read_bytes(), original)
            self.assertTrue(stopped.is_dir() and active.is_dir())
            m = read_json(b/'manifest.json')
            self.assertEqual(Path(m['initial_grid']), a/'最优版图及S参数/best.npz')
            self.assertIn('best', b.name)
            np.testing.assert_array_equal(load_mask(first/'最优版图及S参数/best.npz', (2, 2)), self.mask)
            second_plan = plan_migration(root)
            self.assertTrue(all(e['old'] == e['new'] for e in second_plan['entries']))
            catalog = read_json(root/'结果索引.json')['runs']
            self.assertEqual(sum(r['status']=='已完成' for r in catalog), 2)
            self.assertTrue((root/'结果索引.csv').read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_denied_rename_preserves_original_and_its_resolvability(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old = root/'old'
            old.mkdir()
            (old/'data').write_bytes(b'unchanged')
            with patch.object(Path, 'rename', side_effect=PermissionError('in use')):
                with self.assertRaises(PermissionError):
                    rename_run(root, old, root/'new')
            self.assertEqual(resolve_path(old), old)
            self.assertEqual((old/'data').read_bytes(), b'unchanged')
            self.assertFalse((root/'new').exists())

    def test_no_unknown_status_or_target_is_invented(self):
        self.assertFalse(completed({'completion_status': 'running'}, {'stop_reason': 'evaluation_budget'}))
        self.assertFalse(completed({}, {'stop_reason': 'user_stop'}))
        self.assertFalse(completed({}, {'stop_reason': 'error'}))
        self.assertFalse(completed({}, {}))
        self.assertEqual(target_name({'config': {}}), '目标未记录')

    def test_pruning_keeps_nonempty_ancestors_and_never_removes_result_root(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/'results'
            leaf = root/'date'/'target'/'running'
            leaf.mkdir(parents=True)
            marker = root/'date'/'keep.txt'
            marker.write_bytes(b'preserved')
            removed = prune_empty_parents(root, leaf)
            self.assertEqual(removed, [leaf, leaf.parent])
            self.assertEqual(marker.read_bytes(), b'preserved')
            self.assertTrue(root.is_dir())
            outside = Path(temp)/'outside'
            outside.mkdir()
            self.assertEqual(prune_empty_parents(root, outside), [])
            self.assertTrue(outside.is_dir())
            self.assertEqual(prune_empty_parents(root, root), [])

    def test_cleanup_failure_does_not_hide_successful_archive_or_break_old_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old = root/'date/target/running/run'
            old.mkdir(parents=True)
            (old/'data').write_bytes(b'best-checkpoint')
            new = root/'date/target/interrupted/run'
            with patch.object(Path, 'rmdir', side_effect=PermissionError('busy')):
                self.assertEqual(rename_run(root, old, new), new)
            self.assertEqual(resolve_path(old), new)
            self.assertEqual((new/'data').read_bytes(), b'best-checkpoint')

    def test_denied_rename_removes_new_empty_parents_and_keeps_original_data(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old = root/'old/run'
            old.mkdir(parents=True)
            (old/'data').write_bytes(b'best-checkpoint')
            new = root/'new/date/target/run'
            with patch.object(Path, 'rename', side_effect=PermissionError('busy')):
                with self.assertRaises(PermissionError):
                    rename_run(root, old, new)
            self.assertFalse((root/'new').exists())
            self.assertEqual((old/'data').read_bytes(), b'best-checkpoint')
            self.assertEqual(resolve_path(old), old)

    def test_pruning_does_not_touch_linked_directories(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            leaf = root/'linked'
            leaf.mkdir()
            with patch.object(Path, 'is_junction', return_value=True):
                self.assertEqual(prune_empty_parents(root, leaf), [])
            self.assertTrue(leaf.exists())

    def test_escape_and_changed_plans_are_rejected_before_moving(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                contained(root, root.parent/'elsewhere')
            first = self.make_legacy(root, '20261129-090000-1234abcd', root/'missing.json')
            plan = plan_migration(root)
            write_json(first/'summary.json', dict(stop_reason='user_stop'))
            with self.assertRaisesRegex(ValueError, 'changed'):
                apply_migration(plan)
            self.assertTrue(first.exists())
