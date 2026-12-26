"""Move saved library runs into the shared target/geometry/time tree. Preview by default."""
import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from desktop.archive import discover, deletion_root
from desktop.profiles import ISOLATED_SUBSTRATE_ROOTS
from desktop.run_storage import (ALIASES, SCHEMA, describe, read_json, registry_lock,
                                 resolve_path, run_path, tree_fields, update_catalog,
                                 write_json, prune_empty_parents, contained)
from geometry.pixel_design import ROOT


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan(root=ROOT):
    root = Path(root).resolve()
    base = root/'optimization_results'
    records, errors = discover(root)
    if errors:
        raise ValueError('\n'.join(errors))
    moves, destinations = [], set()
    for r in records:
        if r.random_seed:
            continue
        old = r.directory
        source_root = deletion_root(r, root)
        target_base = source_root if source_root.name in ISOLATED_SUBSTRATE_ROOTS else base
        if old.is_relative_to(target_base) and len(old.relative_to(target_base).parts) == 5:
            expected = tree_fields(r.manifest).get('tree_target')
            if not expected or old.relative_to(target_base).parts[0] == expected:
                continue
        info = deepcopy(r.manifest.get('run_layout'))
        if not info:
            # Older snapshots may have no summary or no trustworthy source number.
            info = dict(schema=SCHEMA, run_id=old.name, date=r.date, target=r.target,
                        method=r.method, budget=r.manifest['config'].get('evaluation_budget'),
                        initial_source=dict(kind='legacy', label='历史起点_'+r.source,
                                            original_path=r.manifest['initial_grid']))
        info.update(root=str(target_base), **tree_fields(r.manifest))
        status = {'完成': '已完成', '未完成': '未完成'}.get(r.status, r.status)
        dest = run_path(target_base, info, r.summary.get('evaluations'), status)
        contained(target_base, dest)
        if dest.exists() or dest in destinations:
            raise FileExistsError(dest)
        destinations.add(dest)
        moves.append(dict(old=old, dest=dest, base=source_root, target_base=target_base, info=info,
                          best=r.checkpoint.relative_to(old), fingerprint=digest(r.checkpoint),
                          manifest=r.manifest, summary=r.summary))
    return moves


def apply(moves, root=ROOT):
    root = Path(root).resolve()
    if not moves:
        return
    base = root/'optimization_results'
    redirects = {str(m['old']): str(m['dest']) for m in moves}
    backup = root/'output'/datetime.now().strftime('tree_migration_%Y%m%d_%H%M%S_%f')
    backup.mkdir(parents=True, exist_ok=False)
    write_json(backup/'paths.json', redirects)
    with registry_lock(root):
        aliases = read_json(root/ALIASES) if (root/ALIASES).exists() else dict(paths={})
        with ZipFile(backup/'metadata.zip', 'x', ZIP_DEFLATED) as z:
            if (root/ALIASES).is_file():
                z.write(root/ALIASES, ALIASES)
            for m in moves:
                old, dest = m['old'], m['dest']
                contained(root, old)
                contained(m.get('target_base', base), dest)
                if (old.is_symlink() or old.is_junction() or dest.exists()
                        or read_json(old/'manifest.json') != m['manifest']
                        or (read_json(old/'summary.json') if (old/'summary.json').exists() else {}) != m['summary']
                        or digest(old/m['best']) != m['fingerprint']):
                    raise ValueError(f'运行状态或位置有变化，请重新检查 {old}')
                for name in ('manifest.json', 'summary.json', '归档信息.json', '版图来源.md'):
                    if (old/name).is_file():
                        z.write(old/name, (old/name).relative_to(root))
        # Publish redirects first. Existing files take precedence until each atomic move.
        aliases['paths'].update(redirects)
        write_json(root/ALIASES, aliases)
        for m in moves:
            old, dest = m['old'], m['dest']
            dest.parent.mkdir(parents=True, exist_ok=True)
            old.rename(dest)
            prune_empty_parents(m['base'], old.parent)
        for m in moves:
            old, dest, info = m['old'], m['dest'], m['info']
            manifest = deepcopy(m['manifest'])
            manifest.setdefault('original_directory', str(old))
            manifest.setdefault('initial_grid_original', manifest['initial_grid'])
            manifest['initial_grid'] = str(resolve_path(manifest['initial_grid']))
            info['initial_source']['resolved_path'] = manifest['initial_grid']
            manifest.update(run_layout=info, run_id=info['run_id'])
            write_json(dest/'manifest.json', manifest)
            describe(dest, manifest, m['summary'])
            if resolve_path(old/m['best']) != dest/m['best'] or digest(dest/m['best']) != m['fingerprint']:
                raise ValueError(f'检查点核对失败 {dest}')
    for folder in {m['base'] for m in moves} | {m.get('target_base', base) for m in moves}:
        update_catalog(folder)
    return backup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Move verified saved runs, leaving live runs alone')
    args = parser.parse_args()
    moves = plan()
    print('待整理轮次', len(moves))
    if args.apply:
        print('迁移记录和元数据备份', apply(moves))
    else:
        for m in moves:
            print(m['old'], '->', m['dest'])
