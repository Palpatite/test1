"""Explicit, repeatable organization of seed libraries and design-only presets."""
import argparse
import json
from pathlib import Path

from desktop.presets import load_preset, save_preset
from desktop.run_storage import ALIASES, read_json, rename_run, write_json


def organize(root):
    root = Path(root).resolve()
    report = dict(seeds=[], targets=[], rejected_targets=[])
    replacements = {}
    for results in sorted(root.glob('optimization_results*')):
        if not results.is_dir() or results.is_symlink() or results.is_junction():
            continue
        library = results/'随机初始版图'
        groups = {}
        for grid in library.rglob('grid.json'):
            groups.setdefault(grid.parent.parent, []).append(grid)
        for parent, grids in sorted(groups.items()):
            # Reserve existing short names to keep repeat runs stable.
            used = {int(p.name[2:]) for p in parent.iterdir()
                    if p.is_dir() and p.name.startswith('随机') and p.name[2:].isdigit()}
            for grid in sorted(grids):
                old = grid.parent
                if old.name.startswith('随机') and old.name[2:].isdigit():
                    new = old
                else:
                    number = next(n for n in range(1, 10000) if n not in used)
                    used.add(number)
                    new = parent/f'随机{number:03d}'
                if not new.resolve().is_relative_to(library.resolve()):
                    raise ValueError('Seed destination escaped the library')
                rename_run(results, old, new)
                data_name = new/(new.name+'.json')
                if data_name.exists():
                    raise FileExistsError(data_name)
                (new/'grid.json').rename(data_name)
                picture = new/'layout.png'
                if picture.exists():
                    picture.rename(new/(new.name+'.png'))
                aliases = read_json(results/ALIASES)
                aliases['paths'][str(old/'grid.json')] = str(data_name)
                aliases['paths'][str(new/'grid.json')] = str(data_name)
                aliases['paths'][str(old/'layout.png')] = str(new/(new.name+'.png'))
                write_json(results/ALIASES, aliases)
                replacements[str(old/'grid.json')] = str(data_name)
                replacements[str(old/'layout.png')] = str(new/(new.name+'.png'))
                replacements[str(old)] = str(new)
                report['seeds'].append(dict(old=str(old), new=str(new), data=str(data_name)))
        old_targets = results/'目标与算法参数'
        for path in sorted(old_targets.glob('*.json')):
            try:
                target = load_preset(path)
            except (OSError, ValueError, TypeError) as exc:
                report['rejected_targets'].append(dict(path=str(path), error=str(exc)))
                continue
            saved = save_preset(target, root/'design_targets')
            # Verify the design survived normalization before removing the duplicate.
            if load_preset(saved) != target:
                raise ValueError(f'Target verification failed: {saved}')
            report['targets'].append(dict(old=str(path), new=str(saved)))
            aliases = read_json(root/ALIASES) if (root/ALIASES).exists() else dict(paths={})
            aliases['paths'][str(path)] = str(saved)
            write_json(root/ALIASES, aliases)
            path.unlink()
        if old_targets.is_dir() and not any(old_targets.iterdir()):
            old_targets.rmdir()

    substitutions = []
    for old, new in sorted(replacements.items(), key=lambda item: -len(item[0])):
        substitutions.extend(((old, new), (old.replace('\\', '/'), new.replace('\\', '/')),
                              (str(Path(old).relative_to(root)), str(Path(new).relative_to(root)))))

    def replace(value):
        if isinstance(value, str):
            for a, b in substitutions:
                if value == a or value.startswith(a+'\\') or value.startswith(a+'/'):
                    return b+value[len(a):]
            return value
        if isinstance(value, list):
            return [replace(v) for v in value]
        if isinstance(value, dict):
            return {k: replace(v) for k, v in value.items()}
        return value

    # Update mutable seed/cache indexes; historical runs keep original paths with aliases.
    indexes = list((root/'output').glob('*bv*/*.json'))
    indexes += list((root/'output').glob('*bv*inventory*.json'))
    indexes += list((root/'output').glob('*bv*queue*.json'))
    indexes += list((root/'output').glob('dispersed_bv_seeds*/*.json'))
    for path in set(indexes):
        if path.stat().st_size > 2_000_000:
            continue
        data = read_json(path)
        changed = replace(data)
        if data != changed:
            write_json(path, changed)
    for item in report['seeds']:
        for path in Path(item['new']).glob('*.json'):
            data = read_json(path)
            changed = replace(data)
            if data != changed:
                write_json(path, changed)
    record = root/'output'/'library_organization_20261203.json'
    if not record.exists():
        write_json(record, report)
    elif any(report.values()):
        previous = read_json(record)
        for key, rows in report.items():
            previous.setdefault(key, []).extend(rows)
        write_json(record, previous)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = organize(args.root)
    print(json.dumps({key: len(value) for key, value in result.items()}))
