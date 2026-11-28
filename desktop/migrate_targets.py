"""Convert the reusable target library; preserve original files in a ZIP audit."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from desktop.presets import PRESET_ROOT, load_preset, save_preset


def organize_library(root=PRESET_ROOT, audit_root=None):
    root = Path(root).resolve()
    paths = sorted(root.glob('*.json'))
    # Parse everything before writing or deleting anything.
    targets = {p: load_preset(p) for p in paths}
    audit_root = Path(audit_root) if audit_root is not None else root.parents[1]/'output'
    audit = audit_root/f'target_library_{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}'
    audit.mkdir(parents=True, exist_ok=False)
    originals = {p: p.read_bytes() for p in paths}
    note = root/'使用说明.md'
    if note.exists():
        originals[note] = note.read_bytes()
    mapping = {}
    for old, target in targets.items():
        new = save_preset(target, root).resolve()
        if load_preset(new) != target:
            raise ValueError(f'目标转换核对失败：{old}')
        mapping[old] = new

    updates = {}
    for manifest in root.parent.rglob('manifest.json'):
        data = json.loads(manifest.read_text(encoding='utf-8'))
        changed = False
        for key in ('parameter_preset', 'final_parameter_preset'):
            value = data.get(key)
            old = Path(value).resolve() if isinstance(value, str) else None
            if old in mapping and old != mapping[old]:
                data[key] = str(mapping[old])
                changed = True
        if changed:
            originals[manifest] = manifest.read_bytes()
            updates[manifest] = data
    # The ZIP is outside the import library; algorithm settings are not re-importable targets.
    with ZipFile(audit/'originals.zip', 'x', compression=ZIP_DEFLATED) as archive:
        for path, content in originals.items():
            archive.writestr(path.relative_to(root.parent).as_posix(), content)
    with ZipFile(audit/'originals.zip') as archive:
        for path, content in originals.items():
            if archive.read(path.relative_to(root.parent).as_posix()) != content:
                raise ValueError('归档核对失败，未删除旧目标文件')
    for manifest, data in updates.items():
        temporary = manifest.with_suffix('.target-migration.tmp')
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        temporary.replace(manifest)
    for old, new in mapping.items():
        if old != new:
            old.unlink()
    note.write_text('# 设计目标文件\n\n'
                    '此目录名称保留以兼容原入口，JSON现在只保存设计目标：滤波类型、通阻带范围、'
                    '由频带间隔确定的过渡带宽度，以及通带S11、通带S21、阻带S21阈值。\n\n'
                    '在“目标与算法参数”窗口点击“导入设计目标…”或“保存设计目标”。'
                    '导入保留当前算法、预算、种子、遗传与回退设置；采样沿用范围内当前频点并补齐边界。'
                    '目标文件不保存采样或算法配置；每轮完整设置仍在该轮manifest、检查点和运行日志中。\n\n'
                    f'本次整理：{len(paths)}份文件合并为{len(set(mapping.values()))}个不同目标。'
                    f'旧文件备份与路径映射：{audit}\n', encoding='utf-8')
    report = dict(input_files=len(paths), unique_targets=len(set(mapping.values())),
                  updated_manifests=len(updates),
                  mapping={str(k): str(v) for k, v in mapping.items()},
                  manifests=[str(p) for p in updates])
    (audit/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return audit, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PRESET_ROOT)
    parser.add_argument('--audit-root', type=Path)
    args = parser.parse_args()
    audit, report = organize_library(args.root, args.audit_root)
    print(json.dumps(dict(audit=str(audit), **report), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
