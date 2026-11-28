"""Qt-free design-target files; search settings and sampling are never imported."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from desktop.result_files import RESULT_ROOT
from optimization.filter_target import FilterTarget


# Retain the established directory for existing shortcuts and run references.
PRESET_ROOT = RESULT_ROOT/'目标与算法参数'
SCHEMA = 'test1.design-target/v1'
LEGACY_SCHEMA = 'test1.optimization-preset/v1'


def validated(target):
    target = target if isinstance(target, FilterTarget) else FilterTarget(**target)
    values = (*target.passband, *(v for band in target.stopbands for v in band),
              target.pass_s11_max_db, target.pass_s21_min_db, target.stop_s21_max_db)
    if any(type(v) not in (int, float) for v in values):
        raise ValueError('目标频率和S参数阈值必须为数值')
    # 8 and 8.0 must deduplicate to the same design target.
    return FilterTarget(target.kind, tuple(map(float, target.passband)),
                        tuple(tuple(map(float, b)) for b in target.stopbands),
                        float(target.pass_s11_max_db), float(target.pass_s21_min_db),
                        float(target.stop_s21_max_db))


def payload(target):
    return dict(schema=SCHEMA, target=asdict(validated(target)))


def save_preset(target, root=None):
    t = validated(target)
    data = payload(t)
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]
    band = lambda b: f'{b[0]:g}-{b[1]:g}'
    kind = dict(lowpass='低通', bandpass='带通', highpass='高通')[t.kind]
    name = (f'{kind}_通{band(t.passband)}GHz_阻{"及".join(band(b) for b in t.stopbands)}GHz_'
            f'S11{t.pass_s11_max_db:g}_通S21{t.pass_s21_min_db:g}_阻S21{t.stop_s21_max_db:g}_{digest}.json')
    directory = Path(root) if root is not None else PRESET_ROOT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/name
    text = json.dumps(data, ensure_ascii=False, indent=2)+'\n'
    try:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(text)
    except FileExistsError:
        if json.loads(path.read_text(encoding='utf-8')) != json.loads(text):
            raise ValueError(f'目标文件已存在且内容不同，未覆盖：{path}')
    return path


def load_preset(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('请选择test1设计目标JSON文件')
    try:
        if data.get('schema') == SCHEMA:
            if set(data) != {'schema', 'target'}:
                raise ValueError('设计目标文件只能包含schema和target，不含算法或采样设置')
            target = data['target']
        elif data.get('schema') == LEGACY_SCHEMA:
            # Old algorithm fields may be obsolete: deliberately do not parse them.
            target = data['config']['target']
        else:
            raise ValueError('请选择test1设计目标JSON文件（也支持旧版预设）')
        if not isinstance(target, dict) or set(target) != set(asdict(FilterTarget())):
            raise ValueError('设计目标字段不完整或包含未知字段')
        return validated(target)
    except (KeyError, TypeError) as exc:
        raise ValueError(f'目标文件格式不正确：{exc}') from exc
