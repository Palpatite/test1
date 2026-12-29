"""Read explicit design targets associated with a selected initial layout; no Qt."""
from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np

from desktop.presets import validated
from desktop.run_storage import resolve_path, read_json
from optimization.filter_target import FilterTarget


@dataclass(frozen=True)
class InitialTarget:
    target: FilterTarget | None
    source: Path | None
    is_result: bool
    dc_path_policy: str | None = None
    allow_islands: bool | None = None
    forbid_diagonal: bool | None = None


def read_initial_target(path):
    """Never infer a historical target from a folder name or current defaults.

    Explicit manifest/checkpoint targets must agree. Target description files
    that were generated using inferred defaults are deliberately ignored.
    """
    path = resolve_path(path)
    # Older random seeds sometimes carry the experiment target used at generation.
    if '随机初始版图' in path.parts:
        return InitialTarget(None, None, False)
    candidates = []
    rules = {}

    def add_rules(config):
        policy = config.get('dc_path_policy')
        if policy in ('connected', 'disconnected', 'unrestricted', 'auto'):
            rules.setdefault('dc_path_policy', policy)
        for name in ('allow_islands', 'forbid_diagonal'):
            if type(config.get(name)) is bool:
                rules.setdefault(name, config[name])

    result = False

    def add(target, source):
        if target is None:
            return
        try:
            keys = {f.name for f in fields(FilterTarget)}
            if not isinstance(target, dict) or set(target) not in (keys, keys-{'passbands'}):
                raise ValueError('目标字段不完整或包含未知字段，不使用默认值补填')
            candidates.append((validated(target), source))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'来源目标无效：{source}：{exc}') from exc

    for parent in path.parents:
        manifest = parent/'manifest.json'
        if manifest.is_file():
            data = read_json(manifest)
            if not isinstance(data, dict):
                raise ValueError(f'来源manifest不是对象：{manifest}')
            config = data.get('config')
            if isinstance(config, dict):
                result = True
                add_rules(config)
                add(config.get('target'), manifest)
                break

    def checkpoint(file):
        nonlocal result
        with np.load(file, allow_pickle=False) as data:
            result = result or 'scattering' in data or file.stem.startswith('best')
            if 'summary' in data:
                summary = json.loads(str(data['summary']))
                if not isinstance(summary, dict):
                    raise ValueError(f'检查点summary不是对象：{file}')
                config = summary.get('config', {})
                if not isinstance(config, dict):
                    raise ValueError(f'检查点config不是对象：{file}')
                add_rules(config)
                add(config.get('target'), file)
                add(summary.get('target'), file)

    if path.suffix.lower() == '.npz':
        checkpoint(path)
    elif path.suffix.lower() == '.json':
        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError(f'版图JSON不是对象：{path}')
        add(data.get('target'), path)
        # A copied exported best folder may have no parent run manifest.
        peer = path.parent/'best.npz'
        if not candidates and peer.is_file():
            with np.load(peer, allow_pickle=False) as saved:
                if not np.array_equal(saved['mask'], np.asarray(data['grid'])):
                    raise ValueError('所选网格与同目录best检查点不一致，无法确定目标')
            checkpoint(peer)

    for parent in (path.parent, path.parent.parent):
        description = parent/'optimization_target.json'
        if description.is_file():
            result = True
            data = read_json(description)
            if not isinstance(data, dict):
                raise ValueError(f'目标说明不是对象：{description}')
            if not data.get('inferred_default', False):
                add(data.get('target'), description)

    if not candidates:
        return InitialTarget(None, None, result)
    target, source = candidates[0]
    if any(t != target for t, _ in candidates[1:]):
        files = '；'.join(str(p) for _, p in candidates)
        raise ValueError(f'来源目标记录不一致，未自动导入：{files}')
    return InitialTarget(target, source, True, **rules)


def align_frequencies(text, target):
    """Keep the current sampling plan and add the imported target boundaries."""
    reset = False
    try:
        values = tuple(float(s.strip()) for s in text.replace('，', ',').split(','))
        if (not values or len(set(values)) != len(values)
                or not all(np.isfinite(v) and 0 < v <= 20 for v in values)):
            raise ValueError('Invalid samples')
    except ValueError:
        values, reset = (.5, *range(1, 21)), True
    a, b = target.span
    return target.sample_plan(values), reset
