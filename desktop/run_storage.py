"""Qt-free chronological run storage, numbered random sources and legacy moves."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from optimization.pngf_dbs_search import DBS_METHODS
from desktop.result_files import algorithm_folder, INITIAL, PROCESS, BEST, RESULT_ROOT
from desktop.profiles import LEGACY_SIC_ROOTS, RESULT_ROOTS

SCHEMA = 'test1.run-layout/v3'
SHANGHAI = timezone(timedelta(hours=8))
ALIASES = '历史路径映射.json'
REGISTRY = '随机起点编号.json'
FINISHED = {'time_limit', 'converged', 'evaluation_budget', 'genetic_budget', 'restart_no_admissible',
            'local_minimum', 'no_admissible_escape', 'escape_budget', 'genetic_no_candidates',
            'generation_budget', 'paper_initialization_exhausted', 'paper_no_admissible_offspring'}
RUN_ID = re.compile(r'(\d{8})-(\d{6})-([0-9a-f]{8})')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def safe_name(value, limit=110):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(value)).strip(' .')
    return (value or '未记录')[:limit].rstrip(' .')


def archive_root(root):
    """Legacy SiC profiles share optimization_results; dedicated substrate and external roots stay isolated."""
    root = Path(root).absolute()
    return RESULT_ROOT if root.parent == RESULT_ROOT.parent and root.name in LEGACY_SIC_ROOTS else root


def size_name(g):
    return f"{g['rows_y']}×{g['columns_x']} · {g['pixel_size']*1000:g} μm"


def target_description(target, peers=None):
    """Show only distinguishing fields in the UI, stable descriptive fields on disk."""
    from optimization.filter_target import FilterTarget, target_from
    t = target_from(target)
    defaults = FilterTarget()
    parts = []
    def widths(spec):
        return tuple(round(b-a, 12) for a, b in spec.transitions)
    def differs(field, default=False):
        return default if peers is None else any(field(p) != field(t) for p in peers)

    if t.kind == 'multiband':
        if differs(lambda p: p.stopbands, True):
            parts.append('阻带'+'、'.join(f'{a:g}-{b:g}' for a, b in t.stopbands)+'GHz')
    else:
        if differs(widths, True):
            w = widths(t)
            if len(w) == 1:
                parts.append(f'过渡带{w[0]:g}GHz')
            elif w[0] == w[1]:
                parts.append(f'两侧过渡带各{w[0]:g}GHz')
            else:
                parts.append(f'低侧过渡带{w[0]:g}GHz_高侧过渡带{w[1]:g}GHz')
        standard = (t.passband[0] if t.kind == 'lowpass' else .5,
                    t.passband[1] if t.kind == 'highpass' else 20.)
        if differs(lambda p: p.span, t.span != standard):
            parts.append(f'范围{t.span[0]:g}-{t.span[1]:g}GHz')
    for attr, label in (('pass_s11_max_db', '通带S11≤'), ('pass_s21_min_db', '通带S21≥'),
                        ('stop_s21_max_db', '阻带S21≤')):
        value = getattr(t, attr)
        if differs(lambda p: getattr(p, attr), value != getattr(defaults, attr)):
            parts.append(f'{label}{value:g}dB')
    return '_'.join(parts)


def tree_fields(manifest):
    g = manifest.get('geometry') or {}
    if not all(k in g for k in ('rows_y', 'columns_x', 'pixel_size')):
        return {}
    target = manifest['config'].get('target')
    suffix = '_'+target_description(target) if target and target.get('passband') else ''
    return dict(tree_size=size_name(g), tree_target=safe_name(target_name(manifest), 54)+suffix)


def resolve_path(path, _visited=()):
    """Resolve historical run paths after migration, including moved descendants."""
    path = Path(path)
    if path.exists() or path in _visited or len(_visited) >= 12:
        return path
    for parent in path.parents:
        mapping = parent/ALIASES
        if not mapping.is_file():
            continue
        aliases = read_json(mapping).get('paths', {})
        # Compare lexical ancestors first. Resolving every historical path is costly on Windows.
        lookup = {Path(old): new for old, new in aliases.items()}
        resolved = path.resolve()
        for old in (resolved, *resolved.parents, path.absolute(), *path.absolute().parents):
            if old not in lookup:
                continue
            new = lookup[old]
            try:
                tail = resolved.relative_to(old.resolve())
            except ValueError:
                continue
            target = Path(new)/tail
            if target.resolve().is_relative_to(parent.resolve()):
                return resolve_path(target, (*_visited, path))
    return path


def algorithm(config):
    if 'enhancement' not in config:
        return '方法未记录'
    try:
        return algorithm_folder(SimpleNamespace(
            enhancement=config.get('enhancement', 'none'),
            dbs_active=config.get('dbs_active', False),
            genetic_on_stall=config.get('genetic_on_stall', False),
            genetic_selection=config.get('genetic_selection', 'scalar'),
            scoring_mode=config.get('scoring_mode', 'all'),
            lowband_first=config.get('lowband_first', False)))
    except KeyError:
        return '方法未记录'


def timestamp(manifest, directory=None):
    if manifest.get('started_at'):
        return datetime.fromisoformat(manifest['started_at']).astimezone(SHANGHAI).strftime('%Y-%m-%d_%H-%M-%S')
    match = RUN_ID.search(manifest.get('run_id', '') or str(directory))
    return (datetime.strptime(match[1]+match[2], '%Y%m%d%H%M%S').strftime('%Y-%m-%d_%H-%M-%S')
            if match else '日期未记录')


def target_name(manifest):
    target = manifest.get('config', {}).get('target')
    if not target or not target.get('passband'):
        return '目标未记录'
    names = dict(bandpass='带通', lowpass='低通', highpass='高通', multiband='多通带')
    if target.get('kind') == 'multiband':
        bands = '及'.join(f'{a:g}-{b:g}GHz' for a, b in target['passbands'])
        return safe_name(bands+'多通带')
    a, b = target['passband']
    return safe_name(f'{a:g}-{b:g}GHz{names.get(target.get("kind"), "类型未记录")}')


def completed(manifest, summary):
    state = summary.get('completion_status', manifest.get('completion_status'))
    if state in ('running', 'interrupted', 'error') or summary.get('incomplete'):
        return False
    reason = summary.get('stop_reason', manifest.get('stop_reason'))
    return reason in FINISHED and state in (None, 'completed')


@contextmanager
def registry_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.random-source.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if __import__('os').name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if __import__('os').name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def mask_fingerprint(path, geometry, fallback=None):
    for item in (fallback, resolve_path(path)):
        if item is None or not Path(item).is_file():
            continue
        item = Path(item)
        if item.suffix.lower() == '.npz':
            with np.load(item, allow_pickle=False) as data:
                mask = data['mask']
        else:
            data = read_json(item)
            mask = np.asarray(data['grid'])
        if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
            raise ValueError(f'Invalid initial mask: {item}')
        physical = {k: geometry.get(k) for k in ('pixel_size', 'optimization_region', 'substrate', 'metal_layer', 'feed')}
        digest = hashlib.sha256(json.dumps(physical, sort_keys=True).encode())
        digest.update(str(mask.shape).encode())
        digest.update(np.asarray(mask, dtype=np.uint8).tobytes())
        return digest.hexdigest()
    return None


def random_number(root, fingerprint, path):
    with registry_lock(root):
        data = read_json(root/REGISTRY) if (root/REGISTRY).exists() else dict(schema=SCHEMA, entries=[])
        for entry in data['entries']:
            if entry['fingerprint'] == fingerprint:
                return entry['number']
        number = max((r['number'] for r in data['entries']), default=0)+1
        data['entries'].append(dict(number=number, fingerprint=fingerprint, first_recorded_path=str(path)))
        write_json(root/REGISTRY, data)
        return number


def source_info(root, grid, geometry, fallback=None, records=()):
    original, path = Path(grid), resolve_path(grid)
    text = str(original)
    random = ('随机初始版图' in text or 'random' in text.lower()
              or re.search(r'(?:^|[/\\])(?:\d+_)?(?:50um_)?(?:\d+x\d+_)?seed_\d+', text))
    error = None
    try:
        fingerprint = mask_fingerprint(path, geometry, fallback)
    except (OSError, ValueError, KeyError) as exc:
        # Preserve the source error in provenance; run_task will log/fail the load.
        fingerprint, error = None, f'{type(exc).__name__}: {exc}'
    # A completed run can itself have a random-source directory label.
    # Its best.npz belongs to that run, not to the original seed library.
    parent = next((p for p in path.parents if (p/'manifest.json').is_file()), None)
    if random and parent is None:
        # A missing file is never silently called a verified random mask.
        if fingerprint is None:
            number = random_number(Path(root), 'unverified-path:'+hashlib.sha256(text.encode()).hexdigest(), original)
            return dict(kind='random_unverified', number=number, label=f'随机初始版图_{number:03d}_源文件未核验', original_path=text,
                        resolved_path=str(path), fingerprint=None, fingerprint_error=error)
        number = random_number(Path(root), fingerprint, original)
        return dict(kind='random', number=number, label=f'随机初始版图_{number:03d}',
                    original_path=text, resolved_path=str(path), fingerprint=fingerprint)
    if 'pixel_baseline' in text:
        label, kind = '直通基线', 'baseline'
    else:
        manifest = read_json(parent/'manifest.json') if parent else None
        if manifest is None:
            match = RUN_ID.search(text)
            record = next((r for r in records if match and match[0] in str(r['old'])), None)
            if record:
                manifest, parent = record['manifest'], Path(record['old'])
        if manifest is not None:
            kind = 'previous_run'
            part = 'best' if original.stem.startswith('best') else safe_name(original.stem)
            label = f'{timestamp(manifest, parent)}_{algorithm(manifest["config"])}_{part}'
        elif RUN_ID.search(text):
            match = RUN_ID.search(text)
            kind, label = 'previous_run_unverified', f'{timestamp({}, match[0])}_方法未记录_{safe_name(original.stem)}'
        else:
            kind, label = 'imported', f'导入版图_{safe_name(original.stem, 30)}'
    return dict(kind=kind, label=safe_name(label), original_path=text,
                resolved_path=str(path), fingerprint=fingerprint, fingerprint_error=error)


def model_bv_count(settings):
    if settings is None:
        return 0
    if settings.get('kind')=='fixed_stadium_bv':
        return 1
    if settings.get('kind') in ('positioned_stadium_bv','positioned_stadium_bv_seed','hybrid_4ghz_41x40_v1','four_corner_41x40_v1'):
        positions=settings.get('centres_mm',settings.get('vias',()))
        count=settings.get('via_count',len(positions))
        if not isinstance(count,int) or isinstance(count,bool) or count<1 or count!=len(positions):
            raise ValueError('BV数量与物理位置数据不一致，不能生成结果目录名称')
        return count
    raise ValueError('未知BV物理模型，不能猜测BV数量')


def planned_generations(config):
    # Keep archived, budget-limited paper-GA runs under their original names.
    if config.get('enhancement') == 'paper_ga' and config.get('evaluation_budget') is None:
        return config.get('paper_generations')
    return None


def layout_metadata(root, manifest, grid, fallback=None, records=(), directory=None, source_root=None):
    match = RUN_ID.search(str(directory or ''))
    run_id = manifest.get('run_id') or (match[0] if match else datetime.now(SHANGHAI).strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8])
    count=model_bv_count(manifest.get('model_settings'))
    if grid is None and manifest['config'].get('dbs_template'):
        from optimization.pngf_dbs_search import TEMPLATES
        source = dict(kind='generated', label=TEMPLATES[manifest['config']['dbs_template']])
    elif grid is None and (manifest['config'].get('paper_random_start') or manifest['config'].get('dbs_random_start')):
        seed = manifest['config']['seed']
        label = '双端随机生长' if manifest['config'].get('dbs_dual_growth') else '全随机'
        if manifest['config'].get('dbs_tree_growth'):
            label = '双端树状生长'
        source = dict(kind='generated', label=f'{label}_种子{seed}', seed=seed)
    else:
        source=source_info(source_root or root, grid, manifest.get('geometry', {}), fallback, records)
    if count:
        suffix=f'_{count}个BV'
        # Keep the count and the unique run token even for a long source label.
        source['label']=safe_name(source['label'],110-len(suffix)-10)+suffix
        source['bv_count']=count
    return dict(schema=SCHEMA, root=str(Path(root).absolute()), run_id=run_id,
                date=timestamp(manifest, directory), target=target_name(manifest),
                method=algorithm(manifest['config']), budget=manifest['config'].get('evaluation_budget'),
                dbs=manifest['config'].get('enhancement') in DBS_METHODS,
                planned_generations=planned_generations(manifest['config']),
                initial_source=source, **tree_fields(manifest))


def run_path(root, info, evaluations=None, status='运行中'):
    budget = info.get('budget')
    generations = info.get('planned_generations')
    limit = f'计划{generations}代' if generations else f'预算{budget if budget is not None else "未记录"}'
    if info.get('dbs') and budget is None:
        limit = '按收敛停止'
    actual = f'_实算{evaluations}' if evaluations is not None else ''
    method = f'{info["method"]}{actual}_{limit}'
    if status != '已完成':
        method += '_'+status
    token = info['run_id'].split('-')[-1]
    if info.get('tree_size'):
        parent = Path(root)/safe_name(info['tree_target'])/safe_name(info['tree_size'])/safe_name(info['date'])
    else:
        parent = Path(root)/safe_name(info['date'])/safe_name(info['target'])
    return parent/safe_name(method)/safe_name(info['initial_source']['label']+'__'+token)


def new_run(root, grid, geometry, config, *, model_settings=None, source_root=None):
    manifest = dict(started_at=datetime.now(SHANGHAI).isoformat(timespec='seconds'), config=config, geometry=geometry)
    if model_settings is not None:
        manifest['model_settings']=model_settings
    info = layout_metadata(root, manifest, grid, source_root=source_root)
    path = run_path(root, info)
    path.mkdir(parents=True, exist_ok=False)
    return path, info, manifest['started_at']


def contained(root, path):
    root, original = Path(root).resolve(), Path(path)
    resolved = original.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f'Run path escapes its result root: {resolved}')
    return original


def prune_empty_parents(root, parent):
    """Best-effort nonrecursive pruning inside a result root; never remove root or links."""
    removed = []
    try:
        boundary = Path(root).resolve()
        parent = Path(parent)
        while True:
            if parent.is_symlink() or parent.is_junction():
                break
            resolved = parent.resolve()
            if resolved == boundary or not resolved.is_relative_to(boundary):
                break
            # rmdir checks emptiness atomically, including files created by another run.
            parent.rmdir()
            removed.append(parent)
            parent = parent.parent
    except OSError:
        # Nonempty, busy or inaccessible directories are kept. Cleanup must never
        # turn a successful archive rename into a reported optimization failure.
        pass
    return removed


def rename_run(root, source, destination):
    source, destination = contained(root, source), contained(root, destination)
    if source == destination:
        return destination
    if destination.exists():
        raise FileExistsError(f'Refuse to overwrite existing result: {destination}')
    if source.is_symlink() or source.is_junction():
        raise ValueError('Refuse to relocate linked result directories')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with registry_lock(Path(root)):
        aliases = read_json(Path(root)/ALIASES) if (Path(root)/ALIASES).is_file() else dict(schema=SCHEMA, paths={})
        for old, target in list(aliases['paths'].items()):
            if Path(target).resolve() == source.resolve():
                aliases['paths'][old] = str(destination)
        aliases['paths'][str(source)] = str(destination)
        write_json(Path(root)/ALIASES, aliases)
        # Persist the redirect before the atomic rename. If rename is denied,
        # the existing old path still wins in resolve_path; no data is lost.
        try:
            source.rename(destination)
        except OSError:
            prune_empty_parents(root, destination.parent)
            raise
    prune_empty_parents(root, source.parent)
    return destination


def describe(run, manifest, summary):
    info = manifest['run_layout']
    source = info['initial_source']
    record = dict(schema=SCHEMA, run_id=info['run_id'], start=info['date'], target=manifest['config'].get('target'),
                  method=info['method'], candidate_budget=info['budget'],
                  candidate_evaluations=summary.get('evaluations'), accepted_moves=summary.get('accepted_moves'),
                  completion_status=summary.get('completion_status', 'completed' if completed(manifest, summary) else 'unknown'),
                  completion_status_basis='saved_state' if summary.get('completion_status') else 'recorded_stop_reason',
                  stop_reason=summary.get('stop_reason'),
                  initial_source=source, original_directory=manifest.get('original_directory'))
    limit = f'试算预算：{info["budget"]}'
    if info.get('dbs') and info['budget'] is None:
        limit = 'DBS 按收敛停止，试算不限'
    if info.get('planned_generations'):
        record['planned_generations'] = info['planned_generations']
        limit = f'计划繁殖：{info["planned_generations"]} 代（试算不限）'
    write_json(run/'归档信息.json', record)
    (run/'版图来源.md').write_text(
        '# 本轮版图来源与试算数\n\n'
        f'- 开始时间：{info["date"]}（Asia/Shanghai）\n'
        f'- 方法：{info["method"]}\n- {limit}\n'
        f'- 实际候选试算：{summary.get("evaluations", "尚未结束")}\n'
        f'- 接受步数：{summary.get("accepted_moves", "未记录")}\n'
        f'- 初始版图：{source["label"]}\n- 原始来源路径：{source["original_path"]}\n'
        f'- 来源指纹：{source.get("fingerprint") or "无法核验，见原始来源路径及错误日志"}\n\n'
        '随机序号标识初始版图，不是优化随机数种子。实际试算数不是接受步数；已完成不代表电气达标。\n', encoding='utf-8')


def finalize(run, manifest, summary):
    info = manifest.get('run_layout')
    if not info or info.get('schema') != SCHEMA:
        return run
    status = '已完成' if summary.get('completion_status') == 'completed' else '未完成'
    describe(run, manifest, summary)
    # No fallible I/O after the rename: the caller must receive the new path
    # before refreshing its catalog or publishing completion events.
    return rename_run(info['root'], run, run_path(info['root'], info, summary.get('evaluations', 0), status))


def scan(root):
    records = []
    paths = []
    for folder, children, files in os.walk(root):
        if 'manifest.json' in files:
            paths.append(Path(folder)/'manifest.json')
            # Snapshot folders contain exports, never nested optimization runs.
            children[:] = [name for name in children if name not in (INITIAL, PROCESS, BEST)]
    for path in sorted(paths):
        manifest = read_json(path)
        if not isinstance(manifest.get('config'), dict) or 'initial_grid' not in manifest:
            continue
        summary = read_json(path.parent/'summary.json') if (path.parent/'summary.json').exists() else {}
        records.append(dict(old=str(path.parent.resolve()), manifest=manifest, summary=summary,
                            complete=completed(manifest, summary)))
    return records


def update_catalog(root):
    """Readable actual counts and sources; incomplete runs are clearly separated."""
    root = Path(root)
    rows = []
    for record in scan(root):
        m, s, directory = record['manifest'], record['summary'], Path(record['old'])
        info = m.get('run_layout', {})
        status = ('已完成' if record['complete'] else
                  '未完成或异常' if s.get('stop_reason') in ('user_stop', 'error') else
                  '运行中' if s.get('completion_status', m.get('completion_status')) == 'running' else '状态未确认')
        g = m.get('geometry', {})
        rows.append(dict(time=timestamp(m, directory), target=target_name(m),
                         method=algorithm(m['config']), evaluations=s.get('evaluations'),
                         budget=m['config'].get('evaluation_budget'),
                         planned_generations=planned_generations(m['config']),
                         source=info.get('initial_source', {}).get('label', '未归档，见原始来源路径'),
                         source_path=m.get('initial_grid_original', m['initial_grid']), status=status,
                         directory=str(directory.relative_to(root.resolve())),
                         dimensions=(f'{g.get("rows_y", "?")}×{g.get("columns_x", "?")} / '
                                     f'{g["pixel_size"]*1000:g}μm' if g.get('pixel_size') else '尺寸未记录'),
                         run_id=info.get('run_id', directory.name)))
    rows.sort(key=lambda r: r['time'], reverse=True)
    with registry_lock(root):
        write_json(root/'结果索引.json', dict(schema=SCHEMA, runs=rows))
        temporary = root/('结果索引.'+uuid4().hex+'.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['时间', '目标', '方法', '实际试算数', '试算预算', '初始版图来源', '完成状态', '结果目录', '尺寸', '原始来源路径', '运行ID'])
            for r in rows:
                fields = ('time', 'target', 'method', 'evaluations', 'budget', 'source', 'status',
                          'directory', 'dimensions', 'source_path', 'run_id')
                writer.writerow(['不限' if k == 'budget' and r.get('planned_generations') else r[k] for k in fields])
        temporary.replace(root/'结果索引.csv')
        lines = ['# 优化结果索引', '', '按目标与规格 → 尺寸 → 日期 → 方法和试算数量 → 初始来源保存。已完成指按停止条件结束，不代表达到电气指标。',
                 '随机起点编号在本尺寸实验目录内保持稳定，与搜索随机数种子不同。', '',
                 '| 时间 | 目标 | 方法 | 实际试算 / 预算 | 初始来源 | 状态 | 结果 |', '|---|---|---|---|---|---|---|']
        for r in rows:
            limit = '不限' if r.get('planned_generations') else r['budget']
            text = f'| {r["time"]} | {r["target"]} | {r["method"]} | {r["evaluations"] if r["evaluations"] is not None else "未记录"} / {limit} | {r["source"]} | {r["status"]} | [打开](<{Path(r["directory"]).as_posix()}>) |'
            lines.append(text)
        (root/'结果索引.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return rows


def plan_migration(root):
    root = Path(root).resolve()
    records = scan(root)
    entries = []
    for record in sorted(records, key=lambda r: timestamp(r['manifest'], r['old'])):
        if not record['complete']:
            continue
        manifest, old = record['manifest'], Path(record['old'])
        fallback = old/INITIAL/'accepted_00000.npz'
        if not fallback.exists():
            fallback = old/'accepted_00000.npz'
        info = manifest.get('run_layout') or layout_metadata(
            root, manifest, manifest['initial_grid'], fallback, records, old)
        info.update(tree_fields(manifest))
        destination = run_path(root, info, record['summary'].get('evaluations'), '已完成')
        entries.append(dict(old=str(old), new=str(destination), info=info,
                            manifest_sha256=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),
                            summary_sha256=hashlib.sha256((old/'summary.json').read_bytes()).hexdigest()))
    return dict(schema=SCHEMA, root=str(root), entries=entries,
                skipped=[dict(path=r['old'], status=r['summary'].get('completion_status', r['manifest'].get('completion_status', '未确认')),
                              reason=r['summary'].get('stop_reason')) for r in records if not r['complete']])


def apply_migration(plan):
    root = Path(plan['root'])
    destinations = set()
    # Check every source before the first move; apply never merges or deletes runs.
    for entry in plan['entries']:
        old, new = contained(root, entry['old']), contained(root, entry['new'])
        if new.resolve() in destinations:
            raise FileExistsError(f'Duplicate destination in migration plan: {new}')
        destinations.add(new.resolve())
        if hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest() != entry['manifest_sha256']:
            raise ValueError(f'Run changed after planning: {old}')
        if hashlib.sha256((old/'summary.json').read_bytes()).hexdigest() != entry['summary_sha256']:
            raise ValueError(f'Run summary changed after planning: {old}')
        if not completed(read_json(old/'manifest.json'), read_json(old/'summary.json')):
            raise ValueError(f'Run is no longer completed: {old}')
        if old != new and new.exists():
            raise FileExistsError(new)
    for entry in plan['entries']:
        old = Path(entry['old'])
        manifest, summary = read_json(old/'manifest.json'), read_json(old/'summary.json')
        manifest.setdefault('original_directory', str(old))
        manifest['run_id'] = entry['info']['run_id']
        manifest['run_layout'] = entry['info']
        new = rename_run(root, old, entry['new'])
        write_json(new/'manifest.json', manifest)
        describe(new, manifest, summary)
    # Fix stored sources of completed runs only; never race a running worker.
    for entry in plan['entries']:
        new = Path(entry['new'])
        manifest = read_json(new/'manifest.json')
        manifest.setdefault('initial_grid_original', manifest['initial_grid'])
        manifest['initial_grid'] = str(resolve_path(manifest['initial_grid']))
        manifest['run_layout']['initial_source']['resolved_path'] = manifest['initial_grid']
        write_json(new/'manifest.json', manifest)
        describe(new, manifest, read_json(new/'summary.json'))
    write_json(root/'结果整理记录.json', plan)
    update_catalog(root)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.apply:
        plan = read_json(args.plan)
        if Path(plan['root']).resolve() != args.root.resolve():
            parser.error('Plan root does not match requested result root')
        apply_migration(plan)
    else:
        plan = plan_migration(args.root)
        write_json(args.plan, plan)
    print(json.dumps(dict(root=plan['root'], completed=len(plan['entries']),
                          skipped=len(plan['skipped']), applied=args.apply), ensure_ascii=False))
