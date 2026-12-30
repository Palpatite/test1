"""Qt-free desktop run adapter, snapshots, and cooperative controls."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from threading import Condition
from time import monotonic
import traceback

import numpy as np

from geometry.pixel_design import load_geometry, baseline_directory, geometry_tag
from optimization.pngf_dbs_search import DBS_METHODS, MULTISCALE
from optimization.mom_search import search_mom
from optimization.filter_target import target_from
from optimization.pixel_topology import connection_requirement, path_policy
from desktop.presets import save_preset
from simulation.mom_device import ROOT
from simulation.mom_global_pngf import Store, table_directory
from desktop.result_files import (RESULT_ROOT, INITIAL, PROCESS, BEST, algorithm_folder,
                                  target_folder, snapshot_path, export_images, save_target_description, results_directory,
                                  discard_run)
from desktop.run_storage import (archive_root, new_run, run_path, mask_fingerprint, finalize, resolve_path, write_json, update_catalog, prune_empty_parents,
                                 registry_lock, ALIASES, read_json, timestamp, completed)

DEFAULT_GRID = baseline_directory()/'grid.json'
_SEED_ROOT = RESULT_ROOT/'随机初始版图'/'连通'
DISTRIBUTED_GRIDS = tuple(_SEED_ROOT/f'{geometry_tag()}_seed_{n}'/'grid.json'
                          for n in (2026112101, 2026112102, 2026112103))
DEFAULT_FREQS = (.5, *range(1, 21))
SOURCE = 'PNGF v2 优化采样 · 准静态 PEEC · 未经ADS校准'


def parse_frequencies(value, target=None):
    target = target_from(target)
    ghz = tuple(sorted(float(x) for x in value.replace('，', ',').split(',')))
    if (not ghz or len(set(ghz)) != len(ghz) or not all(np.isfinite(f) and 0 < f <= 20 for f in ghz)
            or any(not any(abs(f-edge) <= 1e-8 for f in ghz) for edge in target.endpoints)):
        raise ValueError(f'频率必须互异、在 (0, 20] GHz 内，并包含频带边界 {target.endpoints}')
    return ghz


def load_mask(path, shape, geometry=None, *, supported_model_features=()):
    path = resolve_path(path)
    saved_geometry = None
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as data:
            if ('requires_model_features' in data and
                    set(map(str,data['requires_model_features'].ravel()))-set(supported_model_features)):
                raise ValueError('此检查点要求BV等扩展模型，不能导入普通平面PNGF入口')
            mask = data['mask']
            if 'summary' in data:
                saved_geometry = json.loads(str(data['summary'])).get('geometry')
        if saved_geometry is None:
            for parent in (path.parent, path.parent.parent):
                manifest = parent/'manifest.json'
                if manifest.is_file():
                    saved_geometry = json.loads(manifest.read_text(encoding='utf-8')).get('geometry')
                    break
    elif path.suffix.lower() == '.json':
        data = json.loads(path.read_text(encoding='utf-8'))
        if set(data.get('requires_model_features',()))-set(supported_model_features):
            raise ValueError('版图要求额外模型特性 '+str(data['requires_model_features'])+
                             '；当前普通PNGF入口不支持BV等扩展，不能当作普通M1版图求解')
        if data.get('row_direction', 'increasing y') != 'increasing y':
            raise ValueError('版图行方向必须是 increasing y')
        mask = np.asarray(data['grid'])
        saved_geometry = data.get('geometry')
    else:
        raise ValueError('请选择工程网格 JSON 或检查点 NPZ')
    if mask.shape != shape or not np.isin(mask, (0, 1)).all():
        raise ValueError(f'版图必须是 {shape[0]} 行 × {shape[1]} 列的二值矩阵')
    if geometry is not None:
        pitch = saved_geometry.get('pixel_size') if saved_geometry else None
        if pitch is None and (path.parent/'pixels.csv').is_file():
            import csv
            with (path.parent/'pixels.csv').open(encoding='utf-8-sig') as stream:
                pitch = float(next(csv.DictReader(stream))['width_mm'])
        if pitch is not None and not np.isclose(pitch, geometry['pixel_size'], rtol=0, atol=1e-12):
            raise ValueError(f'所选版图是 {pitch*1000:g} μm 像素，当前为 {geometry["pixel_size"]*1000:g} μm；请回看历史结果或选择新尺寸起点')
    return mask.astype(bool)


class RunControl:
    def __init__(self):
        self._condition = Condition()
        self._pause = self._stop = False
        self._discard = False
        self._genetic_patience = None

    def set_genetic_patience(self, value):
        if type(value) is not int or not 1 <= value <= 100000:
            raise ValueError('遗传停滞阈值须为1–100000次')
        with self._condition:
            self._genetic_patience = value

    def genetic_patience(self):
        with self._condition:
            return self._genetic_patience

    def pause(self):
        with self._condition:
            if not self._stop:
                self._pause = True

    def resume(self):
        with self._condition:
            self._pause = False
            self._condition.notify_all()

    def stop(self, *, save=True):
        with self._condition:
            self._stop = True
            self._discard = self._discard or not save
            self._condition.notify_all()

    @property
    def stop_requested(self):
        with self._condition:
            return self._stop

    @property
    def discard_requested(self):
        with self._condition:
            return self._discard

    def boundary(self, report):
        with self._condition:
            if self._pause and not self._stop:
                report('paused')
                self._condition.wait_for(lambda: not self._pause or self._stop)
                if not self._stop:
                    report('running')
            return not self._stop


@dataclass(frozen=True)
class Snapshot:
    step: int
    evaluation: int
    accepted_best: bool
    mask: np.ndarray
    scattering: np.ndarray
    metrics: dict
    action: str = 'search'


@dataclass(frozen=True)
class InitialResponse:
    frequencies: tuple
    snapshot: Snapshot
    saved_path: Path | None = None
    source: str = 'PNGF'


def read_initial_response(path, mask, geometry, model=None):
    """Read samples paired with this mask, using the source run's original frequencies."""
    from desktop.model_selection import metadata, model_from_metadata

    path = resolve_path(path)
    if path.suffix.lower() == '.npz':
        candidates = (path,)
    else:
        candidates = tuple(p for p in (path.with_name('best.npz'), path.with_name('accepted_00000.npz'))
                           if p.is_file())

    def response(frequencies, scattering, file, source='PNGF'):
        f = np.asarray(frequencies, dtype=float)
        s = np.asarray(scattering, dtype=complex)
        if (f.ndim != 1 or not len(f) or not np.isfinite(f).all()
                or not ((f > 0) & (f <= 20)).all() or len(np.unique(f)) != len(f)
                or s.shape != (len(f), 2, 2) or not np.isfinite(s).all()):
            raise ValueError(f'历史 S 参数格式或采样无效：{file.name}')
        order = np.argsort(f)
        return InitialResponse(tuple(f[order]), Snapshot(0, 0, False, mask, s[order], {}), file, source)

    for candidate in candidates:
        with np.load(candidate, allow_pickle=False) as saved:
            if not {'mask', 'scattering', 'frequencies_ghz'}.issubset(saved.files):
                continue
            info = metadata(candidate)
            saved_model = model_from_metadata(info, geometry)
            saved_geometry = info.get('geometry') or {}
            keys = ('pixel_size', 'rows_y', 'columns_x', 'optimization_region', 'substrate', 'feed', 'metal_layer')
            if (not np.array_equal(mask, saved['mask'])
                    or getattr(saved_model, 'settings', None) != getattr(model, 'settings', None)
                    or any(saved_geometry[key] != geometry[key] for key in keys if key in saved_geometry)):
                raise ValueError(f'所选版图与 {candidate.name} 的掩码或物理设置不一致')
            source = {'direct PEEC': 'PEEC 直接求解',
                      'PEEC / Schur + direct checks': 'PEEC 补点复算'}.get(info.get('source'), 'PNGF')
            return response(saved['frequencies_ghz'], saved['scattering'], candidate, source)

    # Support copied export folders that still have the original grid and CSV report.
    csv_path = path.with_name('s_parameters.csv')
    report_path = path.with_name('s_parameters_summary.json')
    if path.name == 'grid.json' and csv_path.is_file() and report_path.is_file():
        import csv

        report = read_json(report_path)
        if 'PNGF' not in report.get('source', ''):
            return None
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        f = [float(row['frequency_GHz']) for row in rows]
        if f != report.get('frequencies_ghz'):
            raise ValueError('已保存的CSV与S参数报告频点不一致')
        s = [[[complex(float(row[f'S{i}{j}_real']), float(row[f'S{i}{j}_imag'])) for j in (1, 2)]
              for i in (1, 2)] for row in rows]
        return response(f, s, csv_path)
    return None


def traces(scattering):
    return 20*np.log10(np.maximum(np.abs(scattering[:, (0, 1), 0]), 1e-15))


def extrema(ghz, scattering, target=None):
    target = target_from(target)
    ghz = np.asarray(ghz)
    db = traces(scattering)
    p = np.flatnonzero([target.is_passband(f) for f in ghz])
    s = np.flatnonzero(np.logical_or.reduce([(ghz >= a-1e-8) & (ghz <= b+1e-8)
                                            for a, b in target.stopbands]))
    if not len(p) or not len(s):
        raise ValueError('缺少通带或阻带样点')
    indexes = (p[np.argmax(db[p, 0])], p[np.argmin(db[p, 1])], s[np.argmax(db[s, 1])])
    return tuple((float(db[i, col]), float(ghz[i])) for i, col in zip(indexes, (0, 1, 1)))


def load_touchstone(path):
    """Read Touchstone 1.x two-port data at 50 Ω; never interpolate or resample."""
    option, tokens = None, []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.split('!', 1)[0].strip()
        if not line:
            continue
        if line.startswith('#'):
            option = line[1:].lower().split()
        else:
            tokens.extend(line.split())
    units = dict(hz=1e-9, khz=1e-6, mhz=1e-3, ghz=1)
    if (option is None or len(option) != 5 or option[0] not in units or option[1] != 's'
            or option[2] not in ('ri', 'ma', 'db') or option[3] != 'r' or float(option[4]) != 50):
        raise ValueError('需要带选项行的 Touchstone 1.x 双端口 S 参数，参考阻抗为 50 Ω')
    data = np.asarray(tokens, dtype=float).reshape(-1, 9)
    ghz = data[:, 0]*units[option[0]]
    if not len(ghz) or not np.isfinite(data).all() or ghz[0] < 0 or np.any(np.diff(ghz) <= 0):
        raise ValueError('外部曲线频率必须按递增排列，且数据必须是有限数')
    a, b = data[:, 1::2], data[:, 2::2]
    if option[2] == 'ri':
        values = a + 1j*b
    else:
        mag = a if option[2] == 'ma' else 10**(a/20)
        values = mag*np.exp(1j*np.deg2rad(b))
    if not np.isfinite(values).all():
        raise ValueError('外部曲线转换后包含无效值')
    return ghz, values.reshape(-1, 2, 2).transpose(0, 2, 1)


class Session:
    """Tracks accepted snapshots only; viewing history never changes the incumbent."""
    def __init__(self):
        self.previous = self.current = self.best = None
        self.best_updates = 0
        self.history = []

    def accept_event(self, event):
        snap = Snapshot(event['accepted_moves'], event['evaluation'], event['best_update'],
                        event['mask'], event['scattering'], event['metrics'], event.get('action', 'search'))
        self.add(snap)
        return snap

    def add(self, snap):
        self.previous, self.current = self.current, snap
        self.history.append(snap)
        if self.best is None or snap.accepted_best:
            self.best = snap
            self.best_updates += int(snap.accepted_best)

    def resampled(self, snap):
        if (self.current is None or self.current.step != snap.step or
                not np.array_equal(self.current.mask,snap.mask) or self.current is not self.best):
            raise ValueError('补频只能更新当前最优版的采样数据')
        self.history[-1] = self.best = self.current = snap

    def best_before(self, step):
        return next((s for s in reversed(self.history)
                     if s.step < step and (s.step == 0 or s.accepted_best)), None)


def read_finished_run(directory, shape, geometry=None):
    """Read saved accepted samples, including interrupted runs, without resuming search."""
    directory = resolve_path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    saved_geometry = manifest['geometry']
    shape = (saved_geometry['rows_y'], saved_geometry['columns_x'])
    ghz = tuple(manifest['frequencies_ghz'])
    parse_frequencies(','.join(map(str, ghz)), manifest.get('config', {}).get('target'))
    state = Session()
    version = manifest.get('storage_version', 1)
    journal = directory/PROCESS/'accepted.jsonl' if version == 2 else directory/'accepted.jsonl'
    if not journal.is_file():
        raise ValueError('本轮尚未保存有效接受版图，仅有配置和状态，无法回看S参数')
    for line in journal.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        step = row['step']
        if step != len(state.history) or row['model_identity'] != manifest['model_identity']:
            raise ValueError('运行记录的步数或模型指纹不一致')
        sample_grid = tuple(row['metrics'].get('sample_ghz',ghz))
        if sample_grid not in [tuple(grid) for grid in manifest.get('sample_plans',[ghz])]:
            raise ValueError('历史频点与本轮采样计划不符')
        with np.load(snapshot_path(directory, step, version), allow_pickle=False) as data:
            mask, s = data['mask'], data['scattering']
            if (mask.shape != shape or not np.isin(mask, (0, 1)).all()
                    or s.shape != (len(sample_grid), 2, 2) or not np.isfinite(s).all()
                    or tuple(data['frequencies_ghz']) != sample_grid):
                raise ValueError('已保存版图或 S 参数采样不一致')
        state.add(Snapshot(step, row['evaluation'], row['best_update'], mask, s, row['metrics'],
                           row.get('action', 'search')))
    if state.current is None or state.current.step != summary['accepted_moves']:
        raise ValueError('缺少已完成的接受版图记录')
    return manifest, summary, ghz, state


def recent_best_checkpoints(root, geometry):
    """Newest saved runs for this profile, independent of which structure was used."""
    from desktop.model_selection import STRUCTURES

    runs = []
    fields = ('rows_y', 'columns_x', 'pixel_size', 'optimization_region', 'feed', 'substrate', 'metal_layer')
    bases = {Path(str(root) + structure.suffix) for structure in STRUCTURES.values()}
    for base in sorted(bases | {Path(root), archive_root(root)}):
        # The dated archive and the older algorithm/target/run layout. Never scan snapshots.
        for pattern in ('20*/*/*/*/summary.json', '*/*/20*/summary.json', '*/*/20*/*/*/summary.json'):
            for path in base.glob(pattern):
                directory = path.parent
                try:
                    summary = read_json(path)
                    manifest = read_json(directory/'manifest.json')
                    status = summary.get('completion_status', manifest.get('completion_status'))
                    if (status in ('running', 'error', 'discarded') or summary.get('discarded')
                            or summary.get('stop_reason') == 'error'
                            or summary.get('best_available') is False):
                        continue
                    if not (status == 'completed' or completed(manifest, summary)
                            or summary.get('stop_reason') == 'user_stop'):
                        continue
                    saved = manifest.get('geometry') or {}
                    if any(saved[k] != geometry.get(k) for k in fields if k in saved):
                        continue
                    date = timestamp(manifest, directory)
                    if date == '日期未记录':
                        date = directory.relative_to(base).parts[0]
                    if date.startswith('20'):
                        runs.append((date, directory, summary))
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    print(f'跳过无法读取的历史记录 {directory}：{exc}')
    for _, directory, summary in sorted(runs, key=lambda item: item[:2], reverse=True):
        try:
            checkpoint = best_checkpoint(directory, summary=summary)
            if checkpoint.is_file():
                yield checkpoint
        except (OSError, TypeError, ValueError) as exc:
            print(f'跳过无效检查点 {directory}：{exc}')


def best_checkpoint(directory, *, summary=None):
    directory = resolve_path(directory)
    if summary is None and (directory/'summary.json').is_file():
        summary = read_json(directory/'summary.json')
    name = (summary or {}).get('best_checkpoint')
    if name:
        path = directory/name
        if path.resolve().is_relative_to(directory.resolve()) and path.is_file():
            return path
    return directory/BEST/'best.npz' if (directory/BEST).is_dir() else directory/'best.npz'


def population_file(grid):
    grid = resolve_path(grid)
    for directory in (grid.parent, grid.parent.parent):
        if (directory/'manifest.json').is_file() and best_checkpoint(directory).resolve() == grid.resolve():
            archive = directory/PROCESS/'paper_population.npz'
            if archive.is_file():
                return archive
            journal = directory/PROCESS/'accepted.jsonl'
            if journal.is_file() and (directory/'summary.json').is_file():
                return journal
    raise ValueError('请选择有种群文件或已接受历史的上轮最优检查点 best.npz')


def parent_population(journal):
    if journal.name != 'accepted.jsonl':
        return None
    manifest = read_json(journal.parent.parent/'manifest.json')
    path = manifest.get('initial_grid')
    if not path:
        return None
    try:
        parent = population_file(Path(path))
    except (ValueError, OSError):
        return None
    if parent.name == 'paper_population.npz' and parent.parent.parent != journal.parent.parent:
        return parent
    return None


def load_population(archive, geometry, identity):
    """Use old ranks for selection only. Re-evaluate every mask in the new run."""
    if archive.name == 'accepted.jsonl':
        shape = (geometry['rows_y'], geometry['columns_x'])
        manifest, _, _, state = read_finished_run(archive.parent.parent, shape, geometry)
        saved_identity, saved_geometry = manifest['model_identity'], manifest['geometry']
        masks = np.stack([snap.mask for snap in state.history])
        metrics = [snap.metrics for snap in state.history]
    else:
        with np.load(archive, allow_pickle=False) as data:
            saved_identity, saved_geometry = str(data['model_identity']), json.loads(str(data['geometry']))
            masks = data['masks']
            metrics = json.loads(str(data['metrics']))
    if str(saved_identity) != str(identity) or saved_geometry != geometry:
        raise ValueError('历史种群的几何或 PNGF 指纹与当前模型不匹配，请检查尺寸、馈点及 BV')
    if (masks.ndim != 3 or masks.shape[1:] != (geometry['rows_y'], geometry['columns_x'])
            or not len(masks) or len(metrics) != len(masks) or not np.isin(masks, (0, 1)).all()):
        raise ValueError('历史种群掩码或评分数量无效')
    ranks = [tuple(m['rank']) for m in metrics]
    if any(not rank or not np.isfinite(rank).all() for rank in ranks):
        raise ValueError('历史种群排名无效')
    return masks[np.array(sorted(range(len(masks)), key=ranks.__getitem__))].astype(bool)


def _json(path, data):
    write_json(path, data)


def save_completion(run, manifest, end):
    """Mark interrupted results explicitly without discarding accepted checkpoints."""
    interrupted = end['stop_reason'] in ('user_stop', 'error')
    available = best_checkpoint(run).is_file()
    end.update(completed=not interrupted, incomplete=interrupted, discarded=False,
               completion_status='interrupted' if end['stop_reason'] == 'user_stop' else
               'error' if end['stop_reason'] == 'error' else 'completed', best_available=available)
    if 'best_checkpoint' not in end:
        end['best_checkpoint'] = str(best_checkpoint(run).relative_to(run)) if available else None
    manifest.update({k: end[k] for k in ('completion_status', 'completed', 'incomplete', 'stop_reason', 'best_available')})
    if manifest['config'].get('enhancement') in DBS_METHODS:
        manifest.update({k: v for k, v in end.items() if k.startswith('dbs_')})
    info = manifest.get('run_layout', {})
    origin = info.get('initial_source', {})
    if origin.get('kind') == 'generated':
        status = '未完成' if interrupted else '已完成'
        destination = run_path(info['root'], info, end.get('evaluations', 0), status)
        manifest['initial_grid'] = str(destination/INITIAL/'grid.json')
        origin.update(original_path=manifest['initial_grid'], resolved_path=manifest['initial_grid'],
                      fingerprint=mask_fingerprint(run/INITIAL/'grid.json', manifest['geometry']))
    _json(run/'manifest.json', manifest)
    _json(run/'summary.json', end)
    save_target_description(run, manifest, end)
    label = '未完成（中途停止或异常）' if interrupted else '已结束（按停止条件结束，不代表电气达标）'
    text = (f'# 优化运行状态：{label}\n\n停止原因：{end["stop_reason"]}\n\n'
            f'已试算：{end.get("evaluations", 0)}；接受步数：{end.get("accepted_moves", 0)}。\n\n'
            + ('已保留历史最佳检查点；请查看“最优版图及S参数”。\n' if available else
               '停止发生在有效初始结果生成前，尚无可保存的最优版图或S参数；仅保留配置和状态。\n')
            + '\n可用最佳掩码作为新一轮起点；未保存完整搜索内部状态，不支持原进度无缝恢复。\n')
    (run/'运行状态.md').write_text(text, encoding='utf-8')
    if interrupted:
        (run/'未完成.md').write_text(text, encoding='utf-8')
    return finalize(run, manifest, end)


def discard_completion(run, output_root, end, emit):
    """Delete only this verified run, after all search/export work has returned."""
    discard_run(run, output_root)
    prune_empty_parents(output_root, run.parent)
    end.update(stop_reason='user_stop', discarded=True, completed=False, incomplete=True,
               completion_status='discarded', best_available=False, best_checkpoint=None)
    try:
        alias_file = Path(output_root)/ALIASES
        if alias_file.is_file():
            aliases = read_json(alias_file)
            retained = {old: target for old, target in aliases['paths'].items()
                        if not Path(target).resolve().is_relative_to(run.resolve())}
            if len(retained) != len(aliases['paths']):
                with registry_lock(Path(output_root)):
                    # Re-read under the lock to retain aliases from other windows.
                    aliases = read_json(alias_file)
                    aliases['paths'] = {old: target for old, target in aliases['paths'].items()
                                       if not Path(target).resolve().is_relative_to(run.resolve())}
                    write_json(alias_file, aliases)
        update_catalog(output_root)
    except Exception as exc:
        emit(dict(kind='warning', message=f'本轮已删除，但结果索引更新失败：{exc}'))
    emit(dict(kind='finished', directory=run, **end))
    return run, end


def _start_topology(g, model, requirement):
    from geometry.mom_layout import build_layout
    from optimization.pixel_topology import PixelTopology
    if model is None:
        return PixelTopology.from_layout(build_layout(g), requirement)
    return replace(model.topology(g), require_connected=requirement)


def dbs_start_mask(g, model, template):
    from optimization.pngf_dbs_search import template_mask
    from simulation.positioned_bv_model import entries
    centres = [centre for _, centre in entries(model.settings)] if model else ()
    return template_mask(g, template, centres, model.locked_cells(g) if model else ())


def validate_start(g, model, config, mask):
    """Shared preflight for imported layouts, saved bests and deterministic templates."""
    required = connection_requirement(config.target, config.dc_path_policy, has_bv=model is not None)
    topology = replace(_start_topology(g, model, required), allow_islands=config.allow_islands,
                       forbid_diagonal=config.forbid_diagonal)
    if config.enhancement in DBS_METHODS and config.dbs_template and required:
        raise ValueError('空白和极简起点要求两端断开，请更换起点或调整直通约束')
    if (config.target.kind == 'bandpass' and model is None and config.dc_path_policy == 'auto'
            and topology.inspect(mask).connected):
        raise ValueError('无 BV 带通默认禁止直通。请选择不直通起点，或手动改为允许直通。')
    return topology.validate(mask)


def run_task(grid, frequencies, config, control, emit, *, output_root=None,
             table=None, geometry=None, cells=None, model=None, supplement=None):
    """Run the existing search and persist only inside a new, uniquely named run."""
    g = load_geometry() if geometry is None else geometry
    if model is not None and config.enhancement == MULTISCALE:
        raise ValueError('自适应多尺度 DBS 仅支持普通像素版图')
    if config.tune_lc and (model is None or not {'fixed_lc_pair','four_corner_lc'}.intersection(model.features)):
        raise ValueError('谐振器联合优化需要 41×40 双支路或四角版图')
    if model is not None:
        model.validate_config(config)
    profile_root = results_directory(g) if output_root is None else Path(output_root)
    output_root = archive_root(profile_root)
    table = (table_directory(g) if model is None else model.table_directory(g)) if table is None else table
    source = SOURCE if model is None else model.source
    features = () if model is None else model.features
    template = config.dbs_template if config.enhancement in DBS_METHODS else ''
    random_start = (bool(template) or (config.enhancement == 'paper_ga' and config.paper_random_start) or
                    (config.enhancement in DBS_METHODS and config.dbs_random_start))
    inherit = config.enhancement == 'paper_ga' and config.paper_inherit
    archive_path = population_file(grid) if inherit else None
    if random_start:
        if {'fixed_lc_pair', 'four_corner_lc'}.intersection(features):
            raise ValueError('谐振结构需要指定版图')
        grid = None
    if template:
        mask = dbs_start_mask(g, model, template)
        validate_start(g, model, config, mask)
    run, layout, started_at = new_run(output_root, grid, g, asdict(config),
                                    model_settings=None if model is None else model.settings, source_root=profile_root)
    for name in (INITIAL, PROCESS, BEST):
        (run/name).mkdir()
    started = monotonic()
    policy = path_policy(config.target, config.dc_path_policy, has_bv=model is not None)
    requirement = connection_requirement(config.target, policy)
    manifest = dict(source=source, frequencies_ghz=frequencies, config=asdict(config),
                    initial_grid=str(run/INITIAL/'grid.json' if random_start else grid), geometry=g, resumable_search=False, storage_version=2,
                    dc_path_policy=policy,
                    island_policy='allow_all_penalized',
                    algorithm_folder=algorithm_folder(config), target_folder=target_folder(config.target),
                    completion_status='running', completed=False)
    manifest.update(run_id=layout['run_id'], started_at=started_at, run_layout=layout)
    if config.enhancement=='adaptive' and config.target.kind=='bandpass':
        from optimization.cooperative import CYCLE, MIGRATION_PERIOD, lower_intervals
        manifest['cooperation'] = dict(version=1, lower_ghz=lower_intervals(config.target),
                                       cycle=CYCLE, migration_period=MIGRATION_PERIOD,
                                       specialist_size=max(2,config.genetic_population//3))
    if model is not None:
        manifest.update(model_settings=model.settings, requires_model_features=list(features),
                        island_policy='allow_floating_penalized_grounded_not_penalized')
    if not config.allow_islands:
        manifest['island_policy'] = 'forbid_floating'
    if 'four_corner_lc' in features:
        from optimization.corner_moves import WINDOWS
        manifest['corner_windows'] = WINDOWS
    count = dict(evaluations=0, accepted_moves=0, best_updates=0, topology_rejections=0, restart_count=0)
    last = -float('inf')
    session = Session()
    saved = None
    store = None

    def status(state):
        emit(dict(kind='status', state=state, **count))

    def observe(event):
        nonlocal last, frequencies
        count.update({key: event[key] for key in ('evaluations', 'accepted_moves', 'topology_rejections', 'restart_count')})
        if event['kind'] == 'parameter_change':
            with (run/PROCESS/'runtime_parameters.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({k: event[k] for k in ('evaluation', 'parameter', 'previous', 'value')})+'\n')
            emit(event)
            return
        if event['kind'] == 'progress':
            now = monotonic()
            if now-last >= .15 or event.get('dbs_stage_changed'):
                emit(dict(kind='progress', phase=event['phase'], genetic_selection=event['genetic_selection'],
                          learning=event.get('learning'),
                          archive_count=event['archive_count'], archive_capacity=event['archive_capacity'],
                          **{k: v for k, v in event.items() if k.startswith(('paper_', 'dbs_'))}, **count))
                last = now
            return
        recheck = event['kind']=='recheck'
        if recheck:
            prior = session.current
            snap = Snapshot(prior.step, prior.evaluation, prior.accepted_best, event['mask'],
                            event['scattering'], event['metrics'], prior.action)
            session.resampled(snap)
            plans = manifest.setdefault('sample_plans',[list(frequencies)])
            frequencies = tuple(snap.metrics['sample_ghz'])
            plans.append(list(frequencies))
            manifest['frequencies_ghz'] = frequencies
            _json(run/'manifest.json',manifest)
        else:
            snap = session.accept_event(event)
        count['best_updates'] = session.best_updates
        saved = event.get('checkpoint_path')
        if saved is not None and saved.name != 'best.npz':
            message = f'检查点占用，已另存 {saved.name}（试算 {snap.evaluation}）'
            with (run/'warnings.log').open('a', encoding='utf-8') as f:
                f.write(message + '\n')
            emit(dict(kind='warning', message=message, **count))
        info = dict(step=snap.step, evaluation=snap.evaluation, best_update=snap.accepted_best,
                    metrics=snap.metrics, source=source, model_identity=manifest['model_identity'],
                    geometry=g,
                    action=snap.action,
                    target=asdict(config.target))
        if model is not None:
            info['model_settings']=model.settings
            if 'lc_elements' in snap.metrics:
                from geometry.tunable_lc import variant
                info['model_settings'] = variant(model.settings, snap.metrics['lc_elements'])
        journal = run/PROCESS/'accepted.jsonl'
        line = json.dumps(info, ensure_ascii=False)+'\n'
        if recheck:
            previous = journal.read_text(encoding='utf-8').splitlines(keepends=True)
            tmp = journal.with_suffix('.tmp')
            tmp.write_text(''.join(previous[:-1])+line,encoding='utf-8')
            tmp.replace(journal)
        else:
            with journal.open('a',encoding='utf-8') as f:
                f.write(line)
        np.savez_compressed(snapshot_path(run, snap.step), mask=snap.mask,
                            scattering=snap.scattering, frequencies_ghz=frequencies,
                            summary=json.dumps(info, ensure_ascii=False),
                            **(dict(requires_model_features=np.array(features)) if features else {}))
        emit(dict(kind='recheck' if recheck else 'snapshot', snapshot=snap,
                  learning=event.get('learning'), **count))
        if snap.step == 0 and not recheck:
            export_images(run, snapshot_path(run, 0), run/INITIAL)

    emit(dict(kind='created', directory=run))
    try:
        manifest['parameter_preset'] = str(save_preset(config.target,
                                                       Path(output_root)/'目标与算法参数'))
        _json(run/'manifest.json', manifest)
        save_target_description(run, manifest)
        if control.boundary(status):
            if random_start and not template:
                from optimization.paper_ga import random_first
                topology = replace(_start_topology(g, model, requirement), allow_islands=config.allow_islands,
                                   forbid_diagonal=config.forbid_diagonal)
                if config.dbs_dual_growth:
                    tree = False
                    if config.dbs_tree_growth:
                        from optimization.tree_growth import supports_tree, tree_candidates as candidates
                        tree = supports_tree(topology)
                    else:
                        from optimization.multiscale import dual_candidates as candidates
                    rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(0,)))
                    mask = next(candidates(topology, rng, config.dbs_symmetry, 1,
                                           lambda: control.boundary(status)), None)
                    if mask is None and control.boundary(status):
                        kind = '树状' if tree else '随机'
                        raise ValueError(f'当前几何约束无法生成双端{kind}起点')
                    if mask is not None:
                        manifest['random_first'] = dict(mode='tree' if tree else 'dual',
                                                        metal_fraction=float(mask.mean()))
                else:
                    mask, manifest['random_first'] = random_first(
                        config, topology, model.locked_cells(g) if model else (), lambda: control.boundary(status),
                        symmetry=config.dbs_symmetry if config.enhancement in DBS_METHODS else 'none')
            elif not template:
                mask = load_mask(grid, (g['rows_y'], g['columns_x']), g, supported_model_features=features)
                validate_start(g, model, config, mask)
            store = Store(table, g) if model is None else model.open_store(table,g)
            manifest['model_identity'] = store.manifest['identity']
            if inherit:
                inherited = load_population(archive_path, g, manifest['model_identity'])
                manifest['population_source'] = dict(path=str(archive_path), size=len(inherited),
                    kind='accepted_history' if archive_path.name == 'accepted.jsonl' else 'population')
                if supplement is not None:
                    if parent_population(archive_path) != supplement:
                        raise ValueError('补充种群与原始版图来源不一致，请重新选择')
                    extra_masks = load_population(supplement, g, manifest['model_identity'])
                    inherited = np.concatenate((inherited, extra_masks))
                    manifest['population_source'].update(supplement=str(supplement), supplement_size=len(extra_masks))
            categories = {True: ('连通',), False: ('不连通',),
                          None: ('连通', '不连通', '不限连通')}[requirement]
            if (not random_start and config.genetic_external_seeds and
                    (config.genetic_on_stall or config.enhancement in ('genetic', 'nsga2', 'map_elites', 'paper_ga'))):
                from desktop.run_storage import size_name
                from geometry.seed_files import seed_grid
                found = []
                for category in categories:
                    found.extend(sorted((profile_root/'随机初始版图'/category).glob(f'{geometry_tag(g)}_*/grid.json')))
                    for folder in sorted((profile_root/'随机初始版图'/size_name(g)/category).glob('随机[0-9]*')):
                        candidate = seed_grid(folder)
                        if candidate.is_file():
                            found.append(candidate)
                alternative_paths = tuple(found)
            else:
                alternative_paths = ()
            if config.genetic_on_stall or config.enhancement in ('genetic', 'nsga2', 'map_elites', 'paper_ga'):
                manifest['genetic_seed_grids'] = [str(p) for p in alternative_paths]
            _json(run/'manifest.json', manifest)
            if mask is not None and control.boundary(status):
                alternatives = tuple(load_mask(p, mask.shape, g, supported_model_features=features) for p in alternative_paths)
                if inherit:
                    alternatives = inherited
                entry = search_mom if model is None else model.search
                extra = {}
                if 'four_corner_lc' in features:
                    def initial_progress(done,total):
                        emit(dict(kind='initial_progress',done=done,total=total,**count))
                    extra['initial_progress'] = initial_progress
                result = entry(store, frequencies, mask, config, cells=cells,
                                    checkpoint=run/BEST/'best.npz', observe=observe,
                                    can_continue=lambda: control.boundary(status), genetic_seeds=alternatives,
                                    genetic_patience=control.genetic_patience, **extra)
                count.update({k: result[k] for k in ('evaluations', 'accepted_moves', 'topology_rejections', 'restart_count')})
                saved = result['checkpoint_path']
                if result['genetic_patience_changes']:
                    manifest['final_parameter_preset'] = manifest['parameter_preset']
                    _json(run/'manifest.json', manifest)
                if 'learning' in result:
                    _json(run/PROCESS/'learning.json',dict(final=result['learning'], sampling=result['sampling'],
                          operator_order=result['operator_order'], by_objective=result['learning_state']))
                    for key,p in result['specialists'].items():
                        settings = manifest.get('model_settings')
                        if settings and 'lc_elements' in p['metrics']:
                            from geometry.tunable_lc import variant
                            settings = variant(settings,p['metrics']['lc_elements'])
                        np.savez_compressed(run/PROCESS/f'specialist_{key}.npz', mask=p['mask'],
                                            scattering=p['scattering'], frequencies_ghz=frequencies,
                                            summary=json.dumps(dict(metrics=p['metrics'],geometry=g,
                                                                    model_identity=manifest['model_identity'],
                                                                    target=asdict(config.target),
                                                                    model_settings=settings)),
                                            requires_model_features=np.asarray(features,dtype=str))
                if ('sample_plans' in manifest and session.history
                        and list(session.history[0].metrics.get('sample_ghz', ())) != manifest['sample_plans'][0]):
                    export_images(run, snapshot_path(run, 0), run/INITIAL)
                _json(run/PROCESS/'trials.json', result['history'])
                _json(run/PROCESS/'restart_events.json', result['restart_events'])
                _json(run/PROCESS/'runtime_parameters.json', result['genetic_patience_changes'])
                if 'paper_population' in result:
                    members = result['paper_population']
                    if inherit:
                        manifest['population_source']['accepted'] = result['paper_generation_history'][0]['origins']
                    _json(run/PROCESS/'paper_generations.json', result['paper_generation_history'])
                    np.savez_compressed(run/PROCESS/'paper_population.npz',
                                        masks=np.stack([m['mask'] for m in members]),
                                        scattering=np.stack([m['scattering'] for m in members]),
                                        evaluations=np.array([m['evaluation'] for m in members]),
                                        metrics=json.dumps([m['metrics'] for m in members]),
                                        frequencies_ghz=frequencies, geometry=json.dumps(g),
                                        model_identity=manifest['model_identity'])
                front = result['pareto_front']
                archive = result['diversity_archive']
                if archive:
                    np.savez_compressed(run/PROCESS/'diversity_archive.npz',
                                        masks=np.stack([r['mask'] for r in archive]),
                                        scattering=np.stack([r['scattering'] for r in archive]),
                                        descriptors=np.array([r['descriptor'] for r in archive]),
                                        bins=np.array([r['bin'] for r in archive]),
                                        frequencies_ghz=frequencies,
                                        metrics=json.dumps([r['metrics'] for r in archive]),
                                        geometry=json.dumps(g), model_identity=manifest['model_identity'],
                                        descriptor_names=np.array(['metal_fraction', 'vertical_spread']))
                if front:
                    np.savez_compressed(run/PROCESS/'pareto_front.npz',
                                        masks=np.stack([r['mask'] for r in front]),
                                        scattering=np.stack([r['scattering'] for r in front]),
                                        objectives=np.array([r['objectives'] for r in front]),
                                        frequencies_ghz=frequencies,
                                        metrics=json.dumps([r['metrics'] for r in front]),
                                        geometry=json.dumps(g), model_identity=manifest['model_identity'])
                if saved and not control.discard_requested:
                    export_images(run, Path(saved), run/BEST)
                end = dict(stop_reason=result['stop_reason'], current=result['final'], best=result['best'],
                           best_checkpoint=str(Path(saved).relative_to(run)) if saved is not None else None,
                           guard_limits=result['guard_limits'], genetic_evaluations=result['genetic_evaluations'],
                           genetic_trigger=result['genetic_trigger'], genetic_probes_ghz=result['genetic_probes_ghz'],
                           refinement_evaluations=result['refinement_evaluations'],
                           genetic_rounds=result['genetic_rounds'], duplicate_proposals=result['duplicate_proposals'],
                           restart_count=result['restart_count'], restart_evaluations=result['restart_evaluations'],
                           genetic_selection=result['genetic_selection'], pareto_count=len(result['pareto_front']),
                           archive_count=len(result['diversity_archive']), archive_capacity=result['archive_capacity'],
                           effective_genetic_patience=result['effective_genetic_patience'],
                           genetic_patience_changes=result['genetic_patience_changes'],
                           population_min_pixel_distance=result['population_min_pixel_distance'])
                if 'multiscale' in result:
                    end['multiscale'] = result['multiscale']
                if 'learning' in result:
                    end.update(learning=result['learning'],sampling=result['sampling'])
                end.update({k: v for k, v in result.items() if k.startswith(('paper_', 'dbs_')) and k != 'paper_population'})
            else:
                end = dict(stop_reason='user_stop')
        else:
            end = dict(stop_reason='user_stop')
        end.update(count, elapsed_seconds=monotonic()-started, target=asdict(config.target))
        if end['stop_reason'] == 'user_stop' or control.stop_requested:
            end.update(stop_reason='user_stop')
        if control.discard_requested:
            return discard_completion(run, output_root, end, emit)
        previous_directory = run
        run = save_completion(run, manifest, end)
        # A discard request may arrive while the final report/archive is being written.
        if control.discard_requested:
            return discard_completion(run, output_root, end, emit)
        if run != previous_directory:
            emit(dict(kind='created', directory=run))
        update_catalog(output_root)
        if control.discard_requested:
            return discard_completion(run, output_root, end, emit)
        emit(dict(kind='finished', directory=run, **end))
        return run, end
    except Exception as exc:
        with (run/'error.log').open('a', encoding='utf-8') as f:
            f.write(traceback.format_exc())
        previous_directory = run
        run = save_completion(run, manifest, dict(stop_reason='error', error=str(exc), target=asdict(config.target),
                                           elapsed_seconds=monotonic()-started, **count))
        if run != previous_directory:
            emit(dict(kind='created', directory=run))
        try:
            update_catalog(output_root)
        except Exception:
            with (run/'error.log').open('a', encoding='utf-8') as f:
                f.write('\n结果索引更新失败：\n'+traceback.format_exc())
        raise
    finally:
        if model is not None and store is not None:
            store.close()
