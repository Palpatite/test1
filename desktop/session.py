"""Qt-free desktop run adapter, snapshots, and cooperative controls."""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from threading import Condition
from time import monotonic
import traceback
from uuid import uuid4

import numpy as np

from geometry.pixel_design import load_geometry, baseline_directory, geometry_tag
from optimization.mom_search import SearchConfig, search_mom
from optimization.filter_target import target_from
from desktop.presets import save_preset
from simulation.mom_device import ROOT
from simulation.mom_global_pngf import DEFAULT, Store
from desktop.result_files import (RESULT_ROOT, INITIAL, PROCESS, BEST, algorithm_folder,
                                  target_folder, snapshot_path, export_images, save_target_description, discard_run)

DEFAULT_GRID = baseline_directory()/'grid.json'
_SEED_ROOT = RESULT_ROOT/'随机初始版图'/'连通'
FIRST_GRID = _SEED_ROOT/f'{geometry_tag()}_seed_2026112101'/'grid.json'
RANDOM_START_GRID = FIRST_GRID
DISTRIBUTED_GRIDS = tuple(_SEED_ROOT/f'{geometry_tag()}_seed_{n}'/'grid.json'
                          for n in (2026112101, 2026112102, 2026112103))
QUICK_FREQS = (.5, 2., 4., 6., 8., 10., 12., 16., 20.)
DEFAULT_FREQS = (.5, *range(1, 21))
SOURCE = 'PNGF 优化采样 · 准静态 MoM'


def parse_frequencies(value, target=None):
    target = target_from(target)
    ghz = tuple(sorted(float(x) for x in value.replace('，', ',').split(',')))
    if (not ghz or len(set(ghz)) != len(ghz) or not all(np.isfinite(f) and 0 < f <= 20 for f in ghz)
            or any(not any(abs(f-edge) <= 1e-8 for f in ghz) for edge in target.endpoints)):
        raise ValueError(f'频率必须互异、在 (0, 20] GHz 内，并包含频带边界 {target.endpoints}')
    return ghz


def load_mask(path, shape, geometry=None):
    path = Path(path)
    saved_geometry = None
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as data:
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

    def stop(self):
        with self._condition:
            self._stop = True
            self._condition.notify_all()

    @property
    def stop_requested(self):
        with self._condition:
            return self._stop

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


def traces(scattering):
    return 20*np.log10(np.maximum(np.abs(scattering[:, (0, 1), 0]), 1e-15))


def extrema(ghz, scattering, target=None):
    target = target_from(target)
    ghz = np.asarray(ghz)
    db = traces(scattering)
    p = np.flatnonzero((ghz >= target.passband[0]-1e-8) & (ghz <= target.passband[1]+1e-8))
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


def read_finished_run(directory, shape, geometry=None):
    """Read exact accepted samples from a completed run without resuming a search."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    saved_geometry = manifest['geometry']
    shape = (saved_geometry['rows_y'], saved_geometry['columns_x'])
    ghz = tuple(manifest['frequencies_ghz'])
    parse_frequencies(','.join(map(str, ghz)), manifest.get('config', {}).get('target'))
    state = Session()
    version = manifest.get('storage_version', 1)
    journal = directory/PROCESS/'accepted.jsonl' if version == 2 else directory/'accepted.jsonl'
    for line in journal.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        step = row['step']
        if step != len(state.history) or row['model_identity'] != manifest['model_identity']:
            raise ValueError('运行记录的步数或模型指纹不一致')
        with np.load(snapshot_path(directory, step, version), allow_pickle=False) as data:
            mask, s = data['mask'], data['scattering']
            if (mask.shape != shape or not np.isin(mask, (0, 1)).all()
                    or s.shape != (len(ghz), 2, 2) or not np.isfinite(s).all()
                    or tuple(data['frequencies_ghz']) != ghz):
                raise ValueError('已保存版图或 S 参数采样不一致')
        state.add(Snapshot(step, row['evaluation'], row['best_update'], mask, s, row['metrics'],
                           row.get('action', 'search')))
    if state.current is None or state.current.step != summary['accepted_moves']:
        raise ValueError('缺少已完成的接受版图记录')
    return manifest, summary, ghz, state


def best_checkpoint(directory):
    directory = Path(directory)
    summary = directory/'summary.json'
    if summary.is_file():
        name = json.loads(summary.read_text(encoding='utf-8')).get('best_checkpoint')
        if name:
            path = directory/name
            if path.resolve().is_relative_to(directory.resolve()) and path.is_file():
                return path
    return directory/BEST/'best.npz' if (directory/BEST).is_dir() else directory/'best.npz'


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def run_task(grid, frequencies, config, control, emit, *, output_root=RESULT_ROOT,
             table=DEFAULT, geometry=None, cells=None):
    """Run the existing search and persist only inside a new, uniquely named run."""
    g = load_geometry() if geometry is None else geometry
    run = (Path(output_root)/algorithm_folder(config)/target_folder(config.target)/
           (datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8]))
    run.mkdir(parents=True, exist_ok=False)
    for name in (INITIAL, PROCESS, BEST):
        (run/name).mkdir()
    started = monotonic()
    manifest = dict(source=SOURCE, frequencies_ghz=frequencies, config=asdict(config),
                    initial_grid=str(grid), geometry=g, resumable_search=False, storage_version=2,
                    dc_path_policy='disconnected' if config.target.kind == 'bandpass' else 'connected',
                    algorithm_folder=algorithm_folder(config), target_folder=target_folder(config.target))
    count = dict(evaluations=0, accepted_moves=0, best_updates=0, topology_rejections=0, restart_count=0)
    last = -float('inf')
    session = Session()

    def status(state):
        emit(dict(kind='status', state=state, **count))

    def observe(event):
        nonlocal last
        count.update({key: event[key] for key in ('evaluations', 'accepted_moves', 'topology_rejections', 'restart_count')})
        if event['kind'] == 'parameter_change':
            with (run/PROCESS/'runtime_parameters.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({k: event[k] for k in ('evaluation', 'parameter', 'previous', 'value')})+'\n')
            emit(event)
            return
        if event['kind'] == 'progress':
            now = monotonic()
            if now-last >= .15:
                emit(dict(kind='progress', phase=event['phase'], genetic_selection=event['genetic_selection'],
                          archive_count=event['archive_count'], archive_capacity=event['archive_capacity'], **count))
                last = now
            return
        snap = session.accept_event(event)
        count['best_updates'] = session.best_updates
        saved = event.get('checkpoint_path')
        if saved is not None and saved.name != 'best.npz':
            message = f'检查点占用，已另存 {saved.name}（试算 {snap.evaluation}）'
            with (run/'warnings.log').open('a', encoding='utf-8') as f:
                f.write(message + '\n')
            emit(dict(kind='warning', message=message, **count))
        info = dict(step=snap.step, evaluation=snap.evaluation, best_update=snap.accepted_best,
                    metrics=snap.metrics, source=SOURCE, model_identity=manifest['model_identity'],
                    geometry=g,
                    action=event.get('action', 'search'),
                    target=asdict(config.target))
        with (run/PROCESS/'accepted.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(info, ensure_ascii=False) + '\n')
        np.savez_compressed(snapshot_path(run, snap.step), mask=snap.mask,
                            scattering=snap.scattering, frequencies_ghz=frequencies,
                            summary=json.dumps(info, ensure_ascii=False))
        if snap.step == 0:
            export_images(run, snapshot_path(run, 0), run/INITIAL)
        emit(dict(kind='snapshot', snapshot=snap, **count))

    emit(dict(kind='created', directory=run))
    try:
        manifest['parameter_preset'] = str(save_preset(config.target,
                                                       Path(output_root)/'目标与算法参数'))
        _json(run/'manifest.json', manifest)
        save_target_description(run, manifest)
        if control.boundary(status):
            mask = load_mask(grid, (g['rows_y'], g['columns_x']), g)
            store = Store(table, g)
            manifest['model_identity'] = store.manifest['identity']
            alternative_paths = tuple(p for p in DISTRIBUTED_GRIDS if p.is_file()) if (
                config.genetic_external_seeds and
                (config.genetic_on_stall or config.enhancement in ('genetic', 'nsga2', 'map_elites')) and mask.shape == (51, 50)) else ()
            if config.genetic_on_stall or config.enhancement in ('genetic', 'nsga2', 'map_elites'):
                manifest['genetic_seed_grids'] = [str(p) for p in alternative_paths]
            _json(run/'manifest.json', manifest)
            if control.boundary(status):
                alternatives = tuple(load_mask(p, mask.shape, g) for p in alternative_paths)
                result = search_mom(store, frequencies, mask, config, cells=cells,
                                    checkpoint=run/BEST/'best.npz', observe=observe,
                                    can_continue=lambda: control.boundary(status), genetic_seeds=alternatives,
                                    genetic_patience=control.genetic_patience)
                count.update({k: result[k] for k in ('evaluations', 'accepted_moves', 'topology_rejections', 'restart_count')})
                saved = result['checkpoint_path']
                if result['stop_reason'] != 'user_stop' and not control.stop_requested:
                    if result['genetic_patience_changes']:
                        manifest['final_parameter_preset'] = manifest['parameter_preset']
                        _json(run/'manifest.json', manifest)
                    _json(run/PROCESS/'trials.json', result['history'])
                    _json(run/PROCESS/'restart_events.json', result['restart_events'])
                    _json(run/PROCESS/'runtime_parameters.json', result['genetic_patience_changes'])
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
                    if saved:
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
            else:
                end = dict(stop_reason='user_stop')
        else:
            end = dict(stop_reason='user_stop')
        end.update(count, elapsed_seconds=monotonic()-started, target=asdict(config.target))
        if end['stop_reason'] == 'user_stop' or control.stop_requested:
            discard_run(run, output_root)
            end.update(stop_reason='user_stop', discarded=True, best_checkpoint=None)
            emit(dict(kind='finished', **end))
            return run, end
        _json(run/'summary.json', end)
        emit(dict(kind='finished', **end))
        return run, end
    except Exception as exc:
        with (run/'error.log').open('a', encoding='utf-8') as f:
            f.write(traceback.format_exc())
        _json(run/'summary.json', dict(stop_reason='error', error=str(exc), target=asdict(config.target), **count))
        raise
