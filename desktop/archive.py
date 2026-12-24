"""Read-only index of saved results. No solver or Qt event loop required."""
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from desktop.model_selection import metadata, structure_for
from desktop.result_files import snapshot_path
from desktop.run_storage import (size_name, algorithm, completed, read_json, resolve_path,
                                 target_name, timestamp)
from desktop.session import best_checkpoint, load_mask, traces
from desktop.profiles import RESULT_ROOTS, active_geometries
from geometry.pixel_design import ROOT, load_geometry
from geometry.seed_files import seed_grid
from optimization.filter_target import target_from

READ_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError)


@dataclass
class Record:
    directory: Path
    checkpoint: Path
    manifest: dict
    summary: dict
    date: str
    code: str
    target: str
    method: str
    structure: str
    status: str
    origin: Path | None
    compatible: bool

    @property
    def random_seed(self):
        return self.status == '随机版图'

    @property
    def specification(self):
        raw = self.manifest['config'].get('target') or self.summary.get('target')
        return target_from(raw) if raw else None

    @property
    def geometry(self):
        return self.manifest['geometry']

    @property
    def size(self):
        return size_name(self.geometry)

    @property
    def source(self):
        label = self.manifest.get('run_layout', {}).get('initial_source', {}).get('label')
        return label or (self.origin.stem if self.origin else '未记录')

    @property
    def substrate(self):
        return (self.geometry.get('substrate') or {}).get('material') or '未记录'

    def step(self, number):
        return snapshot_path(self.directory, number, self.manifest.get('storage_version', 1))

    def parent(self, records):
        if self.origin:
            return next((r for r in records if r.directory != self.directory
                         and r.directory in self.origin.parents), None)


def random_records(base, profiles, errors):
    """Index only source grids, never reports or per-run snapshots."""
    library = base/'随机初始版图'
    for directory in sorted(library.rglob('随机[0-9]*')):
        if not directory.is_dir():
            continue
        path = seed_grid(directory)
        try:
            data = read_json(path)
            g = data.get('geometry')
            if not g or 'grid' not in data:
                raise ValueError('缺少随机网格或几何信息')
            settings = data.get('model_settings') or {}
            if settings.get('kind') == 'positioned_stadium_bv_seed':
                structure = f"{len(settings['vias'])} BV"
            else:
                structure = structure_for(settings or None).label
            category = next((part for part in directory.parts if part in ('连通', '不连通', '不限连通')), '')
            manifest = dict(geometry=g, config={})
            goal = '未指定目标'
            yield Record(directory.absolute(), path, manifest, {}, '', directory.name, goal,
                         category, structure, '随机版图', None, g in profiles)
        except READ_ERRORS as exc:
            errors.append(f'{path}  {exc}')


def deletion_root(record, root=ROOT):
    """Validate a single library leaf again immediately before moving it to trash."""
    directory = record.directory
    relative = directory.relative_to(Path(root).absolute())
    if '..' in relative.parts or len(relative.parts) < 3 or relative.parts[0] not in RESULT_ROOTS:
        raise ValueError('不在版图库结果目录内')
    base = Path(root)/relative.parts[0]
    for parent in (directory, *directory.parents):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError('不能删除链接目录')
        if parent == base:
            break
    if not record.checkpoint.is_file() or not record.checkpoint.resolve().is_relative_to(directory.resolve()):
        raise ValueError('版图文件已移动，请刷新版图库')
    if record.random_seed:
        if (relative.parts[1] != '随机初始版图' or not directory.name.startswith('随机')
                or not directory.name[2:].isdigit() or seed_grid(directory) != record.checkpoint
                or 'grid' not in read_json(record.checkpoint)):
            raise ValueError('随机起点目录不匹配')
    else:
        manifest = read_json(directory/'manifest.json')
        summary = read_json(directory/'summary.json') if (directory/'summary.json').exists() else {}
        if (manifest != record.manifest or summary != record.summary
                or summary.get('completion_status', manifest.get('completion_status')) in ('running', 'discarded')
                or summary.get('discarded') or best_checkpoint(directory, summary=summary) != record.checkpoint):
            raise ValueError('运行中或存档已变化，请刷新版图库')
    if any(path.parent != directory for path in directory.rglob('manifest.json')):
        raise ValueError('该目录还含有其他运行记录')
    return base


def discover(root=ROOT):
    records, errors = [], []
    profiles = active_geometries(load_geometry)
    for name in RESULT_ROOTS:
        base = Path(root)/name
        records.extend(random_records(base, profiles, errors))
        # Historical layouts have several depths. Avoid walking through trial snapshots.
        directories = {p.parent for pattern in ('*/*/manifest.json', '*/*/*/manifest.json',
                                                 '*/*/*/*/manifest.json', '*/*/*/*/*/manifest.json') for p in base.glob(pattern)}
        for directory in directories:
            try:
                manifest = read_json(directory/'manifest.json')
                if 'config' not in manifest or 'geometry' not in manifest:
                    continue
                summary = read_json(directory/'summary.json') if (directory/'summary.json').exists() else {}
                state = summary.get('completion_status', manifest.get('completion_status'))
                if state in ('running', 'discarded') or summary.get('discarded'):
                    continue
                path = best_checkpoint(directory, summary=summary)
                if not path.is_file():
                    continue
                g = manifest['geometry']
                if not any((g['rows_y'], g['columns_x']) == (p['rows_y'], p['columns_x']) for p in profiles):
                    continue
                status = ('完成' if completed(manifest, summary) else
                          '出错' if summary.get('stop_reason') == 'error' else
                          '未完成' if summary else '仅存档')
                layout = manifest.get('run_layout', {})
                source = layout.get('initial_source', {}).get('resolved_path') or manifest.get('initial_grid')
                origin = resolve_path(source).absolute() if source else None
                records.append(Record(
                    directory.absolute(), path, manifest, summary, timestamp(manifest, directory),
                    (manifest.get('run_id') or directory.name)[-8:], layout.get('target') or target_name(manifest),
                    layout.get('method') or algorithm(manifest['config']),
                    structure_for(manifest.get('model_settings')).label, status, origin, g in profiles))
            except READ_ERRORS as exc:
                errors.append(f'{directory}  {exc}')
    records.sort(key=lambda r: r.date, reverse=True)
    return records, errors


@dataclass
class Frame:
    path: Path
    mask: np.ndarray
    frequency: np.ndarray
    db: np.ndarray
    settings: dict | None
    metrics: dict
    evaluation: int | None


def read_frame(record, path):
    info = metadata(path)
    if record.random_seed:
        g = record.geometry
        mask = load_mask(path, (g['rows_y'], g['columns_x']), g,
                         supported_model_features=info.get('requires_model_features', ()))
        settings = info.get('model_settings')
        if settings and settings.get('kind') == 'positioned_stadium_bv_seed':
            # Only adapt the drawing metadata. Solver inputs remain the original JSON.
            settings = dict(settings, kind='positioned_stadium_bv',
                            centres_mm=[via['centre_mm'] for via in settings['vias']])
        return Frame(path, mask, np.empty(0), np.empty((0, 2)), settings, {}, None)
    with np.load(path, allow_pickle=False) as data:
        mask, f, s = data['mask'], data['frequencies_ghz'], data['scattering']
    g = record.geometry
    if (mask.shape != (g['rows_y'], g['columns_x']) or not np.isin(mask, (0, 1)).all()
            or f.ndim != 1 or not len(f) or not np.isfinite(f).all()
            or s.shape != (len(f), 2, 2) or not np.isfinite(s).all()):
        raise ValueError('版图或复数 S 参数无效')
    for key in ('model_identity', 'frequencies_ghz'):
        expected = record.manifest.get(key)
        actual = info.get(key) if key == 'model_identity' else list(f)
        if key=='frequencies_ghz' and 'sample_plans' in record.manifest:
            expected = (info.get('metrics') or info.get('best') or {}).get('sample_ghz',expected)
            if expected not in record.manifest['sample_plans']:
                raise ValueError('快照频点不在本轮采样记录中')
        if expected is not None and actual is not None and actual != expected:
            raise ValueError('模型指纹或采样频率与记录不一致')
    metrics = info.get('metrics') or info.get('best') or {}
    settings = info.get('model_settings') or record.manifest.get('model_settings')
    if settings and 'lc_elements' in metrics:
        from geometry.tunable_lc import variant
        settings = variant(settings, metrics['lc_elements'])
    return Frame(path, mask, f, traces(s), settings, metrics, info.get('evaluation'))


@dataclass(frozen=True)
class Extreme:
    name: str
    band: str
    value: float | None
    frequency: float | None
    maximum: bool
    limit: float | None


def band_extrema(frequency, db, target):
    """Evaluate only measured sample locations, leaving unsampled intervals blank."""
    rows = []

    def add(label, lo, hi, channel, maximum, limit=None, *, exclusive=False):
        inside = (frequency >= lo-1e-8) & (frequency < hi if exclusive else frequency <= hi+1e-8)
        indexes = np.flatnonzero(inside)
        value = point = None
        if indexes.size:
            pick = np.argmax if maximum else np.argmin
            i = indexes[pick(db[indexes, channel])]
            value, point = float(db[i, channel]), float(frequency[i])
        band = f'{lo:g}–{hi:g} GHz' + ('（不含上限）' if exclusive else '')
        name = label + ('最高' if maximum else '最低')
        rows.append(Extreme(name, band, value, point, maximum, limit))

    if target is None:
        for ch in (0, 1):
            for maximum in (True, False):
                add(f'全频 S{ch+1}1 ', frequency.min(), frequency.max(), ch, maximum)
        return rows

    for i, (lo, hi) in enumerate(target.pass_intervals, 1):
        band = '通带' if len(target.pass_intervals) == 1 else f'通带 {i}'
        add(band+' S11 ', lo, hi, 0, True, target.pass_s11_max_db)
        add(band+' S21 ', lo, hi, 1, False, target.pass_s21_min_db)
        add(band+' S11 ', lo, hi, 0, False)
        add(band+' S21 ', lo, hi, 1, True)
    for i, (lo, hi) in enumerate(target.stopbands):
        band = '阻带' if len(target.stopbands) == 1 else f'阻带 {i+1}'
        if target.kind == 'bandpass':
            band = ('低侧', '高侧')[i]
        add(band+' S21 ', lo, hi, 1, True, target.stop_s21_max_db)
        if target.kind == 'bandpass' and i == 1 and lo < 10 < hi:
            add('高侧近端 S21 ', lo, 10., 1, True, target.stop_s21_max_db, exclusive=True)
            add('10 GHz 起 S21 ', 10., hi, 1, True, target.stop_s21_max_db)
        add(band+' S21 ', lo, hi, 1, False)
        add(band+' S11 ', lo, hi, 0, False)
    return sorted(rows, key=lambda row: row.limit is None)
