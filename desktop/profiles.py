"""Desktop geometry profiles and the result roots eligible for library indexing."""
import json
import logging
from uuid import uuid4

from geometry.pixel_design import ROOT, load_geometry, geometry_tag

CUSTOM_DIR = ROOT/'config'/'custom'


LEGACY_SIC_ROOTS = ('optimization_results', 'optimization_results_BV', 'optimization_results_41x40',
                    'optimization_results_41x40_BV', 'optimization_results_41x40_LC', 'optimization_results_41x40_LC4',
                    'optimization_results_100um_51x50', 'optimization_results_100um_51x50_BV')
ISOLATED_SUBSTRATE_ROOTS = ('optimization_results_2026_12_17_SiC',)
RESULT_ROOTS = LEGACY_SIC_ROOTS + ISOLATED_SUBSTRATE_ROOTS
PROFILE_FILES = (
    'config/pixel_geometry.json',
    'config/pixel_geometry_41x40.json',
    'config/pixel_geometry_100um_51x50.json',
    'config/pixel_geometry_2026_12_17_SiC.json',
    'config/pixel_geometry_2026_12_17_SiC_41x40.json',
    'config/pixel_geometry_2026_12_17_SiC_100um_51x50.json',
)


def active_geometries(loader=load_geometry, *, substrate=None):
    """Desktop profiles in display order. Return fresh dictionaries for each caller."""
    profiles = tuple(loader(ROOT/path) for path in PROFILE_FILES)
    for path in sorted(CUSTOM_DIR.glob('custom_*.json')):
        try:
            g = loader(path)
            if g.get('custom_grid') and path.stem == geometry_tag(g) and g not in profiles:
                profiles += (g,)
        except (OSError, ValueError, KeyError, TypeError):
            logging.exception('无法读取自定义尺寸 %s', path)
    if substrate is None:
        return profiles
    return tuple(g for g in profiles if (g.get('substrate') or {}).get('material') == substrate)


def active_substrates(loader=load_geometry):
    """Configured substrate material names in display order."""
    seen = []
    for g in active_geometries(loader):
        material = (g.get('substrate') or {}).get('material') or '未记录'
        if material not in seen:
            seen.append(material)
    return tuple(seen)


def custom_geometry(material, rows, cols, pitch_um):
    """Use a canonical substrate, independent of the previously selected grid."""
    if not (rows >= 2 and cols >= 4 and 1 <= pitch_um <= 999):
        raise ValueError('至少 2 行、4 列，像素边长 1–999 μm')
    profiles = active_geometries(substrate=material)
    pitch = pitch_um / 1000
    for g in profiles:
        if (g['rows_y'], g['columns_x'], g['pixel_size']) == (rows, cols, pitch):
            return g
    g = next(g for g in profiles if not g.get('custom_grid') and g['pixel_size'] == .05)
    sub, feed = g['substrate'], g['feed']
    cx = (sub['x_min'] + sub['x_max']) / 2
    w, h = cols*pitch_um/2000, rows*pitch_um/2000
    feed.update(width_nominal=pitch, pad_size=max(.1, pitch), length=.05 if pitch_um < 100 else 0.0)
    if (w + feed['length'] + feed['pad_size'] > cx-sub['x_min']+1e-9
            or h > min(-sub['y_min'], sub['y_max'])+1e-9):
        raise ValueError('设计区或两侧馈线、焊盘超出衬底边界')
    g.update(custom_grid=True, rows_y=rows, columns_x=cols, pixel_size=pitch,
             optimization_region=dict(x_min=round(cx-w, 9), x_max=round(cx+w, 9), y_min=-h, y_max=h),
             note='Custom centred pixel grid with one-pixel feed width.')
    return g


def save_custom(g):
    if not g.get('custom_grid'):
        return
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    path = CUSTOM_DIR/(geometry_tag(g)+'.json')
    if path.exists():
        if load_geometry(path) != g:
            raise ValueError('同名尺寸已有不同的物理配置')
        return
    tmp = path.with_suffix('.'+uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding='utf8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
