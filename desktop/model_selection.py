"""Qt-free physical model selection; feature-bearing inputs never fall back to planar."""
import json
from dataclasses import dataclass
from typing import Callable
import numpy as np

from optimization.pngf_dbs_search import DBS_METHODS, MULTISCALE
from desktop.run_storage import resolve_path
from simulation.positioned_bv_model import PositionedBVModel,LegacyDesktopBVModel
from simulation.multi_bv_pngf import settings_from_seed
from simulation.prepare_bv_sir import read_pdk,DEFAULT_TECH


def _pair(settings):
    from simulation.hybrid_search_model import HybridModel
    return HybridModel(settings)


def _corners(settings):
    from simulation.corner_search_model import CornerModel
    return CornerModel(settings)


@dataclass(frozen=True)
class Structure:
    label: str
    suffix: str
    build: Callable | None = None
    resonators: bool = False
    connected_only: bool = False
    local_only: bool = False

    def local_search(self, tune_lc):
        return self.local_only or (self.resonators and tune_lc)


# Only registered constructors may be called from saved layout metadata.
PLANAR = Structure('普通像素', '')
STRUCTURES = {
    'fixed_stadium_bv': Structure('固定 BV 像素', '_BV', LegacyDesktopBVModel),
    'positioned_stadium_bv': Structure('BV 像素', '_BV', PositionedBVModel),
    'hybrid_4ghz_41x40_v1': Structure('双支路', '_LC', _pair, resonators=True),
    'four_corner_41x40_v1': Structure('四角分频', '_LC4', _corners, resonators=True,
                                     connected_only=True, local_only=True),
}
LOCAL_METHODS = ('none', 'tabu', 'anneal') + tuple(m for m in DBS_METHODS if m != MULTISCALE)


def structure_for(settings):
    if settings is None:
        return PLANAR
    kind = settings.get('kind')
    if kind not in STRUCTURES:
        raise ValueError(f'尚不支持的物理模型：{kind}')
    return STRUCTURES[kind]


def metadata(path):
    path=resolve_path(path)
    if path.suffix.lower()=='.json':
        info=json.loads(path.read_text(encoding='utf-8-sig'))
    elif path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as data:
            info=json.loads(str(data['summary'])) if 'summary' in data else {}
            if 'requires_model_features' in data:
                info['requires_model_features']=list(map(str,data['requires_model_features'].ravel()))
    else:
        raise ValueError('请选择工程JSON或NPZ版图')
    geometry=info.get('geometry') or {}
    if geometry.get('model_features'):
        info.setdefault('requires_model_features',geometry['model_features'])
    if geometry.get('model_settings'):
        info['model_settings']=geometry['model_settings']
    if info.get('requires_model_features') and not info.get('model_settings'):
        for parent in (path.parent,path.parent.parent,path.parent.parent.parent):
            manifest=parent/'manifest.json'
            if manifest.is_file():
                saved=json.loads(manifest.read_text(encoding='utf-8'))
                if saved.get('model_settings'):
                    info['model_settings']=saved['model_settings']
                    info.setdefault('geometry',saved.get('geometry'))
                    break
    return info


def model_from_metadata(data,g):
    settings=data.get('model_settings')
    features=data.get('requires_model_features',())
    if not settings:
        if features:
            raise ValueError('版图要求扩展模型，但缺少BV物理参数，拒绝当作平面图求解')
        return None
    saved=data.get('geometry') or {}
    for key in ('pixel_size','rows_y','columns_x','optimization_region','substrate','feed','metal_layer'):
        if key in saved and saved[key]!=g[key]:
            raise ValueError(f'含BV版图的{key}与当前尺寸/物理设置不一致')
    kind=settings.get('kind')
    if kind=='positioned_stadium_bv_seed':
        settings=settings_from_seed(data,read_pdk(DEFAULT_TECH))
    model = structure_for(settings).build(settings)
    missing = set(features)-set(model.features)
    if missing:
        raise ValueError('该模型不支持版图要求的特性：'+', '.join(sorted(missing)))
    return model


def resolve_model(path,g):
    return model_from_metadata(metadata(path),g)
