"""Adapter for the 41x40 four-corner table, with a separate reversible LC state."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from geometry.corner_bank import FEATURE, START, make_bank, model_settings, variant
from optimization.pngf_dbs_search import DBS_METHODS
from optimization.corner_moves import change, CornerMoves, CornerState, focus, region_trial
from optimization.corner_pairs import suggestions
from simulation import corner_split
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import search
from simulation.branch_trial_41x40 import TARGET
from simulation.corner_bank import CACHE, FREQ, Table, filename, ids_for, partition
from simulation.positioned_bv_model import PositionedBVModel


class CornerStore:
    def __init__(self,folder,bank,settings):
        self.folder,self.bank,self.geometry = folder,bank,bank.g
        self.manifest = dict(identity=bank.identity)
        self.checkpoint_geometry = dict(bank.g,model_features=settings['features'])
        self.variable = partition(bank)[1]
        self.extended = (folder/corner_split.EXTRA/'verification.json').exists()
        if self.extended:
            info = corner_split.check(folder,settings)
            if info['key']!=corner_split.mapping(bank)[2]:
                raise ValueError('右上支路扩展几何不一致')
        elif settings['lc_elements'][9]>2:
            raise ValueError('该起点需要右上叉指扩展表')
        self.settings = settings
        self.set_elements(settings['lc_elements'])

    def ids(self,mask):
        return self.trial_ids(mask,self.selected)

    def trial_ids(self,mask,state):
        if mask[self.bank.reserved].any():
            raise ValueError('四角谐振区必须留空')
        return ids_for(self.bank,self.variable,mask,state)

    def set_elements(self,selected):
        self.selected = tuple(selected)
        self.settings = variant(self.settings,self.selected)
        self.checkpoint_geometry['model_settings'] = self.settings

    def port_table(self,hz):
        table = corner_split.table(self.folder,hz) if self.extended else Table(self.folder/filename(hz))
        # Keep the narrow port columns contiguous, without repeatedly paging
        # through a large mapping on every single-pixel trial.
        table.incident = table.incident.copy()
        table.observe = table.observe.copy()
        return table

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


class CornerNetwork(PixelNetwork):
    focus = staticmethod(focus)
    region_trial = staticmethod(region_trial)

    def move_factory(self,rng):
        pairs = suggestions(self.store.folder,self.store.bank,self.mask,self.store.selected)
        if not pairs and self.store.selected==START and np.array_equal(self.mask,self.store.bank.initial):
            for path in sorted((self.store.folder/'paired').glob('*.json')):
                data = json.loads(path.read_text())
                if data['identity']==self.store.bank.identity:
                    pairs.extend((row['key'],tuple(row['cell'])) for row in data['options'][:4])
        return CornerMoves(rng,pairs)

    def __init__(self,store,frequencies,mask,progress=None):
        self.store,self.mask = store,mask.copy()
        ids = store.ids(mask)
        self.states = []
        for f in frequencies:
            self.states.append(CornerState(store.port_table(f*1e9),ids))
            if progress is not None:
                progress(len(self.states),len(frequencies))

    def propose_lc(self,toggles,mask=None):
        if mask is None:
            mask = self.mask
        state = change(self.store.selected,toggles)
        ids = self.store.trial_ids(mask,state)
        return mask.copy(),tuple(s.propose(ids) for s in self.states),state

    def accept(self,proposal):
        super().accept(proposal[:2])
        if len(proposal)==3:
            self.store.set_elements(proposal[2])


class CornerModel(PositionedBVModel):
    source = '四角分频 · 6 BV · 47 点 PNGF · 准静态 PEEC'

    @property
    def features(self):
        return tuple(self.settings['features'])

    def table_directory(self,g):
        return CACHE

    def topology(self,g):
        regular = super().topology(g)
        taps = tuple(r*g['columns_x']+c for r,c in self.settings['taps'])
        return replace(regular,contact_groups=regular.contact_groups[2:4],required_taps=taps,
                       empty_cells=tuple(np.flatnonzero(self.settings['reserved_mask'])))

    def locked_cells(self,g):
        return super().locked_cells(g)+tuple(map(tuple,self.settings['taps']))

    def validate_config(self,config):
        if config.target!=TARGET or config.dc_path_policy!='connected':
            raise ValueError('四角版需要原 7.125–8.4 GHz 目标及必须直通')
        if (config.enhancement not in ('tabu','none','anneal','adaptive',*DBS_METHODS) or config.genetic_on_stall
                or config.genetic_external_seeds or config.restart_enabled):
            raise ValueError('四角版支持固定谐振器 DBS、自适应多目标、贪心、禁忌和退火，请关闭遗传接力、外部种子及停滞回退')

    def check_cache(self,g,table=None):
        folder = Path(table) if table else CACHE
        marker = folder/'verification.json'
        if not marker.is_file():
            raise ValueError('四角表尚未通过复核，请先运行 python -m simulation.corner_bank --gpu')
        info = json.loads(marker.read_text())
        if (info['identity']!=self.settings['identity'] or FEATURE not in self.features
                or any(not 0<=info['baseline'].get(str(f),np.inf)<2e-6 for f in FREQ)
                or len(info['checks'])!=3 or any(not (0<=v['max_abs_delta']<2e-6 and
                        0<=v['residual']<1e-6) for v in info['checks'].values())
                or any((folder/filename(f*1e9)).stat().st_size!=info['table_bytes'] for f in FREQ)):
            raise ValueError('四角缓存与当前几何不一致或缺少已验证的频点')

    def open_store(self,table,g):
        self.check_cache(g,table)
        bank = make_bank()
        if g!=bank.g or model_settings(bank,self.settings['lc_elements'])!=self.settings:
            raise ValueError('四角版图与建表参数不符')
        return CornerStore(Path(table),bank,self.settings)

    def search(self,store,frequencies,mask,config,cells=None,**kwargs):
        self.validate_config(config)
        if config.tune_lc and not store.extended:
            raise ValueError('请先运行 python -m simulation.corner_split 生成右上叉指扩展表')
        if tuple(frequencies)!=tuple(FREQ):
            raise ValueError('四角版须使用完整的 47 点采样')
        store.bank.check(mask,store.selected)
        locked = set(self.locked_cells(store.geometry))
        cells = tuple(c for c in (np.ndindex(mask.shape) if cells is None else cells)
                      if not store.bank.reserved[c] and c not in locked)
        progress = kwargs.pop('initial_progress',None)
        return search(CornerNetwork(store,frequencies,mask,progress),self.topology(store.geometry),
                      frequencies,config,cells=cells,**kwargs)
