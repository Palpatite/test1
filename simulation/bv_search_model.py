"""Qt-free adapter reusing the existing search and low-rank PixelNetwork for fixed BV."""
from dataclasses import dataclass,replace
import json
from pathlib import Path

import numpy as np

from geometry.mom_layout import build_layout
from geometry.backside_via import load_spec
from optimization.bv_topology import BVTopology
from optimization.pixel_topology import PixelTopology, connection_requirement
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import search
from simulation.bv_global_pngf import (FEATURES, BVStore, model_settings, table_directory, spec_from)
from simulation.prepare_bv_sir import read_pdk, DEFAULT_TECH


@dataclass(frozen=True)
class FixedBVModel:
    settings: dict

    features = FEATURES
    source = 'BV PNGF优化采样 · 准静态非理想BV原型 · 未经ADS校准'

    @classmethod
    def from_file(cls, g, path, tech=DEFAULT_TECH):
        _, data = load_spec(path)
        settings = model_settings(g, data)
        evidence = read_pdk(tech)
        if evidence['separate_wall_plating_enabled']:
            raise ValueError('Separate BV wall plating is not implemented')
        if not np.isclose(evidence['substrate_thickness_um'],g['substrate']['thickness']*1000):
            raise ValueError('BV PDK thickness and model thickness differ')
        settings['conductivity_S_m'] = evidence['conductivity_S_m']
        settings['pdk_source_files'] = evidence['source_files']
        settings['require_ground_connection'] = True
        return cls(settings)

    def table_directory(self, g):
        return table_directory(g, self.settings)

    def open_store(self, table, g):
        return BVStore(table, g, self.settings)

    def topology(self, g):
        regular = PixelTopology.from_layout(build_layout(g), True)
        p, r = g['pixel_size'], g['optimization_region']
        x0,x1,y0,y1 = spec_from(self.settings).contact_mm(self.settings['centre_mm'])
        contacts = tuple(row*g['columns_x']+col for row,col in np.ndindex(regular.shape)
            if min(r['x_min']+(col+1)*p,x1)>max(r['x_min']+col*p,x0)+1e-12
            and min(r['y_min']+(row+1)*p,y1)>max(r['y_min']+row*p,y0)+1e-12)
        return BVTopology(regular.shape, regular.left, regular.right, True, contacts,
                          self.settings.get('require_ground_connection',True))

    def locked_cells(self, g):
        r,p = g['optimization_region'],g['pixel_size']
        x0,x1,y0,y1 = spec_from(self.settings).contact_mm(self.settings['centre_mm'])
        return tuple((row,col) for row,col in np.ndindex((g['rows_y'],g['columns_x']))
            if x0-1e-12<=r['x_min']+col*p and r['x_min']+(col+1)*p<=x1+1e-12
            and y0-1e-12<=r['y_min']+row*p and r['y_min']+(row+1)*p<=y1+1e-12)

    def validate_config(self, config):
        connection_requirement(config.target,config.dc_path_policy)

    def search(self, store, frequencies, mask, config, cells=None, **kwargs):
        self.validate_config(config)
        locked = set(self.locked_cells(store.geometry))
        if any(not mask[cell] for cell in locked):
            raise ValueError('固定BV接触区内的完整像素须保持金属，请使用此BV入口生成的起点')
        cells = tuple(cell for cell in (np.ndindex(mask.shape) if cells is None else cells) if cell not in locked)
        oracle = PixelNetwork(store,np.asarray(frequencies)*1e9,mask,mixed=config.network_mode)
        return search(oracle,self.topology(store.geometry),frequencies,config,cells=cells,**kwargs)

    def generate_seed(self,g,out,seed=2026120109,density=.58,*,require_connected=True):
        out=Path(out)
        if not 0<density<1:
            raise ValueError('金属概率须在0到1之间')
        rng=np.random.default_rng(seed)
        topology=replace(self.topology(g),require_connected=require_connected)
        for attempt in range(1,10001):
            mask=rng.random(topology.shape)<density
            for cell in self.locked_cells(g):
                mask[cell]=True
            if topology.inspect(mask).valid:
                break
        else:
            raise ValueError('未抽到满足所选直通策略及BV连接的随机图，请更换种子或金属概率')
        out.mkdir(parents=True,exist_ok=False)
        data=dict(row_direction='increasing y',grid=mask.astype(int).tolist(),geometry=g,
                  requires_model_features=list(self.features),model_settings=self.settings,
                  generation=dict(seed=seed,density=density,attempt=attempt,
                                  fixed_contact_pixels=list(self.locked_cells(g)),cleanup=False,
                                  require_connected=require_connected))
        (out/'grid.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        return out/'grid.json'
