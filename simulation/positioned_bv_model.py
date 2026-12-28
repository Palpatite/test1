"""Qt-free search adapter for verified, position-specific multi-BV caches."""
from dataclasses import dataclass,replace
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from geometry.backside_via import Stadium
from geometry.mom_layout import build_layout
from optimization.pixel_topology import PixelTopology
from optimization.bv_topology import BVTopologyResult
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import search
from simulation.multi_bv_pngf import FEATURES,MultiBVStore,table_directory,fingerprint
from simulation.bv_search_model import FixedBVModel


class LegacyDesktopBVModel(FixedBVModel):
    """Old physical cache with the unified desktop's explicit target/path choices."""
    def validate_config(self,config):
        from optimization.pixel_topology import connection_requirement
        connection_requirement(config.target,config.dc_path_policy)

    def generate_seed(self,g,out,seed=42,density=.60,*,require_connected=True):
        return _generate_seed(self,g,out,seed,density,require_connected)


def entries(settings):
    if settings is None:
        return ()
    if settings['kind']=='fixed_stadium_bv':
        from simulation.bv_global_pngf import spec_from
        return ((spec_from(settings),settings['centre_mm']),)
    if settings['kind'] in ('positioned_stadium_bv','hybrid_4ghz_41x40_v1','four_corner_41x40_v1'):
        spec=Stadium(**settings['via_dimensions'])
        return tuple((spec,c) for c in settings['centres_mm'])
    raise ValueError('未知BV模型，不能忽略其物理结构')


@dataclass(frozen=True)
class PositionedTopology(PixelTopology):
    has_bv = True
    contact_groups: tuple = ()
    required_taps: tuple = ()
    empty_cells: tuple = ()

    def inspect(self,mask):
        a=np.asarray(mask)
        if a.shape!=self.shape or not np.isin(a,(0,1)).all():
            raise ValueError('Expected a binary positioned-BV mask')
        labs,count=label(a,structure=[[0,1,0],[1,1,1],[0,1,0]])
        flat=labs.ravel()
        parent=list(range(count+1))
        def find(i):
            i=int(i)
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        # Merge only through each physical M1 contact. Never merge separate BVs
        # through the common backside ground to invent a P1-P2 M1 path.
        for group in self.contact_groups:
            components=set(flat[list(group)])-{0}
            if components:
                root=find(min(components))
                for component in components:
                    parent[find(component)]=root
        roots=lambda ids: {find(i) for i in ids if i}
        left,right=roots(flat[list(self.left)]),roots(flat[list(self.right)])
        ground=[roots(flat[list(group)]) for group in self.contact_groups]
        attached=left|right
        taps_ok=all(flat[i] and find(flat[i]) in attached for i in self.required_taps)
        clear=not self.empty_cells or not flat[list(self.empty_cells)].any()
        all_ground=set().union(*ground) if ground else set()
        floating=roots(range(1,count+1))-attached-all_ground
        sizes={i:0 for i in floating}
        for value in flat:
            root=find(value)
            if root in sizes:
                sizes[root]+=1
        return BVTopologyResult(bool(left&right),sum(n==1 for n in sizes.values()),len(sizes),
            sum(sizes.values()),self.require_connected,bool(left and right and taps_ok and clear),
            bool(ground) and all(bool(group&attached) for group in ground),True, allow_islands=self.allow_islands,
            diagonal_conflicts=self.diagonal_count(a))

    def validate(self,mask):
        result=self.inspect(mask)
        result.check_geometry()
        if not result.valid:
            raise ValueError('版图不满足所选M1直通约束，或有BV未通过M1接入端口信号网络；背面地不算M1直通路径')
        return result


@dataclass(frozen=True)
class PositionedBVModel:
    settings: dict
    features=FEATURES
    source='多BV PNGF优化采样 · 准静态PEEC · 未经ADS校准'

    def table_directory(self,g):
        return table_directory(g,self.settings)

    def check_cache(self,g,table=None):
        directory=Path(table) if table is not None else self.table_directory(g)
        marker=directory/'verification.json'
        if not marker.is_file():
            raise ValueError(f'此BV位置尚无已验证缓存，请先建表：{directory}')
        data=json.loads(marker.read_text(encoding='utf-8'))
        if not data.get('validated') or data.get('model_identity')!=fingerprint(g,self.settings):
            raise ValueError('BV缓存验证标记与位置、尺寸或材料不符')

    def open_store(self,table,g):
        self.check_cache(g,table)
        return MultiBVStore(table,g,self.settings)

    def topology(self,g):
        regular=PixelTopology.from_layout(build_layout(g),True)
        p,r=g['pixel_size'],g['optimization_region']
        groups=[]
        for spec,centre in entries(self.settings):
            x0,x1,y0,y1=spec.contact_mm(centre)
            groups.append(tuple(row*g['columns_x']+col for row,col in np.ndindex(regular.shape)
                if min(r['x_min']+(col+1)*p,x1)>max(r['x_min']+col*p,x0)+1e-12
                and min(r['y_min']+(row+1)*p,y1)>max(r['y_min']+row*p,y0)+1e-12))
        return PositionedTopology(regular.shape,regular.left,regular.right,True,tuple(groups))

    def locked_cells(self,g):
        r,p=g['optimization_region'],g['pixel_size']
        contacts=[spec.contact_mm(c) for spec,c in entries(self.settings)]
        return tuple((row,col) for row,col in np.ndindex((g['rows_y'],g['columns_x']))
            if any(x0-1e-12<=r['x_min']+col*p and r['x_min']+(col+1)*p<=x1+1e-12
                and y0-1e-12<=r['y_min']+row*p and r['y_min']+(row+1)*p<=y1+1e-12
                for x0,x1,y0,y1 in contacts))

    def validate_config(self,config):
        # All target types and the existing explicit DC-path choice remain valid.
        from optimization.pixel_topology import connection_requirement
        connection_requirement(config.target,config.dc_path_policy)

    def search(self,store,frequencies,mask,config,cells=None,**kwargs):
        self.validate_config(config)
        locked=set(self.locked_cells(store.geometry))
        if any(not mask[cell] for cell in locked):
            raise ValueError('固定BV接触区内的完整像素不能删除')
        cells=tuple(c for c in (np.ndindex(mask.shape) if cells is None else cells) if c not in locked)
        return search(PixelNetwork(store,np.asarray(frequencies)*1e9,mask,mixed=config.network_mode),self.topology(store.geometry),
                      frequencies,config,cells=cells,**kwargs)

    def generate_seed(self,g,out,seed=42,density=.60,*,require_connected=True):
        return _generate_seed(self,g,out,seed,density,require_connected)


def _generate_seed(model,g,out,seed,density,require_connected):
    if not 0<density<1:
        raise ValueError('金属概率须在0到1之间')
    rng=np.random.default_rng(seed)
    topology=replace(model.topology(g),require_connected=require_connected)
    for attempt in range(1,10001):
        mask=rng.random(topology.shape)<density
        for cell in model.locked_cells(g): mask[cell]=True
        if topology.inspect(mask).valid: break
    else:
        raise ValueError('未抽到满足BV连接的随机图，请更换种子')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    data=dict(grid=mask.astype(int).tolist(),geometry=g,row_direction='increasing y',
              requires_model_features=list(model.features),model_settings=model.settings,
              generation=dict(seed=seed,density=density,attempt=attempt,cleanup=False,
                              require_connected=require_connected))
    (out/'grid.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    return out/'grid.json'
