"""Desktop/search adapter for the 41x40 twin-LC experiment."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from simulation.branch_trial_41x40 import TARGET
from simulation.hybrid_pngf import CACHE, KIND, ROOT, REFERENCE, Table, filename, load_layout, partition, plan
from simulation.positioned_bv_model import PositionedBVModel
from geometry.tunable_lc import variant
from optimization.mom_pixel_updates import PixelNetwork

RESULTS = ROOT/'optimization_results_41x40_LC'
SEED = RESULTS/'双支路_4GHz_4BV'/'initial.npz'


class HybridStore:
    def __init__(self, folder, geometry, settings):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder/'manifest.json').read_text(encoding='utf-8'))
        self.layout, self.start = load_layout(self.folder)
        self.geometry = geometry
        self.checkpoint_geometry = dict(geometry, model_settings=settings, model_features=settings['features'])
        self.reserved = np.asarray(settings['reserved_mask'], bool)
        _, self.variable = partition(self.layout)
        self.settings = settings
        self.selected = tuple(settings.get('lc_elements', ()))
        self.tunable = False
        if self.selected:
            self.enable_tuning()

    def enable_tuning(self):
        if self.tunable:
            return
        from simulation.tunable_pngf import EXTRA, variable_map, identity
        original = self.manifest['model_settings']
        rows, self.by_id = variable_map(self.layout, original['lc_mm'])
        key = identity(original, rows)
        terms = json.loads((EXTRA/'terms.json').read_text())
        check = json.loads((EXTRA/'direct_check.json').read_text())
        if (terms['identity'] != key or check['identity'] != key
                or len(check['direct_errors']) != 3 or max(check['direct_errors'].values()) > 2e-6
                or any(not (EXTRA/filename(f*1e9)).exists() or
                       not 0 <= terms['residuals'].get(str(round(f*1e9)), np.inf) <= 2e-6 for f in plan())):
            raise ValueError('谐振器可调缓存尚未通过校验，请运行 python -m simulation.tunable_pngf --gpu')
        self.tunable = True
        self.set_elements(self.selected)

    def set_elements(self, selected):
        self.selected = tuple(sorted(selected))
        self.settings = variant(self.manifest['model_settings'], self.selected)
        self.checkpoint_geometry['model_settings'] = self.settings

    def trial_ids(self, mask, selected):
        body = self.body_ids(mask)
        if not selected:
            return body
        return np.r_[body, np.unique(np.concatenate([self.by_id[i] for i in selected]))]

    def ids(self, mask):
        return self.trial_ids(mask, self.selected)

    def body_ids(self, mask):
        if np.any(mask[self.reserved]):
            raise ValueError('普通像素不能占用固定谐振器区域')
        return np.flatnonzero(self.layout.branches(mask)[self.variable-2])

    def port_table(self, hz):
        if self.tunable:
            from simulation.tunable_pngf import EXTRA, TunableTable
            return TunableTable(self.folder/filename(hz), EXTRA/filename(hz))
        return Table(self.folder/filename(hz))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        # FrequencyState owns the read-only mappings until the search exits.
        pass


class TunableNetwork(PixelNetwork):
    """Keep subpixel state separate from the physical 41x40 mask."""
    def propose_lc(self, toggles):
        selected = tuple(sorted(set(self.store.selected).symmetric_difference(toggles)))
        ids = self.store.trial_ids(self.mask, selected)
        return self.mask.copy(), tuple(state.propose(ids) for state in self.states), selected

    def accept(self, proposal):
        super().accept(proposal[:2])
        if len(proposal) == 3:
            self.store.set_elements(proposal[2])


class HybridModel(PositionedBVModel):
    source = '双支路 4 BV · 混合 PNGF 优化采样 · 准静态 PEEC · 未经 ADS 校准'

    @property
    def features(self):
        return tuple(self.settings['features'])

    def table_directory(self, g):
        return CACHE

    def check_cache(self, g, table=None):
        folder = Path(table) if table is not None else CACHE
        meta = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        verified = json.loads((folder/'verification.json').read_text(encoding='utf-8'))
        expected = meta['model_settings']
        if 'lc_elements' in self.settings:
            expected = variant(expected, self.settings['lc_elements'])
        if (meta['formulation'] != KIND or self.settings != expected
                or g != meta['geometry'] or not verified.get('validated')
                or verified['identity'] != meta['identity'] or self.settings['identity'] != meta['identity']
                or any(not (folder/filename(f*1e9)).is_file() or
                       not 0 <= verified['errors'].get(str(f), np.inf) <= 2e-6 for f in plan())):
            raise ValueError('双支路缓存未通过校验或与当前几何不一致')

    def open_store(self, table, g):
        self.check_cache(g, table)
        return HybridStore(table, g, self.settings)

    def topology(self, g):
        regular = super().topology(g)
        # The first two vias terminate the capacitor-isolated spirals.
        taps = tuple(r*g['columns_x']+c for r, c in self.settings['taps'])
        return replace(regular, contact_groups=regular.contact_groups[2:], required_taps=taps,
                       empty_cells=tuple(np.flatnonzero(self.settings['reserved_mask'])))

    def locked_cells(self, g):
        return super().locked_cells(g) + tuple(map(tuple, self.settings['taps']))

    def validate_config(self, config):
        super().validate_config(config)
        if config.target != TARGET:
            raise ValueError('本轮双支路缓存仅支持原 7.125–8.4 GHz 带通目标及其采样')
        if config.tune_lc and (config.enhancement not in ('tabu','none','anneal','adaptive')
                               or config.genetic_on_stall or config.restart_enabled):
            raise ValueError('谐振器联合优化支持自适应多目标、贪心、禁忌或退火，请关闭遗传接力和停滞回退')
        if config.genetic_external_seeds:
            raise ValueError('双支路实验不混入外部随机版图')

    def search(self, store, frequencies, mask, config, cells=None, **kwargs):
        if tuple(frequencies) != plan():
            raise ValueError('双支路实验需要完整的 32 点采样')
        cells = tuple(c for c in (np.ndindex(mask.shape) if cells is None else cells)
                      if not store.reserved[c])
        if config.tune_lc:
            from optimization.mom_search import search
            self.validate_config(config)
            locked = set(self.locked_cells(store.geometry))
            if any(not mask[cell] for cell in locked):
                raise ValueError('支路接点与原孔中心必须保留')
            store.enable_tuning()
            oracle = TunableNetwork(store, np.asarray(frequencies)*1e9, mask, mixed=config.enhancement == 'adaptive')
            return search(oracle, self.topology(store.geometry), frequencies, config,
                          cells=tuple(c for c in cells if c not in locked), **kwargs)
        return super().search(store, frequencies, mask, config, cells=cells, **kwargs)


def write_seed():
    meta = json.loads((CACHE/'manifest.json').read_text(encoding='utf-8'))
    model = HybridModel(meta['model_settings'])
    model.check_cache(meta['geometry'])
    _, mask = load_layout(CACHE)
    model.topology(meta['geometry']).validate(mask)
    with np.load(REFERENCE/'samples.npz') as a:
        np.testing.assert_array_equal(mask, a['body_mask'])
        samples = dict(zip(a['frequencies_ghz'], a['scattering']))
    summary = dict(geometry=meta['geometry'], model_settings=model.settings, target=asdict(TARGET),
                   source='direct PEEC', reference=str(REFERENCE))
    SEED.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SEED, mask=mask, frequencies_ghz=plan(), scattering=[samples[f] for f in plan()],
                        summary=json.dumps(summary), requires_model_features=np.array(model.features))
    return SEED


if __name__ == '__main__':
    import argparse
    from simulation.hybrid_pngf import prepare
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    prepare(gpu=parser.parse_args().gpu)
    print(write_seed())
