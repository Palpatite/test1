"""Independent 41x40 connected, shunt-BV bandpass entry. Start only with click/--start."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from geometry.pixel_design import ROOT, load_geometry, geometry_tag
from geometry.backside_via import selected_layout
from optimization.filter_target import FilterTarget
from optimization.mom_search import SearchConfig
from optimization.mom_pixel_updates import PixelNetwork
from simulation.bv_search_model import FixedBVModel
from simulation.bv_global_pngf import build
from simulation.bv_peec import BVNetwork

GEOMETRY = ROOT/'config/pixel_geometry_41x40.json'
VIA = ROOT/'config/bv_stadium_41x40.json'
RESULTS = ROOT/'optimization_results_41x40_BV'
TARGET = FilterTarget('bandpass',(8,9),((.5,6.8),(10.2,20)))


def prepare(g,model,root=RESULTS,seed=2026120109):
    root=Path(root)
    seed_dir=root/'随机初始版图'/'连通'/f'{geometry_tag(g)}_BV_seed_{seed}'
    if not seed_dir.exists():
        model.generate_seed(g,seed_dir,seed)
    data=json.loads((seed_dir/'grid.json').read_text(encoding='utf-8'))
    if data.get('model_settings') != model.settings:
        raise ValueError('Existing BV seed belongs to another physical model')
    build(model.table_directory(g),g,model.settings)
    store=model.open_store(model.table_directory(g),g)
    mask=np.asarray(data['grid'],bool)
    model.topology(g).validate(mask)
    frequencies=(.5,8.5,20.)
    network=PixelNetwork(store,np.asarray(frequencies)*1e9,mask)
    physical=selected_layout(store.layout,mask)
    direct=BVNetwork(physical,g,store.spec,model.settings['centre_mm'],
                     model.settings['conductivity_S_m'],allow_signal_ground=True)
    exact=np.asarray([direct.solve(f*1e9)[0] for f in frequencies])
    error=float(abs(network.current_result()-exact).max())
    preview_error=None
    locked=set(model.locked_cells(g))
    for cell in np.ndindex(mask.shape):
        changed=mask.copy();changed[cell]^=True
        if cell not in locked and model.topology(g).inspect(changed).valid:
            preview_error=float(abs(network.result(network.propose_flip(*cell))-network.evaluate_mask(changed)).max())
            break
    if not np.isfinite(exact).all() or error>1e-8 or preview_error is None or preview_error>1e-8:
        raise ValueError(f'BV full-area/low-rank check failed: {error}, {preview_error}')
    from desktop.presets import save_preset
    target_file=save_preset(TARGET,root/'目标与算法参数')
    info=dict(status='prepared',model_settings=model.settings,model_identity=store.manifest['identity'],
              table=str(model.table_directory(g)),initial_grid=str(seed_dir/'grid.json'),
              target_file=str(target_file),target=asdict(TARGET),check_frequencies_ghz=frequencies,
              direct_max_complex_s_error=error,low_rank_preview_error=preview_error,
              full_area=True,subdivision=1,ads_validated=False,optimizer_started=False,
              limitations='Fixed single BV; quasi-static prototype; mesh/ADS validation remains outstanding')
    (root/'preparation.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    store.close()
    print(json.dumps(info,ensure_ascii=True),flush=True)
    return seed_dir/'grid.json'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--budget',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=2026120109)
    parser.add_argument('--algorithm',choices=('none','tabu','anneal','genetic','nsga2','map_elites','paper_ga'),default='adaptive')
    parser.add_argument('--grid',type=Path)
    args=parser.parse_args()
    if args.algorithm == 'paper_ga':
        args.budget = None
    if (args.budget is not None and not 1<=args.budget<=100000) or not 0<=args.seed<2**31:
        parser.error('Invalid budget or seed')
    if args.prepare_only and args.start:
        parser.error('--prepare-only cannot start a search')
    g=load_geometry(GEOMETRY)
    model=FixedBVModel.from_file(g,VIA)
    if args.prepare_only:
        prepare(g,model,seed=args.seed)
        return 0
    if not (RESULTS/'preparation.json').is_file():
        raise ValueError('先运行 python -m desktop.bv_launcher --prepare-only 准备BV表和起点')
    info=json.loads((RESULTS/'preparation.json').read_text(encoding='utf-8'))
    if info['model_settings']!=model.settings:
        raise ValueError('BV物理参数已改变，请重新准备对应缓存')
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from desktop.app import MainWindow
    app=QApplication(sys.argv[:1])
    window=MainWindow(g,initial_grid=args.grid or Path(info['initial_grid']),output_root=RESULTS,
                      target=TARGET,model=model,automatic=args.algorithm == 'adaptive')
    window.settings=SearchConfig(seed=args.seed,enhancement=args.algorithm,evaluation_budget=args.budget,
                                  target=TARGET,dc_path_policy='connected',regional_groups=True)
    window.method.setCurrentIndex(window.method.findData(args.algorithm))
    window.seed.setValue(args.seed)
    if args.budget is not None:
        window.budget.setValue(args.budget)
    window.connection.setCurrentIndex(window.connection.findData('connected'))
    window.genetic.setChecked(False);window.regional.setChecked(True)
    window._set_frequencies(sorted(set((*TARGET.sample_plan(),8.25,8.5,8.75,*TARGET.probes[0]))))
    window.show()
    if args.start:
        QTimer.singleShot(0,window._start)
    return app.exec()


if __name__=='__main__':
    if '--prepare-only' in sys.argv:
        raise SystemExit(main())
    from desktop.launcher import launch
    raise SystemExit(launch(main))
