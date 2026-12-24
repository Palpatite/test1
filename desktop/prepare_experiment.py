"""Prepare an isolated geometry experiment without starting an optimizer."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from geometry.pixel_design import load_geometry, baseline_directory, initial_grid, export
from geometry.mom_layout import pad_port_points_mm
from geometry.seed_files import seed_grid
from optimization.random_seed import generate
from optimization.pixel_topology import PixelTopology
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_global_pngf import build, Store, table_directory
from simulation.mom_device import assemble_terms, impedance_at, direct
from desktop.result_files import results_directory
from desktop.presets import save_preset, load_preset
from optimization.filter_target import target_from


def prepare(geometry_path, seeds=(2026112801, 2026112802, 2026112803), target=None):
    g = load_geometry(geometry_path)
    if not g.get('experiment_id'):
        raise ValueError('Preparation requires an explicit independent experiment_id')
    root = results_directory(g)
    root.mkdir(parents=True, exist_ok=True)
    baseline = baseline_directory(g)
    export(g, initial_grid(g), baseline)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be nonempty and distinct')
    records = []
    for disconnected, category in ((False, '连通'), (True, '不连通')):
        for number, seed in enumerate(seeds, 1):
            out = root/'随机初始版图'/category/f'随机{number:03d}'
            if out.exists():
                data = json.loads(seed_grid(out).read_text(encoding='utf-8'))
                if data.get('geometry') != g:
                    raise ValueError(f'Existing seed has different geometry: {out}')
                info = json.loads((out/'summary.json').read_text(encoding='utf-8'))
                if info.get('seed') != seed:
                    raise ValueError(f'Existing numbered seed uses a different random seed: {out}')
            else:
                print(f'Generating {category} seed {seed}', flush=True)
                info = generate(g, seed, out, independent=True, require_connected=not disconnected)
            records.append(dict(category=category, path=str(seed_grid(out)), **info))
    target = target_from(target)
    goal = save_preset(target, root.parent/'design_targets')
    print('Building/reloading independent full-area PNGF', flush=True)
    table = table_directory(g)
    manifest = build(table, g)
    store = Store(table, g)
    frequencies = np.array([.5, 8., 20.])
    checks = []
    sample_masks, sample_s, direct_s = [], [], []
    # This validates fixed layouts and one preview; it is not a search/optimization.
    for record in (None, next(r for r in records if r['category'] == '不连通')):
        name = 'straight_baseline' if record is None else 'disconnected_random_seed'
        mask = np.array(initial_grid(g) if record is None else
                        json.loads(Path(record['path']).read_text(encoding='utf-8'))['grid'], bool)
        print(f'Checking PNGF against independent direct MoM: {name}', flush=True)
        topology = PixelTopology.from_layout(store.layout, require_connected=record is None)
        topology.validate(mask)
        network = PixelNetwork(store, frequencies*1e9, mask)
        terms = assemble_terms(store.layout, g, store.layout.branches(mask))
        exact = np.array([direct(impedance_at(terms, f*1e9), np.ones(len(terms[2]), bool), store.ref)
                          for f in frequencies])
        error = float(np.max(np.abs(network.current_result()-exact)))
        # A topology-valid single flip exercises the low-rank preview without committing it.
        preview_error = None
        for r, c in np.ndindex(mask.shape):
            candidate = mask.copy()
            candidate[r, c] ^= True
            if topology.inspect(candidate).valid:
                preview = network.result(network.propose_flip(r, c))
                preview_error = float(np.max(np.abs(preview-network.evaluate_mask(candidate))))
                break
        if not np.isfinite(exact).all() or error > 1e-8 or preview_error is None or preview_error > 1e-8:
            raise ValueError(f'PNGF consistency check failed: {name}, {error}, {preview_error}')
        checks.append(dict(name=name, frequencies_ghz=frequencies.tolist(),
                           max_complex_s_error=error, preview_error=preview_error))
        sample_masks.append(mask.copy())
        sample_s.append(network.current_result().copy())
        direct_s.append(exact)
        if record is not None:
            record.update(simulated=True, simulation_scope='three-frequency model validation only',
                          validation_frequencies_ghz=frequencies.tolist())
            path = Path(record['path']).parent/'summary.json'
            info = json.loads(path.read_text(encoding='utf-8'))
            info.update({k: record[k] for k in ('simulated', 'simulation_scope', 'validation_frequencies_ghz')})
            path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        del network
    validation = root/'模型准备与验证'
    validation.mkdir(exist_ok=True)
    np.savez_compressed(validation/'samples.npz', masks=np.array(sample_masks), frequencies_ghz=frequencies,
                        scattering=np.array(sample_s), direct_scattering=np.array(direct_s),
                        model_identity=manifest['identity'], source='Three-frequency quasi-static MoM consistency check')
    with (validation/'samples.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        entries = [('S11', 0, 0), ('S21', 1, 0), ('S12', 0, 1), ('S22', 1, 1)]
        writer.writerow(['layout', 'frequency_GHz', *(f'{model}_{name}_{part}' for model in ('PNGF', 'direct_MoM')
                         for name, _, _ in entries for part in ('dB', 'real', 'imag'))])
        for k, check in enumerate(checks):
            for j, freq in enumerate(frequencies):
                writer.writerow([check['name'], float(freq), *(float(v) for model in (sample_s[k], direct_s[k])
                    for _, a, b in entries for v in (20*np.log10(max(abs(model[j, a, b]), 1e-15)),
                                                    model[j, a, b].real, model[j, a, b].imag))])
    report = dict(status='prepared', optimization_started=False, geometry=g,
                  geometry_file=str(Path(geometry_path).resolve()), result_root=str(root),
                  pngf_table=str(table), model_identity=manifest['identity'],
                  table_bytes=manifest['table_bytes'], target_file=str(goal), target=asdict(target),
                  port_positions_mm=pad_port_points_mm(g), baseline=str(baseline/'grid.json'),
                  seeds=records, checks=checks,
                  limitation='Quasi-static MoM/PNGF consistency only, not ADS validation or an optimized filter.')
    (root/'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (root/'使用说明.md').write_text('# 独立像素数量实验\n\n'
        f'{g["rows_y"]}行×{g["columns_x"]}列；像素{g["pixel_size"]*1000:g} μm。\n\n'
        '随机起点分为连通与不连通，按本轮直通选项筛选；按类型默认时低通要求连通，无 BV 带通禁止直通，含 BV 带通、高通及多通带不限。保留浮置金属，包括单格孤岛；不再补邻格或删除抽到的像素。'
        '图片只表示几何；未优化。仅对直通基线与首张不连通起点执行三频点模型核查，未执行全频扫描。\n\n'
        'PNGF准备与三频点核查见preparation.json；物理近似不变，不代表ADS验证。优化后仍按算法/目标/独立轮次保存，'
        '中途可选择保存最佳并标记未完成，或停止且不保存本轮。目标文件仅保存设计指标，不导入算法。\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--target-file', type=Path)
    args = parser.parse_args()
    result = prepare(args.geometry, target=load_preset(args.target_file) if args.target_file else None)
    print(json.dumps({k: v for k, v in result.items() if k != 'seeds'}, ensure_ascii=False, indent=2))
