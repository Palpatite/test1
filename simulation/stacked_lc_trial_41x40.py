"""Compare footprint, low-side dip and passband for 3 µm clearance LC branches."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from desktop.sparameter_report import export_report
from geometry.pixel_design import ROOT, load_geometry
from geometry.stacked_lc_41x40 import Shape, artwork, clearance, footprint, mesh
from simulation.branch_trial_41x40 import TABLE, TARGET
from simulation.compact_idc_trial_41x40 import SOURCE, oneport
from simulation.mom_comparison import drawing_rectangles, write_sweep
from simulation.multi_bv_pngf import MultiBVNetwork
from simulation.spiral_size_trial_41x40 import db, resonances


CASES = {
    'small': Shape(5, 3, 66, 3, 122, bus=6),
    'medium': Shape(4, 14, 61, 3, 172, bus=12),
    'balanced': Shape(3, 36, 54, 3, 295, bus=12),
    'minimum': Shape(5, 3, 69, 3, 106, bus=8),
    'compact': Shape(4, 14, 61, 3, 162, bus=12),
    'tuned': Shape(3, 37, 54, 3, 325, bus=18),
}


def plot_results(out, names):
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if f in available), 'sans-serif')
    with plt.rc_context({'font.family': family}):
        fig = plt.figure(figsize=(12, 7.6), layout='constrained')
        grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.1))
        panels = grid[:, 0].subgridspec(1, len(names))
        zoom, wide = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
        for index, (name, color) in enumerate(zip(names, ('#6c7483', '#007b70', '#b54413'))):
            folder = out/name
            result = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            rect = np.loadtxt(folder/'M1_rectangles_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
            bv = np.loadtxt(folder/'BV_polygon_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
            np.testing.assert_allclose(clearance(rect), result['min_gap_um'], atol=1e-7)
            dims = result['footprint']
            w, h = dims['width_um'], dims['height_um']
            label = f'{w:g} × {h:g} μm'
            ax = fig.add_subplot(panels[index])
            tiles = [Rectangle((x0, y0), x1-x0, y1-y0) for x0, x1, y0, y1 in rect]
            ax.add_collection(PatchCollection(tiles, facecolor='#e7a029', edgecolor='none'))
            ax.add_patch(Polygon(bv, fc='#94345a', ec='none'))
            mid = (rect[:-5, 0].min()+rect[:-5, 1].max())/2
            ax.set(xlim=(mid-205, mid+205), ylim=(-65, 750), aspect='equal')
            ax.set_axis_off()
            ax.set_title(f"{label}\n{dims['area_mm2']:.4f} mm²", color=color, fontsize=11)
            detail, (full, branch) = plt.subplots(1, 2, figsize=(10.5, 7),
                                                  gridspec_kw={'width_ratios': [1.75, 1]},
                                                  layout='constrained')
            for view in (full, branch):
                view.add_collection(PatchCollection(tiles, facecolor='#e7a029', edgecolor='none'))
                view.add_patch(Polygon(bv, fc='#94345a', ec='none'))
                view.set(aspect='equal', xlabel='x (μm)', ylabel='y (μm)')
            full.set(xlim=(5790, 8210), ylim=(-1050, 1050), title='完整 41 × 40 区域与端口')
            for x in range(6000, 8001, 50):
                full.plot([x, x], [-1025, 1025], color='#dfe5ec', lw=.4, zorder=0)
            for y in range(-1025, 1026, 50):
                full.plot([6000, 8000], [y, y], color='#dfe5ec', lw=.4, zorder=0)
            for k, (x, y) in enumerate(((rect[-5, 0:2].mean(), 0), (rect[-2, 0:2].mean(), 0)), 1):
                full.plot(x, y, 'o', color='#1261a0', ms=4)
                full.text(x, y+80, f'P{k}', color='#1261a0', ha='center')
            branch.set(xlim=(mid-w/2-20, mid+w/2+20), ylim=(-10, h+90), title='螺旋与叉指支路')
            detail.suptitle(f"支路占地 {label}  ·  M1 最小净距 {result['min_gap_um']:g} μm  ·  紫色为 BV")
            detail.savefig(folder/'layout.png', dpi=200)
            plt.close(detail)
            with np.load(folder/'samples.npz') as data:
                f = data['frequencies_ghz']
                s21 = db(data['scattering'][:, 1, 0])
            for chart in (zoom, wide):
                chart.plot(f, s21, '.-', ms=4, lw=1.6, label=label, color=color)
        for ax, limits, title in ((zoom, (3.5, 4.5), '4 GHz 附近传输'),
                                  (wide, (.5, 20), '全频段传输')):
            ax.set(xlim=limits, xlabel='频率 (GHz)', ylabel='S21 (dB)', title=title)
            ax.grid(alpha=.2)
            ax.axvline(4, lw=1, ls=':', color='#41526a')
        wide.axvspan(*TARGET.passband, color='#77b69d', alpha=.24)
        fig.legend(*zoom.get_legend_handles_labels(), loc='outside lower center',
                   ncols=3, fontsize=10, frameon=False)
        fig.suptitle('3 μm 最小净距 · 接地支路同尺度对比与整图响应（准静态 PEEC）', fontsize=15)
        fig.savefig(out/'comparison.png', dpi=200)
        plt.close(fig)


def solve_case(out, name, fine):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    shape = CASES[name]
    out.mkdir(parents=True, exist_ok=False)
    parts = artwork(g, settings, shape)
    geometry = footprint(parts)
    endpoints = drawing_rectangles(g, np.zeros((41, 40), bool))
    feed_tiles = np.asarray([row[1:] for row in endpoints])*1000
    region = g['optimization_region']
    line = [region['x_min']*1000, region['x_max']*1000, -shape.main/2, shape.main/2]
    rect = np.vstack([*parts.values(), feed_tiles, line])
    minimum = clearance(rect)
    if minimum < 3-1e-7:
        raise ValueError('Insufficient clearance')
    with (out/'M1_rectangles_mm.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(('ADS_layer', 'x_min_mm', 'x_max_mm', 'y_min_mm', 'y_max_mm'))
        writer.writerows((9, *[f'{v/1000:.9f}' for v in row]) for row in rect)
    isolated = mesh(g, settings, shape, isolated=True, fine=fine)
    print(name, 'isolated branches', len(isolated.ends), flush=True)
    net = MultiBVNetwork(isolated, g, settings)
    probe = np.arange(365, 436, 5)/100
    z = oneport(net, probe)
    crossing = resonances(probe, z)['series_crossings']
    print(name, 'isolated resonance', crossing, flush=True)
    np.savez_compressed(out/'impedance.npz', frequencies_ghz=probe, impedance_ohm=z)
    del net
    layout = mesh(g, settings, shape, isolated=False, fine=fine)
    print(name, 'complete branches', len(layout.ends), flush=True)
    net = MultiBVNetwork(layout, g, settings)
    outline = net.spec.outline_mm(net.centres[0])
    np.savetxt(out/'BV_polygon_mm.csv', np.column_stack((np.full(len(outline), 15), outline)),
               delimiter=',', header='ADS_layer,x_mm,y_mm', comments='', fmt=('%d', '%.9f', '%.9f'))
    f = np.unique(np.r_[.5, 1, 2, 3, 3.5, np.arange(375, 426, 5)/100,
                         np.arange(392, 409, 2)/100, 4.5, 5, 6, 6.625, 7, np.linspace(7.125, 8.4, 9),
                         8.9, np.arange(9, 21)])
    s = np.stack([net.solve(v*1e9) for v in f])
    if (not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False).max() > 1+1e-7
            or abs(s[:, 0, 1]-s[:, 1, 0]).max() > 1e-8):
        raise ValueError('Non-finite, nonreciprocal or nonpassive response')
    np.savez_compressed(out/'samples.npz', frequencies_ghz=f, scattering=s)
    write_sweep(out, f, s, g['feed']['reference_impedance_ohm'], 'response', 'pad_center')
    export_report(out, f, s, TARGET, SOURCE, name, g['feed']['reference_impedance_ohm'])
    s21, s11 = db(s[:, 1, 0]), db(s[:, 0, 0])
    local = np.flatnonzero((f >= 3.5) & (f <= 4.5))
    lowest = local[np.argmin(s21[local])]
    pb = (f >= TARGET.passband[0]) & (f <= TARGET.passband[1])
    result = dict(source=SOURCE, parameters_um=asdict(shape), footprint=geometry,
                  min_gap_um=minimum, mesh_factor=fine, settings=settings,
                  isolated_resonance=crossing, local_min_ghz=float(f[lowest]),
                  local_min_db=float(s21[lowest]), s21_at_4_db=float(s21[f == 4][0]),
                  worst_pass_s21_db=float(s21[pb].min()), worst_pass_s11_db=float(s11[pb].max()))
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(name, geometry, result['s21_at_4_db'], result['worst_pass_s11_db'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case', choices=CASES)
    group.add_argument('--compare', nargs=3, choices=CASES)
    parser.add_argument('--fine', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.compare:
        plot_results(args.output, args.compare)
    else:
        solve_case(args.output, args.case, args.fine)
