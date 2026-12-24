"""Two-port PEEC controls for the upper-left 41x40 LC branch trials."""
import argparse
import json
from pathlib import Path

import numpy as np

from desktop.sparameter_report import export_report
from geometry.backside_via import _from_rectangles
from geometry.compact_idc_41x40 import tile
from geometry.corner_lc_41x40 import place
from geometry.mom_layout import build_layout
from geometry.pixel_design import ROOT, load_geometry
from geometry.stacked_lc_41x40 import clearance, mesh
from simulation.branch_trial_41x40 import TABLE, TARGET
from simulation.mom_comparison import drawing_rectangles, write_sweep
from simulation.mom_device import assemble_terms, impedance_at, direct
from simulation.multi_bv_pngf import MultiBVNetwork
from simulation.spiral_size_trial_41x40 import db


def build(g, name, fine):
    feeds = np.asarray([r[1:] for r in drawing_rectangles(g, np.zeros((41, 40), bool))])*1000
    area = g['optimization_region']
    line = [area['x_min']*1000, area['x_max']*1000, -50, 50]
    if name == 'through':
        base = build_layout(g, fine)
        panels = np.vstack([base.rectangles_m[base.owners == -1]*1e6, tile(*line, 50/fine)])
        layout = _from_rectangles(panels/1000, np.full(len(panels), -1), (41, 40), g)
        return layout, np.vstack([feeds, line]), {}, {}
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    shape, parts, shifted, info = place(g, settings, name)
    a, b, y = info['input_edge_um']
    x = line[0]+50*int(((a+b)/2-line[0])//50)
    if not x <= a < b <= x+50 or shape.main != 100:
        raise ValueError('Unexpected tap geometry')
    parts['link'] = [[x, x+50, line[3], y]]
    rect = np.vstack([*parts.values(), feeds, line])
    info.update(link_um=parts['link'][0], minimum_gap_um=clearance(rect))
    layout = mesh(g, shifted, shape, isolated=False, fine=fine, parts=parts)
    return layout, rect, shifted, info


CASES = ('through', 'edge', 'four', 'horizontal')
SOURCE = '41x40 direct quasi-static PEEC, pad centres, 100 um line, 50 um link'


def solve_case(out, name, fine=2, *, frequencies=None, pair_drop=None):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    ref = g['feed']['reference_impedance_ohm']
    if pair_drop is None:
        layout, rect, shifted, info = build(g, name, fine)
        network_type = MultiBVNetwork
    else:
        from simulation.corner_lc_pair_41x40 import paired_layout, MirrorPair
        layout, rect, shifted, info = paired_layout(g, name, fine, pair_drop)
        network_type = MirrorPair
        name = f'pair_{name}_{pair_drop}'
    print(name, len(layout.ends), 'branches', flush=True)
    folder = out/name
    folder.mkdir(parents=True, exist_ok=False)
    np.savetxt(folder/'M1_rectangles_mm.csv', np.column_stack((np.full(len(rect), 9), rect/1000)),
               delimiter=',', header='ADS_layer,x_min_mm,x_max_mm,y_min_mm,y_max_mm',
               comments='', fmt=('%d', '%.9f', '%.9f', '%.9f', '%.9f'))
    if shifted:
        network = network_type(layout, g, shifted)
        for i, centre in enumerate(network.centres):
            outline = network.spec.outline_mm(centre)
            filename = 'BV_polygon_mm.csv' if len(network.centres) == 1 else f'BV_{i+1}_polygon_mm.csv'
            np.savetxt(folder/filename, np.column_stack((np.full(len(outline), 15), outline)),
                       delimiter=',', header='ADS_layer,x_mm,y_mm', comments='', fmt=('%d', '%.9f', '%.9f'))
        solve = network.solve
    else:
        active = np.ones(len(layout.ends), bool)
        terms = assemble_terms(layout, g, active)

        def solve(hz):
            return direct(impedance_at(terms, hz), np.ones(len(active)+2, bool), ref)

    samples = {}

    def sample(f):
        if f not in samples:
            s = solve(f*1e9)
            if (not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False).max() > 1+1e-7
                    or abs(s[0, 1]-s[1, 0]) > 1e-8):
                raise ValueError(f'Invalid response at {f} GHz')
            samples[f] = s
            if f == 4 or len(samples) % 20 == 0:
                print(name, len(samples), f, db(s[:, 0]), flush=True)
        return abs(samples[f][1, 0])

    sample(4.)
    if frequencies is None:
        frequencies = np.r_[np.arange(50, 2001, 25)/100, np.arange(300, 501, 5)/100,
                            6.625, np.linspace(7.125, 8.4, 9), 8.9]
    for f in np.unique(frequencies):
        sample(f)
    dip = min((f for f in samples if 3 <= f <= 5), key=sample)
    if 3 < dip < 5:
        for f in np.round(dip+np.arange(-4, 5)/100, 3):
            sample(f)
    freq = np.array(sorted(samples))
    s = np.stack([samples[f] for f in freq])
    np.savez_compressed(folder/'samples.npz', frequencies_ghz=freq, scattering=s)
    write_sweep(folder, freq, s, ref, 'response', 'pad_center')
    export_report(folder, freq, s, TARGET, SOURCE, name, ref)
    dip = min((f for f in samples if 3 <= f <= 5), key=sample)
    info.update(source=SOURCE, mesh_factor=fine, settings=shifted, frequency_count=len(freq),
                at_4_s11_s21_db=db(samples[4.][:, 0]).tolist(),
                minimum_3_to_5_ghz=float(dip), minimum_3_to_5_db=float(db(sample(dip))))
    (folder/'summary.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    print(name, 'done', dip, db(sample(dip)), flush=True)


def compare(out):
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if n in fonts), 'sans-serif')
    colors = ('#768598', '#c5760b', '#087b74', '#6542af')
    labels = ('无支路直通线', '3 列 × 8 行', '4 列 × 12 行', '13 列 × 7 行')
    with plt.rc_context({'font.family': family, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.7), layout='constrained',
                                 gridspec_kw={'width_ratios': (1.6, 1)})
        detail, panels = plt.subplots(3, 2, figsize=(11.5, 10.7), layout='constrained',
                                      gridspec_kw={'width_ratios': (1, 1.95)})
        marks = []
        for index, (name, color, label) in enumerate(zip(CASES, colors, labels)):
            folder = out/name
            with np.load(folder/'samples.npz') as archive:
                f = archive['frequencies_ghz']
                s = db(archive['scattering'][:, :, 0])
            for row, param in enumerate((1, 0)):
                for col, ax in enumerate(axes[row]):
                    ax.plot(f, s[:, param], '--' if not index else '-', lw=1.75, color=color,
                            label=label, marker='.' if col else None, ms=3.4)
            if not index:
                continue
            local = np.flatnonzero((f >= 3) & (f <= 5))
            dip = local[s[local, 1].argmin()]
            marks.append(f'{label}    {f[dip]:.2f} GHz    {s[dip, 1]:.2f} dB')
            axes[0, 1].plot(f[dip], s[dip, 1], 'o', ms=7, mec='white', mfc=color)
            layout, chart = panels[index-1]
            rect = np.loadtxt(folder/'M1_rectangles_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
            bv = np.loadtxt(folder/'BV_polygon_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
            tiles = [Rectangle((a, c), b-a, d-c) for a, b, c, d in rect]
            layout.add_collection(PatchCollection(tiles, facecolor='#cf821b', edgecolor='none'))
            layout.add_patch(Polygon(bv, fc='#782a66', ec='none'))
            layout.add_patch(Rectangle((6000, -1025), 2000, 2050, lw=.9, fill=False, ec='#aebcca'))
            layout.set(aspect='equal', xlim=(5790, 8210), ylim=(-1075, 1075))
            for i, x in enumerate((5900, 8100), 1):
                layout.scatter(x, 0, c='#15507b', s=10)
                layout.text(x, -190, f'P{i}', ha='center', va='top')
            layout.axis('off')
            layout.set_title(label, color=color, fontweight='bold')
            for k, c in enumerate(('#c64d21', '#2074aa')):
                chart.plot(f, s[:, k], '.-', color=c, ms=3.2, lw=1.6, label=f'S{k+1}1')
            chart.grid(alpha=.22)
            chart.set(xlim=(.5, 20), ylabel='幅度 (dB)', xticks=(.5, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20))
            chart.axvline(4, color='#425062', ls=':', lw=.9)
            chart.set_title(f"4 GHz     S11  {s[f == 4, 0].item():.2f} dB     S21  {s[f == 4, 1].item():.2f} dB")
        for row, param in enumerate(('S21', 'S11')):
            for col, ax in enumerate(axes[row]):
                ax.grid(alpha=.22)
                ax.axvline(4, ls=':', lw=1, color='#424c60')
                ax.set_ylabel(param+' (dB)')
                if col:
                    ax.set_xlim(3, 5)
                    ax.set_xticks(np.arange(3, 5.1, .25))
                    values = np.concatenate([line.get_ydata()[(line.get_xdata() >= 3)
                                            & (line.get_xdata() <= 5)] for line in ax.lines
                                             if line.get_label() in labels])
                    margin = (values.max()-values.min())*.075
                    ax.set_ylim(values.min()-margin, values.max()+margin)
                else:
                    ax.set_xlim(.5, 20)
                    ax.set_xticks((.5, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20))
                if row:
                    ax.set_xlabel('频率 (GHz)')
        axes[0, 0].set_title('全频段')
        axes[0, 1].set_title('3–5 GHz 局部放大 · 大圆点标记 S21 采样最低值')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
                   ncols=4, frameon=False, fontsize=11)
        fig.supxlabel('左上角接地支路与直通线联合求解  ·  准静态 PEEC  ·  两端口均为 50 Ω', fontsize=10)
        fig.savefig(out/'comparison.png', dpi=170)
        plt.close(fig)
        panels[-1, 1].set_xlabel('频率 (GHz)')
        detail.legend(*panels[0, 1].get_legend_handles_labels(), loc='outside upper center',
                      ncols=2, frameon=False, fontsize=12)
        detail.supxlabel('左图为 41 行 × 40 列区域及馈电，紫色为 BV  ·  右图为准静态 PEEC 双端口响应', fontsize=10)
        detail.savefig(out/'layouts_and_s.png', dpi=180)
        plt.close(detail)
        print(*marks, sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=(*CASES, 'all', 'compare'), default='all')
    args = parser.parse_args()
    for case in CASES if args.case == 'all' else (args.case,):
        if case != 'compare':
            solve_case(args.output, case)
    if args.case in ('all', 'compare'):
        compare(args.output)
