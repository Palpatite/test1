"""Compare simulated sample points from single and mirrored 41x40 PEEC trials."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from simulation.branch_trial_41x40 import TARGET
from simulation.corner_lc_twoport_41x40 import solve_case
from simulation.spiral_size_trial_41x40 import db

FREQ = np.r_[.5, 1., 2., 3., 3.5, np.arange(370, 431, 5)/100, 4.5, 5., 6., 6.625, 7.,
             np.linspace(7.125, 8.4, 9), 7.25, 7.5, 7.75, 8., 8.25, 8.9, np.arange(9., 21.)]
CASES = ('slim78', 'short84', 'upright91', 'pair_slim78_700', 'pair_upright91_700')


def read_case(folder):
    meta = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    with np.load(folder/'samples.npz') as data:
        f, s = data['frequencies_ghz'], data['scattering']
    if not np.all(np.isin(FREQ, f)) or meta['mesh_factor'] != 2:
        raise ValueError('Need matching mesh and common frequency samples')
    s11, s21 = db(s[:, :, 0]).T
    pb = (f >= TARGET.passband[0]) & (f <= TARGET.passband[1])
    low = np.flatnonzero((f >= 3) & (f <= 5))
    i = low[s21[low].argmin()]
    at4 = s21[f == 4].item()
    pb_ok = s11[pb].max() <= TARGET.pass_s11_max_db and s21[pb].min() >= TARGET.pass_s21_min_db
    cells = meta['reserved_pixels']
    link = meta['link_um']
    link_area = meta.get('copies', 1)*(link[1]-link[0])*(link[3]-link[2])
    row = dict(case=folder.name, cells=cells, percent=100*cells/1640,
               reserved_mm2=cells*.0025, link_metal_mm2=link_area/1e6,
               s21_4GHz_dB=at4, dip_GHz=f[i], dip_dB=s21[i], pass_max_s11_dB=s11[pb].max(),
               pass_min_s21_dB=s21[pb].min(), pass_ok=bool(pb_ok),
               pass_and_4GHz_ok=bool(pb_ok and at4 <= TARGET.stop_s21_max_db))
    return meta, row, f, s11, s21


def compare(out):
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if n in fonts), 'sans-serif')
    colors = ('#087b74', '#ce7907', '#3366ab', '#af3845', '#76359a')
    with plt.rc_context({'font.family': family, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=(14.5, 8.1), layout='constrained')
        grid = fig.add_gridspec(2, 1, height_ratios=(1, 1.42))
        designs = grid[0].subgridspec(1, len(CASES))
        charts = grid[1].subgridspec(1, 2)
        low, wide = fig.add_subplot(charts[0]), fig.add_subplot(charts[1])
        stats = []
        for index, (name, color) in enumerate(zip(CASES, colors)):
            folder = out/name
            m, row, f, s11, s21 = read_case(folder)
            stats.append(row)
            print(name, row, flush=True)
            label = f"{m['columns']} × {m['rows']}"
            if m.get('copies') == 2:
                label = '双支路 2 × ('+label+')'
            ax = fig.add_subplot(designs[index])
            rect = np.loadtxt(folder/'M1_rectangles_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
            tiles = [Rectangle((a, c), b-a, d-c) for a, b, c, d in rect]
            ax.add_collection(PatchCollection(tiles, facecolor='#c58322', edgecolor='none'))
            for via in folder.glob('BV*polygon_mm.csv'):
                xy = np.loadtxt(via, delimiter=',', skiprows=1)[:, 1:]*1000
                ax.add_patch(Polygon(xy, fc='#80234c', ec='none'))
            ax.add_patch(Rectangle((6000, -1025), 2000, 2050, lw=.9, fill=False, ec='#9aaaba'))
            mask = np.zeros((41, 40), np.uint8)
            mask[-m['rows']:, :m['columns']] = 1
            if m.get('copies') == 2:
                mask |= mask[:, ::-1]
            assert mask.sum() == row['cells']
            np.save(folder/'reserved_mask.npy', mask, allow_pickle=False)
            ax.set(xlim=(5810, 8190), ylim=(-1060, 1060), aspect='equal')
            ax.set_title(f"{label}    ·    {row['cells']} 格", color=color, fontweight='bold')
            ax.axis('off')
            ax.text(.5, -.045, f"4 GHz   S21  {row['s21_4GHz_dB']:.2f} dB", transform=ax.transAxes,
                    ha='center', color=color, fontsize=11)
            for axis in (low, wide):
                axis.plot(f, s21, '.-', lw=1.7, ms=3.6, color=color, label=label)
        low.axhline(-20, color='#702933', ls='--', lw=1.1)
        low.axvline(4, color='#555e6c', ls=':', lw=1.2)
        low.set(xlim=(3.5, 4.5), title='4 GHz 附近的传输 · 虚线为 −20 dB')
        wide.axvspan(7.125, 8.4, color='#88bb9d', alpha=.25)
        wide.set(xlim=(.5, 20), title='全频段传输 · 绿色为 7.125–8.4 GHz 通带')
        for axis in (low, wide):
            axis.set(xlabel='频率 (GHz)', ylabel='S21 (dB)')
            axis.grid(alpha=.22)
        fig.suptitle('41 × 40 区域   |   单支路直通线与双支路折线   ·   准静态 PEEC', fontsize=16)
        fig.legend(*wide.get_legend_handles_labels(), loc='outside lower center', ncols=5, frameon=False)
        fig.savefig(out/'comparison.png', dpi=170)
        plt.close(fig)
    with (out/'balance.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    pair_report(out)


def pair_report(out):
    from matplotlib import font_manager, pyplot as plt

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if n in fonts), 'sans-serif')
    with plt.rc_context({'font.family': family, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=(12, 5.9), layout='constrained')
        grid = fig.add_gridspec(2, 2, width_ratios=[1.12, 1])
        notch = fig.add_subplot(grid[:, 0])
        reflection, loss = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
        for name, color in zip(CASES[-2:], ('#af3845', '#76359a')):
            meta, row, f, s11, s21 = read_case(out/name)
            label = f"{row['cells']} 格  ·  两侧各 {meta['columns']} 列 × {meta['rows']} 行"
            for ax, values, start, end in ((notch, s21, 3.7, 4.3), (reflection, s11, 7.125, 8.4),
                                           (loss, s21, 7.125, 8.4)):
                selected = (f >= start) & (f <= end)
                ax.plot(f[selected], values[selected], 'o-', color=color, ms=4, label=label, lw=1.8)
            notch.scatter(4, row['s21_4GHz_dB'], s=70, color=color, edgecolor='white', zorder=4)
        for ax, goal, tag in ((notch, -20, 'S21'), (reflection, -15, 'S11'), (loss, -1.5, 'S21')):
            ax.grid(alpha=.18)
            ax.axhline(goal, ls='--', color='#4a5364', lw=1.2)
            ax.set_ylabel(tag+' (dB)')
            ax.margins(x=.03, y=.12)
        notch.set_title('4 GHz 附近的抑制')
        notch.axvline(4, color='#66728a', ls=':', lw=1)
        notch.set_xlabel('频率 (GHz)')
        fig.legend(*notch.get_legend_handles_labels(), loc='outside lower center', frameon=False, ncols=2)
        reflection.set_title('通带反射与传输')
        loss.set_xlabel('频率 (GHz)')
        for ax in (reflection, loss):
            ax.set_xticks([7.125, 7.4, 7.6, 7.8, 8, 8.2, 8.4],
                          ['7.125', '7.4', '7.6', '7.8', '8.0', '8.2', '8.4'])
        fig.suptitle('双支路折线方案   ·   准静态 PEEC 实算点与指标线', fontsize=15)
        fig.savefig(out/'pair_detail.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=(*CASES, 'all', 'compare'), default='all')
    args = parser.parse_args()
    for case in CASES:
        if args.case in ('all', case):
            if case.startswith('pair_'):
                _, name, drop = case.split('_')
                solve_case(args.output, name, frequencies=FREQ, pair_drop=int(drop))
            else:
                solve_case(args.output, case, frequencies=FREQ)
    if args.case in ('all', 'compare'):
        compare(args.output)
