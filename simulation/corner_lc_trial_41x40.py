"""Solve the isolated single-port LC module in its exact upper-left grid slot."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from geometry.corner_lc_41x40 import MODULES, place
from geometry.pixel_design import ROOT, load_geometry
from geometry.stacked_lc_41x40 import mesh
from simulation.branch_trial_41x40 import TABLE
from simulation.compact_idc_trial_41x40 import oneport
from simulation.multi_bv_pngf import MultiBVNetwork
from simulation.spiral_size_trial_41x40 import resonances


def draw(folder, info, metal, outline):
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if n in fonts), 'sans-serif')
    cols, rows = info['columns'], info['rows']
    xa, xb, ya, yb = info['slot_um']
    a, b, y = info['input_edge_um']
    x = (a+b)/2
    with plt.rc_context({'font.family': family}):
        fig, (full, zoom) = plt.subplots(1, 2, figsize=(11.4, 6.8), layout='constrained',
                                        gridspec_kw={'width_ratios': [1.25, 1]})
        for ax in (full, zoom):
            ax.set_aspect('equal')
            ax.add_patch(Rectangle((xa, ya), xb-xa, yb-ya, facecolor='#e6f1fd',
                                   edgecolor='#1973b0', lw=1.2, ls='--', zorder=0))
            for v in np.arange(6000, 8001, 50):
                ax.plot([v, v], [-1025, 1025], color='#b8c6d3', lw=.42, zorder=1)
            for v in np.arange(-1025, 1026, 50):
                ax.plot([6000, 8000], [v, v], color='#b8c6d3', lw=.42, zorder=1)
            tiles = [Rectangle((x0, y0), x1-x0, y1-y0) for x0, x1, y0, y1 in metal*1000]
            ax.add_collection(PatchCollection(tiles, facecolor='#cf821b', edgecolor='none', zorder=2))
            ax.add_patch(Polygon(outline*1000, facecolor='#853664', edgecolor='none', zorder=3))
            ax.scatter(x, y, s=21, c='#0069ac', zorder=4)
        full.set(xlim=(5998, 8002), ylim=(-1027, 1027), xlabel='列（从左往右）', ylabel='行（从上往下）')
        full.set_xticks([6025, 6475, 6975, 7475, 7975], [1, 10, 20, 30, 40])
        full.set_yticks([1000, 550, 50, -450, -1000], [1, 10, 20, 30, 41])
        full.set_title(f"左上角预留 {cols} 列 × {rows} 行，余下 {1640-cols*rows} 格")
        full.annotate('接入点', (x, y), xytext=(x+180, y-170), color='#0069ac',
                      arrowprops=dict(arrowstyle='->', color='#0069ac'))
        zoom.set(xlim=(xa-20, xb+20), ylim=(ya-32, yb+14), xlabel='x (μm)', ylabel='y (μm)')
        zoom.set_title('支路放大图')
        zoom.ticklabel_format(useOffset=False, style='plain')
        zoom.set_xticks(np.linspace(xa, xb, 3))
        fig.suptitle(f"单层 M1 接地谐振支路  ·  {cols*rows} 格  ·  最小净距 3 μm", fontsize=15)
        fig.supxlabel('金色为 M1，紫色为 BV，蓝点为连接主路的唯一接入点', fontsize=10)
        fig.savefig(folder/'layout.png', dpi=190)
        plt.close(fig)


def save_reservation(folder, info, metal, outline):
    rows, cols = info['rows'], info['columns']
    # Store in project coordinates: array row zero is the bottom physical row.
    reserved = np.zeros((41, 40), dtype=np.uint8)
    reserved[-rows:, :cols] = 1
    np.save(folder/'reserved_mask.npy', reserved, allow_pickle=False)
    draw(folder, info, metal, outline)


def run(folder, name, fine):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    shape, parts, shifted, info = place(g, settings, name)
    layout = mesh(g, shifted, shape, isolated=True, fine=fine, parts=parts)
    folder.mkdir(parents=True, exist_ok=False)
    metal = np.vstack(list(parts.values()))/1000
    np.savetxt(folder/'M1_rectangles_mm.csv', np.column_stack((np.full(len(metal), 9), metal)),
               delimiter=',', header='ADS_layer,x_min_mm,x_max_mm,y_min_mm,y_max_mm',
               comments='', fmt=('%d', '%.9f', '%.9f', '%.9f', '%.9f'))
    print(name, info, len(layout.ends), flush=True)
    network = MultiBVNetwork(layout, g, shifted)
    outline = network.spec.outline_mm(network.centres[0])
    np.savetxt(folder/'BV_polygon_mm.csv', np.column_stack((np.full(len(outline), 15), outline)),
               delimiter=',', header='ADS_layer,x_mm,y_mm', comments='', fmt=('%d', '%.9f', '%.9f'))
    freq = np.unique(np.r_[3.4, 3.6, 3.7, 3.8, 3.9, 3.95, 4., 4.05, 4.1, 4.2, 4.3, 4.4, 4.6])
    z = oneport(network, freq)
    info.update(name=name, parameters=asdict(shape), bv_centre_mm=network.centres[0],
                model='isolated one-port PEEC', fine=fine, resonance=resonances(freq, z),
                z4_ohm=[float(z[freq == 4][0].real), float(z[freq == 4][0].imag)])
    np.savetxt(folder/'impedance.csv', np.column_stack((freq, z.real, z.imag, abs(z))),
               header='frequency_GHz,R_ohm,X_ohm,abs_Z_ohm', delimiter=',', comments='')
    (folder/'summary.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    save_reservation(folder, info, metal, outline)
    print(name, info['resonance'], info['z4_ohm'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=MODULES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fine', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run(args.output, args.case, args.fine)
