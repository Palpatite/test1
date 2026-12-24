"""Direct two-port comparison of the archived 41x40 filter and the 4+4 GHz transplant."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from desktop.sparameter_report import export_report
from geometry.backside_via import Stadium, selected_layout
from simulation.branch_trial_41x40 import TARGET
from simulation.hybrid_layout_41x40 import BEST, PAIR, hybrid, load_inputs
from simulation.mom_comparison import write_sweep
from simulation.multi_bv_pngf import MultiBVNetwork, candidate_layout
from simulation.spiral_size_trial_41x40 import db

SOURCE = 'Direct quasi-static PEEC / 50 um pixel body / LC mesh factor 2 / pad centres'
NAMES = ('original', 'wired', 'four_bv', 'two_bv')


def frequencies(archived):
    return np.unique(np.r_[archived, 3.25, 3.5, 3.6, 3.7, np.arange(380, 421, 5)/100,
                            4.3, 4.4, 4.5, 4.75, 5.5, 6.25, 6.5, np.linspace(7.125, 8.4, 9)])


def export(out, name, mask, metal, settings, freq, s):
    if (not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False).max() > 1.000001
            or abs(s[:, 1, 0]-s[:, 0, 1]).max() > 1e-7):
        raise ValueError('Nonfinite, nonpassive or nonreciprocal S parameters')
    folder = out/name
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/'samples.npz', frequencies_ghz=freq, scattering=s, body_mask=mask)
    np.savetxt(folder/'M1_rectangles_mm.csv', np.column_stack((np.full(len(metal), 9), metal/1000)),
               delimiter=',', header='ADS_layer,x_min_mm,x_max_mm,y_min_mm,y_max_mm',
               comments='', fmt=('%d', '%.10f', '%.10f', '%.10f', '%.10f'))
    spec = Stadium(**settings['via_dimensions'])
    for i, centre in enumerate(settings['centres_mm'], 1):
        xy = spec.outline_mm(centre)
        np.savetxt(folder/f'BV_{i}_polygon_mm.csv', np.column_stack((np.full(len(xy), 15), xy)),
                   delimiter=',', header='ADS_layer,x_mm,y_mm', comments='', fmt=('%d', '%.9f', '%.9f'))
    write_sweep(folder, freq, s, 50., 'response', 'pad_center')
    joined = name in ('four_bv', 'two_bv')
    source = SOURCE if joined else SOURCE.replace(' / LC mesh factor 2', '')
    export_report(folder, freq, s, TARGET, source, name, 50.)
    meta = dict(source=source, parent=str(BEST), resonator_source=str(PAIR) if joined else None,
                settings=settings, mask_is_complete_geometry=False, body_pixels=int(mask.sum()),
                active_port_reference_ohm=50, old_contacts_retained=name != 'two_bv',
                use_folded_line=False, use_mirror_solver=False, ads_validated=False)
    (folder/'geometry_info.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(name, '4 GHz S11, S21', db(s[freq == 4, :, 0]).round(4), flush=True)


def controls(out):
    g, old, a, b, f, original = load_inputs()
    freq = frequencies(f)
    all_cells = candidate_layout(g, Stadium(**old['via_dimensions']), old['centres_mm'])
    for name, mask in (('original', a), ('wired', b)):
        layout = selected_layout(all_cells, mask)
        model = MultiBVNetwork(layout, g, old)
        s = np.stack([model.solve(x*1e9) for x in freq])
        if name == 'original':
            error = np.max(abs(s[np.searchsorted(freq, f)]-original))
            print('archived S max absolute difference', error, flush=True)
            db_error = np.max(abs(db(s[np.searchsorted(freq, f)])-db(original)))
            if error > 2e-6 or db_error > 1e-4:
                raise ValueError(f'Baseline mismatch: {error}, {db_error} dB')
            (out/'reference_check.json').write_text(json.dumps(dict(
                samples=len(f), max_error=error, max_error_db=db_error)), encoding='utf-8')
        export(out, name, mask, layout.rectangles_m*1e6, old, freq, s)


def pair_solve(z, remove, ref, xp=np):
    """Factor once. Impose zero current on removed branches for the second physical layout."""
    n = len(z)
    drive = 2*np.sqrt(ref)
    rhs = xp.zeros((n, 2+len(remove)), dtype=complex)
    rhs[0, 0] = rhs[1, 1] = drive
    rhs[xp.asarray(remove), xp.arange(2, rhs.shape[1])] = 1.
    x = solve(z, rhs, assume_a='sym') if xp is np else xp.linalg.solve(z, rhs)
    take = xp.asarray(remove)
    reduced = x[:, :2]-x[:, 2:] @ xp.linalg.solve(x[take, 2:], x[take, :2])
    reduced[take] = 0
    residual = z @ xp.column_stack((x[:, :2], reduced))-rhs[:, [0, 1, 0, 1]]
    residual[take, 2:] = 0
    err = float(xp.max(xp.abs(residual)))/drive
    if not np.isfinite(err) or err > 1e-6:
        raise ValueError(f'Excessive relative residual {err}')
    ports = xp.stack((x[:2, :2], reduced[:2]))
    if xp is not np:
        ports = xp.asnumpy(ports)
    return np.eye(2)-np.sqrt(ref)*ports, err


def cuda_backend():
    """Load the project's optional CuPy runtime only when explicitly selected."""
    import os
    import sys

    dlls = []
    if os.name == 'nt':
        lib = Path(sys.executable).parent/'Lib/site-packages/nvidia'
        if (lib/'cuda_runtime').is_dir():
            os.environ.setdefault('CUDA_PATH', str(lib/'cuda_runtime'))
            bins = [str(p) for p in lib.glob('*/bin')]
            dlls = [os.add_dll_directory(p) for p in bins]
            # NVRTC dynamically loads its companion DLL via this process's PATH.
            os.environ['PATH'] = os.pathsep.join([*bins, os.environ.get('PATH', '')])
    import cupy
    return cupy, dlls


def simulate(out, cases, remove, wired, freq, model, gpu):
    xp, handles = cuda_backend() if gpu else (np, [])
    ref = model.geometry['feed']['reference_impedance_ohm']
    results = {}
    residuals = {}
    # Key frequencies first, then finish the common set. Never interpolate S.
    sequence = dict.fromkeys([4., 6.625, 7.125, 8.4, 8.9, 3.8, 4.2, 5., 6., *freq])
    for f in sequence:
        z = xp.asarray(model.impedance(f*1e9))
        pair, err = pair_solve(z, remove, ref, xp)
        del z
        results[f] = pair
        residuals[f] = err
        print(f'{len(results)}/{len(freq)}  {f:g} GHz', db(pair[:, 1, 0]).round(3),
              f'residual {err:.2e}', flush=True)
        np.savez(out/'partial.npz', frequencies_ghz=list(results), scattering=list(results.values()),
                 residuals=list(residuals.values()))
    s = np.stack([results[f] for f in freq])
    (out/'solver_check.json').write_text(json.dumps(dict(
        solver='CuPy complex128' if gpu else 'SciPy complex128', residuals=residuals,
        removed_unknowns=remove.tolist()), indent=2), encoding='utf-8')
    for i, name in enumerate(('four_bv', 'two_bv')):
        layout, metal, settings = cases[name]
        export(out, name, wired, metal, settings, freq, s[:, i])
    (out/'partial.npz').unlink()


def draw_layout(ax, folder, title):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle
    rect = np.loadtxt(folder/'M1_rectangles_mm.csv', delimiter=',', skiprows=1)[:, 1:]*1000
    ax.add_patch(Rectangle((6000, -1025), 2000, 2050, fc='#f5f8fa', ec='#8a9daf', lw=.8))
    if folder.name != 'original':
        for x in (6000, 7650):
            ax.add_patch(Rectangle((x, 375), 350, 650, fc='#d9eef8', ec='#408bae', lw=.8))
    extra = folder.name in ('four_bv', 'two_bv')
    tiles = [Rectangle((a, c), b-a, d-c) for a, b, c, d in rect]
    fine = ((rect[:, 2] >= 375-1e-6) &
            ((rect[:, 1] <= 6350+1e-6) | (rect[:, 0] >= 7650-1e-6)))
    colors = np.where(fine & extra, '#ad4210', '#e4a128')
    ax.add_collection(PatchCollection(tiles, facecolor=colors, edgecolor='none', zorder=2))
    for x in np.arange(6000, 8001, 50):
        ax.plot([x, x], [-1025, 1025], color='#7f94a5', lw=.32, alpha=.55, zorder=3)
    for y in np.arange(-1025, 1026, 50):
        ax.plot([6000, 8000], [y, y], color='#7f94a5', lw=.32, alpha=.55, zorder=3)
    for path in folder.glob('BV_*_polygon_mm.csv'):
        xy = np.loadtxt(path, delimiter=',', skiprows=1)[:, 1:]*1000
        ax.add_patch(Polygon(xy, fc='#64145e', ec='white', lw=.55, zorder=4))
    for x in (5900, 8100):
        ax.scatter(x, 0, s=14, color='#113967', zorder=5)
    ax.set(xlim=(5810, 8190), ylim=(-1050, 1050), aspect='equal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')


def compare(out):
    import csv
    from matplotlib import font_manager, pyplot as plt

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if n in fonts), 'sans-serif')
    labels = ('原版 · 2 BV', '腾空与接线 · 2 BV', '保留原孔并加支路 · 4 BV', '仅保留支路孔 · 2 BV')
    colors = ('#46576e', '#b48418', '#b32e45', '#007e7e')
    with plt.rc_context({'font.family': family, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=(14, 10.3), layout='constrained')
        grid = fig.add_gridspec(3, 1, height_ratios=(1.12, 1, 1))
        top = grid[0].subgridspec(1, 4)
        charts = grid[1:].subgridspec(2, 2)
        wide, low, pb21, pb11 = [fig.add_subplot(charts[i, j]) for i, j in np.ndindex((2, 2))]
        rows, values = [], []
        for index, (name, label, color) in enumerate(zip(NAMES, labels, colors)):
            folder = out/name
            ax = fig.add_subplot(top[index])
            draw_layout(ax, folder, label)
            ax.title.set_color(color)
            detail, large = plt.subplots(figsize=(9, 8.5), layout='constrained')
            draw_layout(large, folder, label+'   ·   41 行 × 40 列')
            detail.supxlabel('金色为像素 M1，深橙为谐振支路，紫色为 BV，蓝点为两端口')
            detail.savefig(folder/'layout.png', dpi=230)
            plt.close(detail)
            with np.load(folder/'samples.npz') as data:
                f = data['frequencies_ghz']
                s11, s21 = db(data['scattering'][:, :, 0]).T
            if index:
                np.testing.assert_array_equal(f, freq)
            freq = f
            values.extend((s11, s21))
            pb = (f >= 7.125) & (f <= 8.4)
            window = (f >= 3.5) & (f <= 4.5)
            i = np.flatnonzero(window)[s21[window].argmin()]
            interior = i > np.flatnonzero(window)[0] and i < np.flatnonzero(window)[-1]
            row = dict(case=name, s21_4GHz_dB=s21[f == 4].item(),
                       local_dip_GHz=f[i] if interior else '', dip_dB=s21[i] if interior else '',
                       low_max_s21_dB=s21[f <= 6.625].max(), high_max_s21_dB=s21[f >= 8.9].max(),
                       pass_max_s11_dB=s11[pb].max(), pass_min_s21_dB=s21[pb].min())
            print(row, flush=True)
            rows.append(row)
            for axis, y, keep in ((wide, s21, f > 0), (low, s21, (f >= 3) & (f <= 6.625)),
                                  (pb21, s21, pb), (pb11, s11, pb)):
                axis.plot(f[keep], y[keep], ls='--' if index == 1 else '-', marker='.',
                          lw=1.8, ms=5, color=color, label=label)
        for ax, limit, tag, title in (
            (wide, -20, 'S21', '0.5–20 GHz 传输'),
            (low, -20, 'S21', '低侧阻带 · 4 GHz 附近'),
            (pb21, -1.5, 'S21', '通带传输'),
            (pb11, -15, 'S11', '通带反射')):
            ax.set(title=title, ylabel=tag+' (dB)', xlabel='频率 (GHz)')
            ax.grid(alpha=.2)
            ax.margins(x=.02, y=.10)
            if ax is wide:
                ax.axvspan(7.125, 8.4, color='#c6e3d8', alpha=.6)
                for start, end in TARGET.stopbands:
                    ax.hlines(limit, start, end, color='#575961', ls=':', lw=1.4)
            else:
                ax.axhline(limit, color='#575961', lw=1.4, ls=':')
            if ax is low:
                ax.axvline(4, color='#697a8d', ls=':', lw=1)
            if ax in (pb21, pb11):
                ax.set_xticks([7.125, 7.4, 7.6, 7.8, 8, 8.2, 8.4],
                              ['7.125', '7.4', '7.6', '7.8', '8.0', '8.2', '8.4'])
        fig.suptitle('双 4 GHz 支路接入历史带通版图   ·   准静态 PEEC 直接求解', fontsize=16)
        fig.legend(*wide.get_legend_handles_labels(), loc='outside lower center', ncols=4, frameon=False)
        fig.savefig(out/'comparison.png', dpi=175)
        plt.close(fig)
    with (out/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = ['frequency_GHz']+[f'{n}_{s}_dB' for n in NAMES for s in ('S11', 'S21')]
    np.savetxt(out/'comparison.csv', np.column_stack((freq, *values)), delimiter=',',
               header=','.join(header), comments='', fmt='%.10g')


def main(out, gpu):
    g, old, _, wired, f, _ = load_inputs()
    cases, remove = hybrid(g, old, wired)
    out.mkdir(parents=True, exist_ok=False)
    controls(out)
    layout, _, settings = cases['four_bv']
    model = MultiBVNetwork(layout, g, settings)
    simulate(out, cases, remove, wired, frequencies(f), model, gpu)
    compare(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    if args.compare:
        compare(args.output)
    else:
        main(args.output, args.gpu)
