"""Screen lower-parasitic IDCs, then solve the branch and complete 41x40 layout."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.backside_via import Stadium
from geometry.compact_idc_41x40 import capacitor, coil_mask, trial_layout
from geometry.pixel_design import ROOT, load_geometry
from simulation.branch_trial_41x40 import TABLE, TARGET
from simulation.mom_comparison import write_sweep
from simulation.mom_device import potential
from simulation.multi_bv_pngf import MultiBVNetwork
from simulation.spiral_size_trial_41x40 import db, resonances
from desktop.sparameter_report import export_report


SOURCE = '41×40 compact IDC / direct quasi-static PEEC / finite-conductivity BV'
SHAPES = ((8, 2), (7, 3), (8, 3))


def capacitances(electrodes, substrate):
    rect = np.vstack(electrodes)*1e-3
    basis = np.eye(2)[np.repeat(np.arange(2), [len(e) for e in electrodes])]
    p = potential(rect, substrate['thickness']*1e-3, substrate['relative_permittivity'], 0.).real
    maxwell = basis.T @ solve(p, basis, assume_a='pos')
    return np.r_[-maxwell[0, 1], maxwell.sum(axis=1)]*1e12


def oneport(network, freq):
    """Drive port 1 only, with port 2 omitted, and subtract its reference resistor."""
    z = []
    for f in freq:
        a = network.impedance(f*1e9)
        cross = a[0, 2:]
        z.append(a[0, 0]-network.geometry['feed']['reference_impedance_ohm']
                 - cross @ solve(a[2:, 2:], cross, assume_a='sym'))
    z = np.asarray(z)
    if not np.isfinite(z).all() or z.real.min() < -1e-7:
        raise ValueError('Isolated branch failed its finite/passive impedance check')
    return z


def make_network(g, settings, case, fine, isolated):
    via = Stadium(**settings['via_dimensions'])
    point, = settings['centres_mm']
    outer, turns, n, w, gap, length = case
    electrodes, rail, box = capacitor(g, outer, n, w, gap, length, fine)
    layout = trial_layout(g, coil_mask(outer, turns), via.contact_mm(point), electrodes, rail,
                          isolated=isolated, fine=fine)
    edges = layout.ends
    graph = coo_matrix((np.ones(len(edges)), edges.T),
                       shape=(len(layout.rectangles_m),)*2).tocsr()
    count, groups = connected_components(graph, directed=False)
    ground = ((layout.rectangles_m[:, 0]*1e3 < point[0]) &
              (point[0] < layout.rectangles_m[:, 1]*1e3) &
              (layout.rectangles_m[:, 2]*1e3 < point[1]) &
              (point[1] < layout.rectangles_m[:, 3]*1e3))
    # The via centre can lie on an internal panel edge in the refined mesh.
    if not ground.any():
        rect = layout.rectangles_m*1e3
        ground = ((rect[:, 0]-1e-10 <= point[0]) & (point[0] <= rect[:, 1]+1e-10) &
                  (rect[:, 2]-1e-10 <= point[1]) & (point[1] <= rect[:, 3]+1e-10))
    signal = set(groups[np.concatenate(layout.port_nodes)])
    if count != 2 or len(signal) != 1 or signal & set(groups[ground]):
        raise ValueError(f'Expected a through signal and a DC-isolated BV component: {case}')
    return MultiBVNetwork(layout, g, settings), box


def geometry_params(case):
    outer, turns, n, w, gap, length = case
    return dict(outer_um=(2*outer+1)*50, turns=turns, fingers=n, finger_width_um=w,
                gap_um=gap, overlap_um=length)


def screen(g):
    # Coil-only 4 GHz reactances (ohms) from the preceding fixed-gap trial.
    coil_x = dict(zip(SHAPES, (190.37, 262.21, 790.49)))
    caps = {}
    for dims in product((4, 6, 8), ((10, 5), (15, 10), (25, 50)),
                        (40, 65, 100, 150, 220, 320, 480)):
        n, (w, gap), length = dims
        es, _, _ = capacitor(g, 8, n, w, gap, length)
        caps[n, w, gap, length] = capacitances(es, g['substrate'])
    options = []
    for shape, x in coil_x.items():
        target = 1e12/(2*np.pi*4e9*x)
        rank = sorted(caps, key=lambda p: abs(np.log(caps[p][:2].sum()/target)))
        narrow = [p for p in rank if p[2] < 50]
        wide = [p for p in rank if p[2] == 50]
        for p in dict.fromkeys((*narrow[:5], *wide[:2])):
            options.append((*shape, *p))
    return caps, options


def export_layout(out, network, box, title):
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import Polygon, Rectangle
    from geometry.mom_layout import pad_port_points_mm

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if f in available), 'sans-serif')
    g = network.geometry
    spec = network.spec
    centre, = network.centres
    rects = network.layout.rectangles_m*1e3
    with plt.rc_context({'font.family': family}):
        fig, (full, zoom) = plt.subplots(1, 2, figsize=(11.3, 6.2),
                                         gridspec_kw={'width_ratios': [1.4, 1]}, layout='constrained')
        r = g['optimization_region']
        for ax in (full, zoom):
            tiles = [Rectangle((x0, y0), x1-x0, y1-y0) for x0, x1, y0, y1 in rects]
            ax.add_collection(PatchCollection(tiles, facecolor='#eaac35', edgecolor='none'))
            lines = [[(x, r['y_min']), (x, r['y_max'])] for x in np.linspace(r['x_min'], r['x_max'], 41)]
            lines.extend([[(r['x_min'], y), (r['x_max'], y)] for y in np.linspace(r['y_min'], r['y_max'], 42)])
            ax.add_collection(LineCollection(lines, colors='#718096', lw=.35, alpha=.44, zorder=0))
            ax.set(aspect='equal', xlabel='x (mm)', ylabel='y (mm)')
        full.add_patch(Polygon(spec.outline_mm(centre), fc='#b14c79', ec='#913661', lw=.8))
        for i, (x, y) in enumerate(pad_port_points_mm(g), 1):
            full.plot(x, y, 'o', color='#1768a5', ms=4)
            full.text(x, y+.045, f'P{i}', color='#1768a5', ha='center')
        full.set(xlim=(5.83, 8.17), ylim=(-1.04, 1.04), title='完整版图')
        x0, x1, y0, y1 = box
        zoom.set(xlim=(x0-.05, x1+.05), ylim=(y0-.03, y1+.03), title='叉指电容局部')
        fig.suptitle(title)
        fig.savefig(out/'layout.png', dpi=180)
        plt.close(fig)
    with (out/'M1_rectangles_mm.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(('ADS_layer', 'x_min_mm', 'x_max_mm', 'y_min_mm', 'y_max_mm'))
        writer.writerows((9, *[f'{v:.9f}' for v in row]) for row in rects)
    with (out/'BV_polygon_mm.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(('ADS_layer', 'x_mm', 'y_mm'))
        writer.writerows((15, x, y) for x, y in spec.outline_mm(centre))


def run(out, *, tune=False):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    out.mkdir(parents=True, exist_ok=False)
    caps, options = screen(g) if not tune else ({}, [
        (*family, length)
        for family, lengths in (
            ((5, 2, 24, 10, 5), (350, 410)),
            ((5, 2, 32, 10, 5), (245, 330)),
            ((5, 2, 16, 10, 5), (500, 650)),
            ((5, 2, 24, 10, 2), (250, 370)),
            ((5, 2, 20, 8, 2), (310, 460)),
            ((6, 2, 16, 10, 5), (400, 455)),
        ) for length in lengths])
    f = np.r_[np.arange(325, 476, 10)/100, 4.]
    f.sort()
    trials = {}

    def try_geometry(case):
        if case in trials:
            return trials[case]
        net, _ = make_network(g, settings, case, 1, True)
        z = oneport(net, f)
        crossing = [r for r in resonances(f, z)['series_crossings'] if r['resistance_ohm'] < 25]
        near = min(crossing, key=lambda r: abs(r['frequency_ghz']-4), default=None)
        value = complex(z[np.flatnonzero(f == 4)[0]])
        data = dict(parameters=geometry_params(case), nearest_crossing=near, z_at_4ghz=[value.real, value.imag],
                    impedance_ohm=np.column_stack((z.real, z.imag)).tolist())
        trials[case] = data
        print(case, [round(value.real, 2), round(value.imag, 2)], near, flush=True)
        return data

    for case in options:
        try_geometry(case)
    # When two overlap lengths bracket 4 GHz at low resistance, refine in layout units.
    for family in sorted({case[:-1] for case in options}):
        matches = sorted((case for case in trials if case[:-1] == family), key=lambda p: p[-1])
        for a, b in zip(matches, matches[1:]):
            ra, xa = trials[a]['z_at_4ghz']
            rb, xb = trials[b]['z_at_4ghz']
            if xa*xb < 0 and max(ra, rb) < 25:
                length = round(a[-1]-xa*(b[-1]-a[-1])/(xb-xa))
                try_geometry((*family, length))

    def score(case):
        value = trials[case]['nearest_crossing']
        if value and abs(value['frequency_ghz']-4) <= .05:
            return (0., value['resistance_ohm'])
        return (abs(value['frequency_ghz']-4), value['resistance_ohm']) if value else (
            np.inf, np.hypot(*trials[case]['z_at_4ghz']))

    selected = sorted(trials, key=score)[:3]
    report = dict(source=SOURCE, reference_bv=settings, screening_frequencies_ghz=f.tolist(),
                  electrostatic=[dict(fingers=n, width_um=w, gap_um=gap, overlap_um=length,
                                      capacitance_pf=c.tolist()) for (n, w, gap, length), c in caps.items()],
                  capacitance_columns=['mutual', 'coil_side_to_ground', 'signal_side_to_ground'],
                  branch_screening=list(trials.values()), selected=[])
    finalize(out, g, settings, selected, report, check_mesh=tune)


def finalize(out, g, settings, selected, report, *, check_mesh=False):
    freq = np.array(sorted(set((*TARGET.sample_plan((.5, *range(1, 21))),
                                *np.arange(320, 481, 5)/100, *np.arange(380, 421, 1)/100))))
    curves = []
    for i, case in enumerate(selected, 1):
        net, box = make_network(g, settings, case, 1, False)
        iso, _ = make_network(g, settings, case, 1, True)
        scattering = np.stack([net.solve(f*1e9) for f in freq])
        z = oneport(iso, freq)
        if (not np.isfinite(scattering).all() or np.linalg.svd(scattering, compute_uv=False).max() > 1+1e-7
                or abs(scattering[:, 0, 1]-scattering[:, 1, 0]).max() > 1e-8):
            raise ValueError('Complete layout failed reciprocity or passivity checks')
        dir_ = out/f'candidate_{i}'
        dir_.mkdir()
        p = geometry_params(case)
        title = f"{p['outer_um']} μm 螺旋 · {p['turns']} 匝 · {p['fingers']} 齿 · {p['gap_um']} μm 齿间净距"
        export_layout(dir_, net, box, title)
        export_report(dir_, freq, scattering, TARGET, SOURCE, f'Candidate {i}', g['feed']['reference_impedance_ohm'])
        write_sweep(dir_, freq, scattering, g['feed']['reference_impedance_ohm'], 'response', 'pad_center')
        es, _, _ = capacitor(g, case[0], *case[2:])
        metadata = dict(parameters=p, static_capacitance_pf=capacitances(es, g['substrate']).tolist(),
                        branch=resonances(freq, z))
        window = np.flatnonzero((freq >= 3.8) & (freq <= 4.2))
        j = window[np.argmin(db(scattering[window, 1, 0]))]
        metadata.update(near_4ghz_weakest_transmission=dict(frequency_ghz=float(freq[j]),
                        s21_db=float(db(scattering[j, 1, 0]))),
                        s21_at_4ghz_db=float(db(scattering[freq == 4, 1, 0])[0]))
        report['selected'].append(metadata)
        curves.append((scattering, z))
        np.savez_compressed(dir_/'samples.npz', frequencies_ghz=freq, scattering=scattering,
                            branch_impedance_ohm=z)
        print('Complete layout:', p, metadata['near_4ghz_weakest_transmission'], flush=True)
    report['frequencies_ghz'] = freq.tolist()
    if check_mesh:
        report['mesh_check'] = mesh_check(out, g, settings, selected[0])
    (out/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    plot_comparison(out, freq, report['selected'], curves)


def mesh_check(out, g, settings, case, name='mesh_check'):
    """Refine the coil and resolve both halves of each finger across the slots."""
    dir_ = out/name
    dir_.mkdir()
    frequency = np.array(sorted(set((*TARGET.sample_plan((.5, *range(1, 21))),
                                    *np.arange(345, 456, 5)/100, *np.arange(380, 421, 2)/100))))
    iso, _ = make_network(g, settings, case, 2, True)
    z = oneport(iso, frequency)
    full, _ = make_network(g, settings, case, 2, False)
    s = np.stack([full.solve(f*1e9) for f in frequency])
    if (not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False).max() > 1+1e-7
            or abs(s[:, 0, 1]-s[:, 1, 0]).max() > 1e-8):
        raise ValueError('Refined mesh failed reciprocity or passivity checks')
    np.savez_compressed(dir_/'samples.npz', frequencies_ghz=frequency, scattering=s, branch_impedance_ohm=z)
    export_report(dir_, frequency, s, TARGET, SOURCE+' / 2×2 pixel refinement',
                  'Mesh check', g['feed']['reference_impedance_ohm'])
    write_sweep(dir_, frequency, s, g['feed']['reference_impedance_ohm'], 'response', 'pad_center')
    local = np.flatnonzero((frequency >= 3.8) & (frequency <= 4.2))
    low = local[np.argmin(db(s[local, 1, 0]))]
    pb = (frequency >= TARGET.passband[0]) & (frequency <= TARGET.passband[1])
    info = dict(branch=resonances(frequency, z), local_min_ghz=float(frequency[low]),
                local_min_s21_db=float(db(s[low, 1, 0])), s21_at_4ghz_db=float(db(s[frequency == 4, 1, 0])[0]),
                passband_min_s21_db=float(db(s[pb, 1, 0]).min()),
                passband_max_s11_db=float(db(s[pb, 0, 0]).max()))
    print('Refined mesh:', info, flush=True)
    return info


def plot_comparison(out, freq, variants, curves):
    from matplotlib import font_manager, pyplot as plt
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if f in available), 'sans-serif')
    with plt.rc_context({'font.family': family}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        for item, (s, z) in zip(variants, curves):
            p = item['parameters']
            name = f"{p['outer_um']} μm 螺旋 · {p['fingers']} 齿 · 净距 {p['gap_um']} μm · 重叠 {p['overlap_um']} μm"
            for ax, y in zip(axes.flat, (db(s[:, 1, 0]), db(s[:, 1, 0]), db(s[:, 0, 0]), z.imag)):
                ax.plot(freq, y, '.-', lw=1.2, ms=2.8, label=name)
        local_z = [v[1].imag[(freq >= 3.5) & (freq <= 4.5)] for v in curves]
        local_s21 = [db(v[0][(freq >= 3.5) & (freq <= 4.5), 1, 0]) for v in curves]
        check = out/'mesh_check_transverse'/'samples.npz'
        if not check.is_file():
            check = out/'mesh_check'/'samples.npz'
        if check.is_file():
            with np.load(check, allow_pickle=False) as data:
                f, s, z = (data[key] for key in ('frequencies_ghz', 'scattering', 'branch_impedance_ohm'))
            for ax, y in zip(axes.flat, (db(s[:, 1, 0]), db(s[:, 1, 0]), db(s[:, 0, 0]), z.imag)):
                ax.plot(f, y, 'x--', lw=1.1, ms=3.8, color='#243044', label='候选一 · 细化网格')
            local_z.append(z.imag[(f >= 3.5) & (f <= 4.5)])
            local_s21.append(db(s[(f >= 3.5) & (f <= 4.5), 1, 0]))
        for ax, title, span, unit in zip(axes.flat, ('全频段传输', '4 GHz 附近传输', '输入反射', '独立接地支路电抗'),
                                        ((.5, 20), (3.5, 4.5), (.5, 20), (3.5, 4.5)),
                                        ('S21 (dB)', 'S21 (dB)', 'S11 (dB)', '电抗 (Ω)')):
            ax.set(title=title, xlim=span, ylabel=unit, xlabel='频率 (GHz)')
            ax.axvline(4, color='#546074', ls=':', lw=.9)
            ax.grid(alpha=.22)
        local = np.concatenate(local_z)
        for ax in axes[:, 0]:
            ax.axvspan(*TARGET.passband, color='#b1ddc6', alpha=.25)
        transmission = np.concatenate(local_s21)
        axes[0, 1].set_ylim(transmission.min()-.6, min(0., transmission.max()+.6))
        axes[1, 1].set_ylim(min(local.min()*1.1, -5), max(local.max()*1.1, 5))
        axes[1, 1].axhline(0, color='#546074', ls='--', lw=.9)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center',
                   ncols=2, fontsize=8, frameon=False)
        fig.suptitle('41 × 40 像素 · 紧凑叉指电容 · 直接准静态 PEEC 实算')
        fig.savefig(out/'comparison.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tune', action='store_true', help='Tune overlap on the shorter coils and check the mesh')
    args = parser.parse_args()
    run(args.output, tune=args.tune)
