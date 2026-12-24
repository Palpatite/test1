"""Sweep all-pixel spiral/IDC shunts on a continuous 41x40 through line."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from geometry.grounded_lc_41x40 import spiral_shunt, through_control, validate_through_shunt
from geometry.pixel_design import ROOT, load_geometry
from simulation.branch_trial_41x40 import SOURCE, TABLE, TARGET, evaluate, export_case
from simulation.grounded_lc_trial_41x40 import dip_metrics
from simulation.positioned_bv_model import PositionedBVModel


def nearby_dips(freq, db):
    return [dict(frequency_ghz=float(freq[i]), s21_db=float(db[i])) for i in range(1, len(freq)-1)
            if db[i] < min(db[i-1], db[i+1])]


def plot_comparison(out, freq, cases, samples):
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Patch

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if name in available), 'sans-serif')
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), layout='constrained')
    freq = np.asarray(freq)
    s21 = 20*np.log10(np.maximum(abs(samples[:, :, 1, 0]), 1e-15))
    s11 = 20*np.log10(np.maximum(abs(samples[:, :, 0, 0]), 1e-15))
    labels = ['无支路对照', *(f"螺旋匝距 {c['parameters']['turn_gap_um']} µm" for c in cases[1:])]
    diagnostic, passband = '#c0d7ee', '#b1ddc6'
    panels = (
        ('全频段 S21 传输', (.5, 20), 'S21 (dB)', s21),
        ('3–5 GHz 附近 S21 放大', (2.7, 5.3), 'S21 (dB)', s21),
        ('全频段 S11 输入反射', (.5, 20), 'S11 (dB)', s11),
        ('3–5 GHz 附近相对无支路的 S21 变化', (2.7, 5.3), '相对对照的 ΔS21 (dB)', s21-s21[0]),
    )
    for ax, (title, span, ylabel, values) in zip(axes.flat, panels):
        for label, db, color, marker in zip(labels, values, ('#334155', '#1261a0', '#ca5614', '#00836f'),
                                            ('o', 's', '^', 'D')):
            ax.plot(freq, db, marker=marker, lw=1.45, ms=2.9, color=color, label=label)
        ax.axvspan(3, 5, color=diagnostic, alpha=.35)
        ax.axvspan(7.125, 8.4, color=passband, alpha=.33)
        ax.set_title(title, fontfamily=family)
        ax.set(xlim=span, xlabel='频率 (GHz)', ylabel=ylabel)
        ax.xaxis.label.set_fontfamily(family)
        ax.yaxis.label.set_fontfamily(family)
        if span[0] == 2.7:
            local = values[:, (freq >= span[0]) & (freq <= span[1])]
            ax.set_ylim(min(float(local.min())-.35, -1.), max(float(local.max())+.25, .25))
        ax.grid(alpha=.2)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.extend([Patch(facecolor=diagnostic, alpha=.35, label='3–5 GHz 零点搜索范围'),
                    Patch(facecolor=passband, alpha=.33, label='7.125–8.4 GHz 目标通带')])
    fig.legend(handles=handles, loc='outside lower center', ncols=3,
               prop=dict(family=family, size=9), frameon=False)
    cap = cases[1]['parameters']
    fig.suptitle('41 × 40 像素版图 · 螺旋 LC 接地支路对比\n'
                 f"叉指电容 {cap['fingers']} 齿 · 指条重叠 {cap['finger_overlap_um']} µm · "
                 f"电容间隙 {cap['capacitor_gap_um']} µm · PNGF 实算频点", fontsize=13, fontfamily=family)
    fig.savefig(out/'comparison.png', dpi=180)
    plt.close(fig)


def export_gap_comparison(out, indices, cases, masks, freq, samples, model, g):
    out.mkdir(exist_ok=True)
    names = ['control', 'gap_1_cell', 'gap_2_cells', 'gap_3_cells']
    for name, i in zip(names, indices):
        export_case(out/name, cases[i]['name'], masks[i], freq, samples[i], model, g)
    plot_comparison(out, freq, [cases[i] for i in indices], samples[indices])


def run(out):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    model = PositionedBVModel(json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings'])
    contacts, = model.topology(g).contact_groups
    control = through_control()
    drafts = [(control, {})]
    for gap, (fingers, capacitor_gap), right_bus in product((1, 2, 3), ((8, 1), (12, 1), (15, 1), (9, 2)), (31, 35)):
        drafts.append(spiral_shunt(control, gap, fingers, capacitor_gap, right_bus))
    freq = tuple(sorted(set((*TARGET.sample_plan((.5, *range(1, 21), *TARGET.probes[0])),
                             *(round(v, 2) for v in np.arange(2.6, 5.401, .1))))))
    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        results = []
        for index, (mask, _) in enumerate(drafts):
            validate_through_shunt(mask, contacts)
            response = evaluate(store, tables, mask)
            if not np.allclose(response, response.swapaxes(-1, -2), atol=1e-8, rtol=0):
                raise ValueError('Reciprocity check failed')
            results.append(response)
            if index % 8 == 0:
                print(f'{index+1} / {len(drafts)} layouts', flush=True)
    samples = np.stack(results)
    f = np.array(freq)
    band = (3 <= f) & (f <= 5)
    passband = (7.125 <= f) & (f <= 8.4)
    s21 = 20*np.log10(np.maximum(abs(samples[:, :, 1, 0]), 1e-15))
    s11 = 20*np.log10(np.maximum(abs(samples[:, :, 0, 0]), 1e-15))
    cases = []
    for i, (_, params) in enumerate(drafts):
        dips = nearby_dips(f, s21[i])
        name = 'Control' if not params else (f"{params['turn_gap_um']} um coil gap, "
               f"{params['fingers']} fingers, {params['finger_overlap_um']} um overlap")
        cases.append(dict(name=name, parameters=params, dip_3to5=dip_metrics(freq, samples[i]),
                          lowest_3to5_db=float(s21[i, band].min()), highest_3to5_db=float(s21[i, band].max()),
                          worst_pass_s21_db=float(s21[i, passband].min()),
                          worst_pass_s11_db=float(s11[i, passband].max()),
                          nearby_dips=dips))
    # Keep C geometry identical across the displayed one/two/three-gap comparison.
    notch_cases = [i for i in range(1, len(cases)) if cases[i]['dip_3to5'] and cases[i]['dip_3to5']['depth_db'] > 0]
    winner = (min(notch_cases, key=lambda i: cases[i]['dip_3to5']['s21_db']) if notch_cases
              else min(range(1, len(cases)), key=lambda i: cases[i]['lowest_3to5_db']))
    keys = ('fingers', 'capacitor_gap_um', 'finger_overlap_um')
    peers = [i for i in range(1, len(cases)) if all(cases[i]['parameters'][k] == cases[winner]['parameters'][k]
                                                   for k in keys)]
    selected = [0, *peers]
    near_four = [0, *(i for i,c in enumerate(cases) if c['parameters'].get('fingers') == 8
                       and c['parameters']['finger_overlap_um'] == 750)]
    out.mkdir(parents=True, exist_ok=False)
    masks = np.stack([mask for mask, _ in drafts])
    export_gap_comparison(out, selected, cases, masks, freq, samples, model, g)
    export_gap_comparison(out/'near_4ghz', near_four, cases, masks, freq, samples, model, g)
    report = dict(source=SOURCE, cache=str(TABLE), frequencies_ghz=freq, geometry=g,
                  centre_bv_mm=model.settings['centres_mm'][0], port_to_port_dc=True,
                  port_to_ground_dc=False, selected_indices=selected, near_4ghz_indices=near_four,
                  representative_index=winner, cases=cases)
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(out/'responses.npz', frequencies_ghz=freq,
                        masks=masks, scattering=samples)
    print(f'{len(cases)} layouts × {len(freq)} frequencies: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
