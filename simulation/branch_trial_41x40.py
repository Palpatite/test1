"""Compare grounded meander and spiral layouts using an existing 41x40 BV cache."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from geometry.branch_bandpass_41x40 import VIA, branch, main_path, validate
from geometry.pixel_design import ROOT, export, load_geometry
from optimization.filter_target import FilterTarget
from optimization.objective import score
from simulation.mom_comparison import drawing_rectangles, write_sweep
from simulation.plot_mom_comparison import plot_layout
from desktop.sparameter_report import export_report
from simulation.positioned_bv_model import PositionedBVModel


TABLE = ROOT/'output'/'multi_bv_pngf_50um_41x40_1bv_d397a68ab97c'
TARGET = FilterTarget('bandpass', (7.125, 8.4), ((.5, 6.625), (8.9, 20.)))
SOURCE = '41x40 single-BV PNGF / quasi-static PEEC / 1 panel per pixel'


def evaluate(store, tables, mask):
    ids = store.ids(mask)
    response = np.asarray([
        table.background + table.observe[:, ids] @ solve(
            table.block(ids, ids), table.incident[ids], assume_a='sym')
        for table in tables
    ])
    if not np.isfinite(response).all() or np.linalg.svd(response, compute_uv=False).max() > 1+1e-6:
        raise ValueError('Response is not finite and passive')
    return response


def assess(freq, response):
    db = 20*np.log10(np.maximum(abs(response[:, (0, 1), 0]), 1e-15))
    data = score(((float(f), float(a), float(b)) for f, (a, b) in zip(freq, db)), TARGET)
    dips = [dict(frequency_ghz=float(freq[i]), s21_db=float(db[i, 1])) for i in range(1, len(freq)-1)
            if 4 <= freq[i] <= 6.625 and db[i, 1] < min(db[i-1, 1], db[i+1, 1])]
    data['sampled_low_stopband_dips'] = dips
    return data


def export_case(out, name, mask, freq, response, model, g):
    out.mkdir()
    export(g, mask.astype(int).tolist(), out)
    grid = out/'grid.json'
    data = json.loads(grid.read_text(encoding='utf-8'))
    data.update(model_settings=model.settings, requires_model_features=list(model.features))
    grid.write_text(json.dumps(data, indent=2), encoding='utf-8')
    spec, centre = model.settings['via_dimensions'], model.settings['centres_mm'][0]
    from geometry.backside_via import Stadium
    stadium = Stadium(**spec)
    rectangles = drawing_rectangles(g, mask)
    rectangles.append(('bv_contact', *stadium.contact_mm(centre)))
    plot_layout(g, mask, rectangles, name, None, out,
                point_markers=[dict(x_mm=centre[0], y_mm=centre[1], label='BV')],
                polygon_overlays=[stadium.outline_mm(centre)])
    export_report(out, freq, response, TARGET, SOURCE, name, g['feed']['reference_impedance_ohm'])
    write_sweep(out, freq, response, g['feed']['reference_impedance_ohm'], 'response', 'pad_center')


def plot_comparison(out, freq, selected):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.7), sharex=True, layout='constrained')
    markers = ('o', '^', 's')
    for index, ax in enumerate(axes):
        for item, marker in zip(selected, markers):
            values = 20*np.log10(np.maximum(abs(item['response'][:, index, 0]), 1e-15))
            ax.plot(freq, values, marker=marker, ms=3.5, lw=1.3, label=item['kind'].title())
        ax.axvspan(*TARGET.passband, color='#b0d9c8', alpha=.32)
        for a, b in TARGET.stopbands:
            ax.axvspan(a, b, color='#bad1ed', alpha=.18)
            if index == 1:
                ax.hlines(TARGET.stop_s21_max_db, a, b, color='#64748b', linestyles=':')
        ax.hlines(TARGET.pass_s11_max_db if index == 0 else TARGET.pass_s21_min_db,
                  *TARGET.passband, color='#64748b', linestyles=':')
        ax.set_ylabel(f'S{index+1}1 (dB)')
        ax.grid(alpha=.18)
        ax.legend(loc='best')
    axes[1].set(xlabel='Frequency (GHz)', xlim=(.5, 20))
    fig.suptitle('41 × 40 | Fixed BV and feeds | Actual PNGF sample points')
    fig.savefig(out/'comparison.png', dpi=180)
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    model = PositionedBVModel(settings)
    topology = model.topology(g)
    contacts, = topology.contact_groups
    assert VIA[0]*g['columns_x']+VIA[1] in contacts
    freq = TARGET.sample_plan((.5, *range(1, 21), *TARGET.probes[0]))

    def trial(kind, parameters, mask):
        physical = validate(mask, contacts)
        response = evaluate(store, tables, mask)
        return dict(kind=kind, parameters=parameters, metal_pixels=int(mask.sum()),
                    topology=physical, metrics=assess(freq, response), mask=mask, response=response)

    def rank(item):
        return item['metrics']['score']

    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        mains = [trial('baseline', dict(zip(('finger_reach', 'finger_pairs', 'feed_bend'), p)), main_path(*p))
                 for p in product((6, 10, 11), (3, 4), (0, 6))]
        base = min(mains, key=rank)
        print('Baseline:', base['parameters'], round(rank(base), 2), flush=True)
        tests = mains.copy()
        selected = [base]
        for kind in ('meander', 'spiral'):
            family = [trial(kind, dict(gap=gap, tip_width=width, variant=variant),
                            base['mask'] | branch(kind, gap, width, variant))
                      for gap, width, variant in product((1, 2), (3, 6), ('short', 'long'))]
            tests.extend(family)
            best = min(family, key=rank)
            selected.append(best)
            print(kind, best['parameters'], round(rank(best), 2), flush=True)

    for item in selected:
        export_case(out/item['kind'], item['kind'].title(), item['mask'], freq, item['response'], model, g)
    plot_comparison(out, freq, selected)
    def public(item):
        return {key: value for key, value in item.items() if key not in ('mask', 'response')}

    report = dict(target=TARGET.__dict__, frequencies_ghz=freq, source=SOURCE,
                  cache=str(TABLE), centres_mm=settings['centres_mm'],
                  current_optimizer_accepts_isolated_bv=False,
                  selected=[public(item) for item in selected], trials=[public(item) for item in tests])
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(out/'comparison.npz', frequencies_ghz=freq,
                        masks=np.stack([item['mask'] for item in tests]),
                        scattering=np.stack([item['response'] for item in tests]))
    print(f'{len(tests)} structures, {len(freq)} actual samples per layout: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
