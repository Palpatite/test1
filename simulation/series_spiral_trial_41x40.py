"""Compare P2 series square spirals with the same 41x40 filter and BV cache."""
import argparse
import json
from pathlib import Path

import numpy as np

from geometry.branch_bandpass_41x40 import main_path, series_spiral_right_feed, validate
from geometry.pixel_design import ROOT, load_geometry
from simulation.branch_trial_41x40 import TABLE, TARGET, SOURCE, assess, evaluate, export_case


VARIANTS = ((13, 1), (15, 1), (17, 1), (15, 2), (17, 2))


def plot_series(out, freq, cases):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(11.5, 7.2), layout='constrained')
    for column, gap in enumerate((50, 100)):
        for row, channel in enumerate((0, 1)):
            ax = axes[row, column]
            for case, response in cases:
                p = case['parameters']
                if p and p['return_clearance_um'] != gap:
                    continue
                label = f"{p['outer_side_um']} µm outer side" if p else 'Original feed'
                db = 20*np.log10(np.maximum(abs(response[:, channel, 0]), 1e-15))
                ax.plot(freq, db, 'o-', lw=1.2, ms=3, label=label)
            ax.axvspan(*TARGET.passband, alpha=.14, color='#28936b')
            ax.axvline(6.625, color='#657387', ls=':', lw=.9)
            ax.set(xlim=(3, 12), ylabel=f'S{channel+1}1 (dB)')
            ax.grid(alpha=.2)
            if row == 0:
                ax.set_title(f'{gap} µm winding-to-return clearance')
                ax.legend(fontsize=8)
            else:
                ax.set_xlabel('Frequency (GHz)')
    fig.suptitle('41 × 40 | Series square windings in the P2 feed | Actual PNGF samples')
    fig.savefig(out/'comparison.png', dpi=180)
    plt.close(fig)


def run(out):
    from simulation.positioned_bv_model import PositionedBVModel

    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    settings = json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings']
    model = PositionedBVModel(settings)
    contacts, = model.topology(g).contact_groups
    freq = TARGET.sample_plan((.5, *range(1, 21), *TARGET.probes[0]))
    baseline = main_path(11, 4, 6)
    drafts = [('baseline', baseline, {})]
    for side, gap in VARIANTS:
        mask, params = series_spiral_right_feed(baseline, side, gap)
        drafts.append((f'side_{side*50}um_gap_{gap*50}um', mask, params))
    cases = []
    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        for name, mask, params in drafts:
            physical = validate(mask, contacts)
            s = evaluate(store, tables, mask)
            if not np.allclose(s, s.transpose(0, 2, 1), atol=1e-8, rtol=0):
                raise ValueError(f'Model reciprocity check failed for {name}')
            data = assess(freq, s)
            pass_points = np.flatnonzero([TARGET.is_passband(f) for f in freq])
            peak = pass_points[np.argmax(abs(s[pass_points, 1, 0]))]
            data.update(pass_peak_frequency_ghz=float(freq[peak]),
                        pass_peak_s21_db=float(20*np.log10(abs(s[peak, 1, 0]))))
            cases.append((dict(name=name, parameters=params, topology=physical, metrics=data), s))
    out.mkdir(parents=True, exist_ok=False)
    for (_, mask, _), (case, s) in zip(drafts, cases):
        export_case(out/case['name'], case['name'], mask, freq, s, model, g)
    plot_series(out, freq, cases)
    report = dict(source=SOURCE, cache=str(TABLE), frequencies_ghz=freq, target=TARGET.__dict__,
                  prior_reference='previous 41x40 interdigitated main path and bare BV',
                  cases=[case for case, _ in cases])
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(out/'comparison.npz', frequencies_ghz=freq,
                        masks=np.stack([mask for _, mask, _ in drafts]),
                        scattering=np.stack([s for _, s in cases]))
    print(f'{len(cases)} layouts × {len(freq)} samples: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
