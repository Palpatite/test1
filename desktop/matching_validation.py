"""Compare frozen masks using one common 2×2-panel direct MoM sweep."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from desktop.session import extrema, load_mask, load_touchstone, traces
from geometry.pixel_design import load_geometry
from optimization.objective import score
from simulation.mom_comparison import sweep, write_sweep


FREQUENCIES = np.r_[np.arange(.5, 8.01, .25), 9., np.arange(10., 20.01, .5)]


def validate(out, cases, references=None):
    g = load_geometry()
    shape = g['rows_y'], g['columns_x']
    out.mkdir(parents=True, exist_ok=False)
    report = dict(frequencies_ghz=FREQUENCIES.tolist(), panels_per_pixel=[2, 2],
                  model='Independent direct quasi-static MoM; not ADS.',
                  port_location=g['feed'].get('port_location', 'pad_outer_edge'), cases={})
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), layout='constrained')
    items = [(name, path, True) for name, path in (references or {}).items()]
    items.extend((name, path, False) for name, path in cases.items())
    for name, path, is_reference in items:
        if is_reference:
            freq, scattering = load_touchstone(path)
            if not np.array_equal(freq, FREQUENCIES):
                raise ValueError(f'Reference {path} does not share the validation frequencies')
            n = None
        else:
            mask = load_mask(path, shape, g)
            print(f'Checking {name}', flush=True)
            scattering, n = sweep(g, mask, FREQUENCIES, 2)
        db = traces(scattering)
        peaks = extrema(FREQUENCIES, scattering)
        middle = (FREQUENCIES >= 3) & (FREQUENCIES <= 6)
        pos = np.flatnonzero(middle)[np.argmax(db[middle, 0])]
        write_sweep(out, FREQUENCIES, scattering, g['feed']['reference_impedance_ohm'], name,
                    None if is_reference else report['port_location'])
        report['cases'][name] = dict(path=str(path), branches=n, imported_reference=is_reference, worst_pass_s11=peaks[0],
                                     worst_pass_s21=peaks[1], worst_stop_s21=peaks[2],
                                     peak_3_to_6_s11=[float(db[pos, 0]), float(FREQUENCIES[pos])],
                                     score=score(zip(FREQUENCIES.tolist(), db[:, 0].tolist(), db[:, 1].tolist())))
        for i, ax in enumerate(axs):
            ax.plot(FREQUENCIES, db[:, i], '.-', ms=3, label=name)
    for i, ax in enumerate(axs):
        ax.axvspan(.5, 8, color='teal', alpha=.05)
        ax.axvspan(10, 20, color='slateblue', alpha=.05)
        ax.plot([.5, 8], [-15 if i == 0 else -1.5]*2, linestyle=':', color='gray')
        if i == 1:
            ax.plot([10, 20], [-20]*2, linestyle=':', color='gray')
        ax.set(xlim=(.5, 20), ylabel=('S11', 'S21')[i]+' (dB)', xlabel='Frequency (GHz)')
        ax.grid(alpha=.18)
        ax.legend()
    fig.suptitle('Fixed-layout validation | quasi-static MoM | 2 × 2 panels/pixel')
    fig.savefig(out/'comparison.png', dpi=150)
    plt.close(fig)
    (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', nargs=2, action='append', metavar=('NAME', 'MASK'), default=[])
    parser.add_argument('--reference', nargs=2, action='append', metavar=('NAME', 'S2P'), default=[])
    args = parser.parse_args()
    cases = {name: Path(path) for name, path in args.case}
    if not args.case and not args.reference:
        parser.error('provide a case or a reference')
    validate(args.output, cases, {name: Path(path) for name, path in args.reference})
