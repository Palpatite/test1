"""Search a small template family for a 3–5 GHz shunt-series LC transmission dip."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from geometry.branch_bandpass_41x40 import main_path, trace, validate
from geometry.grounded_lc_41x40 import PATHS, lc_mask
from geometry.pixel_design import ROOT, load_geometry
from simulation.branch_trial_41x40 import TABLE, TARGET, SOURCE, assess, evaluate, export_case
from simulation.positioned_bv_model import PositionedBVModel


def lumped_shunt(freq, response, centre_ghz=4., inductance_nh=6., series_ohm=1.):
    """Circuit reference only: add a shunt series RLC at the P1 plane of the control."""
    inductance = inductance_nh*1e-9
    capacitance = 1/((2*np.pi*centre_ghz*1e9)**2*inductance)
    omega = 2*np.pi*np.asarray(freq)*1e9
    z = series_ohm+1j*(omega*inductance-1/(omega*capacitance))
    eye = np.eye(2)
    # Equal 50-ohm references, using normalized admittance.
    y = np.linalg.solve((eye+response).transpose(0, 2, 1),
                        (eye-response).transpose(0, 2, 1)).transpose(0, 2, 1)
    y[:, 0, 0] += 50/z
    s = np.linalg.solve((eye+y).transpose(0, 2, 1), (eye-y).transpose(0, 2, 1)).transpose(0, 2, 1)
    return s, dict(resonance_ghz=centre_ghz, inductance_nh=inductance_nh,
                   capacitance_pf=capacitance*1e12, series_ohm=series_ohm, position='P1 reference plane')


def dip_metrics(freq, s):
    db = 20*np.log10(np.maximum(abs(s[:, 1, 0]), 1e-15))
    f = np.asarray(freq)
    # Compare an interior valley with the nearest 0.4-GHz shoulders on both sides.
    dips = []
    for i in np.flatnonzero((f >= 3) & (f <= 5)):
        if not 0 < i < len(f)-1 or not db[i] < min(db[i-1], db[i+1]):
            continue
        left = np.argmin(abs(f-(f[i]-.4)))
        right = np.argmin(abs(f-(f[i]+.4)))
        dips.append(dict(frequency_ghz=float(f[i]), s21_db=float(db[i]),
                         depth_db=float(min(db[left], db[right])-db[i])))
    return max(dips, key=lambda entry: entry['depth_db'], default=None)


def loaded_winding(store, tables, baseline, capacitances_pf):
    """Keep the pixel winding and BV; insert an ideal series C on one current branch."""
    mask = baseline.copy()
    trace(mask, PATHS['long'])
    trace(mask, [(20, 13), (22, 13)])
    opened = mask.copy()
    opened[22, 13] = False
    contact_group, = PositionedBVModel(store.settings).topology(store.geometry).contact_groups
    validate(opened, contact_group)
    widths = mask.shape[1]
    owners = np.sort(store.layout.owners[store.layout.ends], axis=1)
    wanted = np.array([22*widths+13, 23*widths+13])
    branch, = np.flatnonzero(np.all(owners == wanted, axis=1))
    ids = store.ids(mask)
    index, = np.flatnonzero(ids == branch+2)
    drive = np.eye(1, len(ids), index).ravel()
    s = []
    for table in tables:
        a = table.block(ids, ids)
        b = table.incident[ids]
        currents = solve(a, np.column_stack((b, drive)), assume_a='sym')
        stamp = 1/(2j*np.pi*table.frequency*capacitances_pf*1e-12)
        correction = stamp/(1+stamp*currents[index, 2])
        updated = currents[:, :2] - np.einsum('k,i,j->kij', correction, currents[:, 2], currents[index, :2])
        answer = table.background + table.observe[:, ids] @ updated
        if table.frequency == 4e9:
            a[index, index] += stamp[0]
            direct = table.background + table.observe[:, ids] @ solve(a, b, assume_a='sym')
            np.testing.assert_allclose(answer[0], direct, atol=1e-9, rtol=0)
        s.append(answer)
    result = np.stack(s, axis=1)
    if (not np.isfinite(result).all() or np.linalg.svd(result, compute_uv=False).max() > 1+1e-6
            or not np.allclose(result, result.swapaxes(-1, -2), atol=1e-8, rtol=0)):
        raise ValueError('Loaded winding failed passivity or reciprocity checks')
    return result


def plot_cases(out, freq, traces, reference):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9.7, 7.2), layout='constrained')
    for ax in axes:
        for name, s in traces:
            db = 20*np.log10(np.maximum(abs(s[:, 1, 0]), 1e-15))
            ax.plot(freq, db, 'o-', ms=2.6, lw=1.3, label=name)
        ax.axvspan(3, 5, color='#c3d9f3', alpha=.32)
        ax.axvspan(*TARGET.passband, color='#b1ddc6', alpha=.35)
        ax.axhline(-20, ls=':', color='#64748b', lw=.9)
        ax.set(xlabel='Frequency (GHz)', ylabel='S21 (dB)')
        ax.grid(alpha=.19)
    db = 20*np.log10(np.maximum(abs(reference[:, 1, 0]), 1e-15))
    axes[0].plot(freq, db, '--', color='#64748b', label='Ideal RLC at P1 (circuit reference)')
    axes[0].set(xlim=(2.5, 5.5), title='3–5 GHz dip diagnostic')
    axes[1].set(xlim=(.5, 20), title='Full-band response')
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(out/'comparison.png', dpi=180)
    plt.close(fig)


def run(out):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    model = PositionedBVModel(json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings'])
    contacts, = model.topology(g).contact_groups
    baseline = main_path(11, 4, 6)
    original = TARGET.sample_plan((.5, *range(1, 21), *TARGET.probes[0]))
    # Actual extra solves in this standalone diagnostic, separate from optimization sampling.
    freq = tuple(sorted(set((*original, *[round(f, 3) for f in np.arange(2.6, 5.401, .1)]))))
    templates = [(baseline, {})]
    for path, (fingers, gap) in product(PATHS, ((5, 1), (7, 1), (9, 1), (5, 2), (6, 2))):
        templates.append(lc_mask(baseline, path, fingers, gap))
    results = []
    capacitors_pf = np.array((.05, .1, .2, .3, .5, .75, 1., 1.5, 2., 3., 4., 6., 8.))
    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        for mask, params in templates:
            topology = validate(mask, contacts)
            response = evaluate(store, tables, mask)
            if not np.allclose(response, response.transpose(0, 2, 1), atol=1e-8, rtol=0):
                raise ValueError('Reciprocity check failed')
            results.append(dict(parameters=params, topology=topology, metrics=assess(freq, response),
                                dip=dip_metrics(freq, response), response=response, mask=mask))
        loaded = loaded_winding(store, tables, baseline, capacitors_pf)
        # Refine C locally around the first value producing a notch nearest the middle of the window.
        candidate_dips = [dip_metrics(freq, s) for s in loaded]
        if any(candidate_dips):
            index = min((i for i, dip in enumerate(candidate_dips) if dip),
                        key=lambda i: abs(candidate_dips[i]['frequency_ghz']-4.))
            interval = capacitors_pf[max(0,index-1):index+2]
            refine = np.linspace(interval[0], interval[-1], 13)[1:-1]
            refine = np.array(sorted(set(refine)-set(capacitors_pf)))
            if len(refine):
                loaded = np.concatenate((loaded, loaded_winding(store, tables, baseline, refine)))
                capacitors_pf = np.r_[capacitors_pf, refine]

    base = results[0]
    scored = results[1:]
    best = min(scored, key=lambda item: item['metrics']['score'])
    deepest = max(scored, key=lambda item: (item['dip'] or {}).get('depth_db', -np.inf))
    reference, lc = lumped_shunt(freq, base['response'])
    out.mkdir(parents=True, exist_ok=False)
    selected = [('control', 'Control', base), ('lowest_score', 'Lowest composite score', best)]
    if deepest['dip'] is not None and deepest is not best:
        selected.append(('deepest_dip', 'Largest local valley', deepest))
    for name, title, item in selected:
        export_case(out/name, title, item['mask'], freq, item['response'], model, g)
    plot_cases(out, freq, [(title, item['response']) for _, title, item in selected], reference)
    hybrid = [dict(capacitance_pf=float(c), metrics=assess(freq, s), dip=dip_metrics(freq, s))
              for c,s in zip(capacitors_pf, loaded)]
    indices = [i for i,item in enumerate(hybrid) if item['dip']]
    hybrid_choice = None
    if indices:
        index = min(indices, key=lambda i: (abs(hybrid[i]['dip']['frequency_ghz']-4.),
                                            -hybrid[i]['dip']['depth_db']))
        hybrid_choice = hybrid[index]
        directory = out/'loaded_winding'
        directory.mkdir()
        name = f"Pixel winding + {hybrid_choice['capacitance_pf']:.3g} pF in model"
        plot_cases(directory, freq, [('Control', base['response']), (name, loaded[index])], reference)
    def public(item):
        return {k: v for k, v in item.items() if k not in ('mask', 'response')}

    report = dict(source=SOURCE, cache=str(TABLE), frequencies_ghz=freq, original_frequencies_ghz=original,
                  dip_search_ghz=[3., 5.], target=TARGET.__dict__,
                  reference_circuit=dict(lc, metrics=assess(freq, reference), dip=dip_metrics(freq, reference)),
                  selected={name: public(item) for name, _, item in selected},
                  trials=[public(item) for item in results],
                  loaded_winding=dict(kind='pixel winding and BV plus ideal series capacitor on a PEEC edge',
                                      capacitor_edge_zero_based=[[22, 13], [23, 13]],
                                      selected=hybrid_choice, trials=hybrid))
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(out/'responses.npz', frequencies_ghz=freq,
                        masks=np.stack([r['mask'] for r in results]),
                        scattering=np.stack([r['response'] for r in results]), ideal_rlc=reference)
    np.savez_compressed(out/'loaded_winding.npz', frequencies_ghz=freq,
                        capacitance_pf=capacitors_pf, scattering=loaded)
    print(f'{len(results)} layouts, {len(freq)} frequencies, one RLC circuit reference. {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
