"""Sweep fixed-gap square spiral and IDC dimensions using the 41x40 BV PNGF."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import label

from geometry.grounded_lc_41x40 import VIA, spiral_shunt, through_control, validate_through_shunt
from geometry.pixel_design import ROOT, load_geometry
from simulation.branch_trial_41x40 import SOURCE, TABLE, TARGET, evaluate, export_case
from simulation.bv_cached_assembly import potential_between
from simulation.bv_peec import contact_injection
from simulation.mom_device import MU0, potential
from simulation.positioned_bv_model import PositionedBVModel
from simulation.spiral_shunt_trial_41x40 import nearby_dips


def component_estimates(mask, params, left, right, layout, substrate):
    """Wheeler spiral L and static two-electrode coupling C for ranking layouts."""
    outer = params['coil_outer_side_um']
    # Leads, ground and BV are absent from Wheeler L.
    turns = params.get('turns', 2)
    inner = outer-2*(turns*50+(turns-1)*params['turn_gap_um'])
    average = (outer+inner)/2
    fill = (outer-inner)/(outer+inner)
    inductance = 2.34*MU0*turns**2*average*1e-6/(1+2.75*fill)
    fingers = params['fingers']
    cap = np.zeros_like(mask)
    cap[26-fingers:25+fingers, left:right+1] = mask[26-fingers:25+fingers, left:right+1]
    electrodes, count = label(cap)
    if count != 2:
        raise ValueError('Expected two separate IDC electrodes')
    owners = electrodes.ravel()[np.maximum(layout.owners, 0)]
    active = (layout.owners >= 0) & (owners > 0)
    basis = np.eye(2)[owners[active]-1]
    p = potential(layout.rectangles_m[active], substrate['thickness']*1e-3,
                  substrate['relative_permittivity'], 0.).real
    capacitances = basis.T @ solve(p, basis, assume_a='pos')
    capacitance = -capacitances[0, 1]
    return dict(wheeler_l_nh=float(inductance*1e9), static_idc_c_pf=float(capacitance*1e12),
                idc_electrode_to_ground_pf=(capacitances.sum(axis=1)*1e12).tolist(),
                ideal_f_ghz=float(1/(2*np.pi*np.sqrt(inductance*capacitance))*1e-9),
                c_for_4ghz_pf=float(1e12/((2*np.pi*4e9)**2*inductance)))


def branch_impedance(store, tables, mask, control, tap_column):
    """Probe the isolated branch at row 9 with a virtual port to backside ground."""
    branch = mask & ~control
    branch[30:33, 7:10] |= mask[30:33, 7:10]
    return input_impedance(store, tables, branch, (9, tap_column))


def input_impedance(store, tables, branch, terminal):
    """Add an ideal point excitation using the same panel potential as the cache."""
    if not branch[terminal]:
        raise ValueError('Virtual port terminal is not metal')
    layout = store.layout
    # Drop the disconnected fixed feed/pad branches. Keep the fixed BV and contact.
    bounds = store.geometry['optimization_region']
    x = layout.rectangles_m[:, :2].mean(axis=1)*1e3
    in_region = (x >= bounds['x_min']) & (x <= bounds['x_max'])
    indices = np.flatnonzero(np.r_[False, False, layout.branches(branch)
                                  & in_region[layout.ends].all(axis=1), True])
    tap, = np.flatnonzero(layout.owners == np.ravel_multi_index(terminal, branch.shape))
    sub = store.geometry['substrate']
    p, = potential_between(layout.rectangles_m[[tap]], layout.rectangles_m,
                           sub['thickness']*1e-3, sub['relative_permittivity'],
                           sub['loss_tangent_reference'])
    via = contact_injection(layout, store.spec, store.settings['centres_mm'][0], 16)
    cross = np.r_[0., 0., p[layout.ends[:, 0]]-p[layout.ends[:, 1]], p @ via][indices]
    result = []
    for table in tables:
        jw = 2j*np.pi*table.frequency
        z = cross/jw
        result.append(p[tap]/jw - z @ solve(table.raw(indices, indices), z, assume_a='sym'))
    result = np.asarray(result)
    if not np.isfinite(result).all() or result.real.min() < -1e-7:
        raise ValueError('Invalid isolated-branch driving-point impedance')
    return result


def resonances(freq, z):
    """Find local impedance minima and capacitive-to-inductive zero crossings."""
    x = z.imag
    crossings = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    minima = [dict(frequency_ghz=d['frequency_ghz'], magnitude_ohm=d['s21_db'])
              for d in nearby_dips(freq, abs(z))]
    return dict(minima=minima, series_crossings=[
        dict(frequency_ghz=float(np.interp(0., x[i:i+2], freq[i:i+2])),
             resistance_ohm=float(np.interp(0., x[i:i+2], z.real[i:i+2])))
        for i in crossings])


def db(value):
    return 20*np.log10(np.maximum(abs(value), 1e-15))


def plot(out, freq, cases, samples, roles, impedances):
    from matplotlib import font_manager, pyplot as plt

    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'SimSun')
                   if f in available), 'sans-serif')
    with plt.rc_context({'font.family': family}):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout='constrained')
        colors = ('#64748b', '#bb5615', '#1261a0', '#00836f', '#713991')
        selected = list(roles)
        for (i, role), color in zip(roles.items(), colors):
            p = cases[i]['parameters']
            name = f"{role} · {p['coil_outer_side_um']} μm / {p['fingers']} 齿" if p else role
            s = samples[i]
            for ax, values in zip((axes[0, 0], axes[0, 1], axes[1, 0]),
                                  (db(s[:, 1, 0]), db(s[:, 1, 0]), db(s[:, 0, 0]))):
                ax.plot(freq, values, '.-', ms=3, lw=1.2, color=color, label=name)
            if i:
                axes[1, 1].plot(freq, impedances[i].imag, '.-', ms=3, lw=1.2, color=color)
        for ax, title, limits, unit in zip(
                axes.flat, ('全频段传输', '4 GHz 附近传输', '全频段输入反射', '独立接地支路输入电抗'),
                ((.5, 20), (3, 5), (.5, 20), (3, 13)),
                ('S21 (dB)', 'S21 (dB)', 'S11 (dB)', '电抗 (Ω)')):
            ax.set(title=title, xlim=limits, xlabel='频率 (GHz)', ylabel=unit)
            ax.axvline(4, lw=1, ls=':', c='#475569')
            ax.grid(alpha=.24)
        for ax, columns in ((axes[0, 1], db(samples[selected, :, 1, 0])),
                            (axes[1, 1], np.stack([impedances[i].imag for i in selected[1:]]))):
            lo, hi = ax.get_xlim()
            local = columns[:, (freq >= lo) & (freq <= hi)]
            low, high = min(local.min(), 0.), max(local.max(), 0.)
            pad = max((high-low)*.08, .1)
            ax.set_ylim(low-pad, high+pad)
        axes[1, 1].axhline(0, lw=1, ls='--', c='#475569')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center',
                   ncols=2, fontsize=9, frameon=False)
        fig.suptitle('41 × 40 像素 · 固定 50 μm 匝间净距 · 螺旋尺寸与叉指电容扫描（PNGF）')
        fig.savefig(out/'comparison.png', dpi=180)
        plt.close(fig)


def run(out):
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    model = PositionedBVModel(json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings'])
    contacts, = model.topology(g).contact_groups
    control = through_control()
    old, old_params = spiral_shunt(control, 3, 8, 1, 35)
    candidates = [(control, {}, None), (old, old_params, 35)]
    for outer, fingers, right in product((5, 6, 7, 8), (5, 8, 11, 14, 16), (27, 31, 35)):
        mask, params = spiral_shunt(control, 1, fingers, 1, right, outer=outer, left_bus=18)
        candidates.append((mask, params, right))
    assert len({m.tobytes() for m, _, _ in candidates}) == len(candidates)
    freq = np.array(sorted(set((*TARGET.sample_plan((.5, *range(1, 21), *TARGET.probes[0])),
                                *np.arange(240, 541, 5)/100, *np.arange(825, 1600, 25)/100))))
    cases, samples = [], []
    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        passband = (freq >= TARGET.passband[0]) & (freq <= TARGET.passband[1])
        for i, (mask, params, right) in enumerate(candidates):
            validate_through_shunt(mask, contacts)
            s = evaluate(store, tables, mask)
            np.testing.assert_allclose(s, s.swapaxes(-1, -2), atol=1e-8, rtol=0)
            s21 = db(s[:, 1, 0])
            dips = [dict(frequency_ghz=d['frequency_ghz'], s21_db=d['s21_db'])
                    for d in nearby_dips(freq, s21)]
            estimated = component_estimates(mask, params, 17 if i == 1 else 18, right,
                                            store.layout, g['substrate']) if params else None
            cases.append(dict(parameters=params, theoretical=estimated, s21_dips=dips,
                              passband_min_s21_db=float(s21[passband].min()),
                              passband_max_s11_db=float(db(s[passband, 0, 0]).max())))
            samples.append(s)
            if (i+1) % 10 == 0:
                print(f'{i+1} / {len(candidates)} layouts', flush=True)
        near = [(i, d) for i in range(2, len(cases)) for d in cases[i]['s21_dips']
                if 3.8 <= d['frequency_ghz'] <= 4.2]
        if not near:
            raise ValueError('No local transmission dip near 4 GHz in the scanned family')
        closest, _ = min(near, key=lambda x: (abs(x[1]['frequency_ghz']-4), x[1]['s21_db']))
        deepest, _ = min(near, key=lambda x: x[1]['s21_db'])
        selected = list(dict.fromkeys((0, 1, closest, deepest)))
        impedances = {}
        for i in selected[1:]:
            mask, _, right = candidates[i]
            impedances[i] = branch_impedance(store, tables, mask, control, right)
            cases[i]['isolated_branch'] = resonances(freq, impedances[i])
    out.mkdir(parents=True, exist_ok=False)
    samples = np.stack(samples)
    exports = {0: 'control', 1: 'previous_reference', closest: 'closest_4ghz'}
    exports.setdefault(deepest, 'deepest_near_4ghz')
    for i, name in exports.items():
        export_case(out/name, name, candidates[i][0], freq.tolist(), samples[i], model, g)
    np.savez_compressed(out/'responses.npz', frequencies_ghz=freq, scattering=samples,
                        masks=np.stack([m for m, _, _ in candidates]), impedance_case_indices=list(impedances),
                        isolated_impedance_ohm=np.stack(list(impedances.values())))
    report = dict(source=SOURCE, cache_identity=TABLE.name, fixed_spiral_gap_um=50,
                  near_window_ghz=[3.8, 4.2], closest_index=closest, deepest_index=deepest,
                  frequencies_ghz=freq.tolist(), cases=cases)
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'{len(cases)} layouts × {len(freq)} actual frequencies: {out}', flush=True)
    diagnose(out)


def diagnose(out):
    """Check for a true 4-GHz resonance and estimate C from the isolated coil."""
    report = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    cases = report['cases']
    with np.load(out/'responses.npz', allow_pickle=False) as data:
        freq, samples, masks = (data[k] for k in ('frequencies_ghz', 'scattering', 'masks'))
        impedances = dict(zip(data['impedance_case_indices'].tolist(), data['isolated_impedance_ohm']))
    g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
    model = PositionedBVModel(json.loads((TABLE/'manifest.json').read_text(encoding='utf-8'))['model_settings'])
    contacts, = model.topology(g).contact_groups
    control = through_control()
    strongest_lc = min(range(2, len(cases)), key=lambda i: cases[i]['theoretical']['ideal_f_ghz'])
    roles = {0: '无支路对照', 1: '上轮 8 齿参考', report['closest_index']: '最接近 4 GHz 的谷底'}
    roles.setdefault(report['deepest_index'], '4 GHz 附近最深')
    roles.setdefault(strongest_lc, '理论 LC 频率最低')
    tuning = []
    with model.open_store(TABLE, g) as store:
        tables = [store.port_table(f*1e9) for f in freq]
        f4 = int(np.flatnonzero(freq == 4)[0])
        at_4 = [tables[f4]]
        window = tuple((f, table) for f, table in zip(freq, tables) if 3.8 <= f <= 4.2)
        probes = []
        for i in range(2, len(cases)):
            p = cases[i]['parameters']
            right = 21+p['finger_overlap_um']//50
            if i in roles and i not in impedances:
                impedances[i] = branch_impedance(store, tables, masks[i], control, right)
            z = (impedances[i][(freq >= 3.8) & (freq <= 4.2)] if i in impedances else
                 branch_impedance(store, [t for _, t in window], masks[i], control, right))
            probes.append(dict(case_index=i, frequency_ghz=[f for f, _ in window],
                               reactance_ohm=z.imag.tolist()))
        for turns, outer, fingers in ((2, 5, 14), (2, 8, 16), (3, 7, 16), (3, 8, 16)):
            right = 31 if outer == 5 else 35
            mask, params = spiral_shunt(control, 1, fingers, 1, right,
                                        outer=outer, left_bus=18, turns=turns)
            validate_through_shunt(mask, contacts)
            z = branch_impedance(store, tables, mask, control, right)
            coil = mask & ~control
            coil[30:33, 7:10] |= mask[30:33, 7:10]
            coil[:, 18:] = False
            terminal = VIA[0]-outer, 18
            coil[terminal] = True
            z_coil, = input_impedance(store, at_4, coil, terminal)
            c = float(1e12/(2*np.pi*4e9*z_coil.imag)) if z_coil.imag > 0 else None
            estimates = component_estimates(mask, params, 18, right, store.layout, g['substrate'])
            ground_coil, ground_input = estimates['idc_electrode_to_ground_pf']
            jw_pf = 2j*np.pi*4e9*1e-12
            z_parallel = 1/(1/z_coil+jw_pf*ground_coil)
            z_series = z_parallel+1/(jw_pf*estimates['static_idc_c_pf'])
            z_pi = 1/(1/z_series+jw_pf*ground_input)
            tuning.append(dict(parameters=params, theoretical=estimates,
                assembled_x_at_4ghz_ohm=float(z[f4].imag),
                isolated_branch=resonances(freq, z),
                coil_z_at_4ghz_ohm=[float(z_coil.real), float(z_coil.imag)],
                idc_pi_plus_coil_x_at_4ghz_ohm=float(z_pi.imag),
                ideal_series_c_for_4ghz_pf=c))
    plot(out, freq, cases, samples, roles, impedances)
    tuning_report = dict(source=SOURCE, max_theoretical_lc_case_index=strongest_lc,
                         assembled_branch_probes=probes, coil_and_capacitor_checks=tuning)
    (out/'tuning.json').write_text(json.dumps(tuning_report, indent=2)+'\n', encoding='utf-8')
    print('Saved isolated-branch resonance and coil sizing checks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
