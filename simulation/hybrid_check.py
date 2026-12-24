"""Check a finished twin-LC run against unreduced PEEC and compare actual samples."""
import argparse
import json
from pathlib import Path
from dataclasses import replace

import numpy as np
from scipy.linalg import solve

from desktop.session import best_checkpoint
from desktop.sparameter_report import export_report
from geometry.backside_via import Stadium
from optimization.pixel_topology import connection_requirement
from geometry.stacked_lc_41x40 import clearance
from simulation.bv_peec import via_impedance
from simulation.hybrid_pngf import CACHE, REFERENCE, response
from simulation.hybrid_search_model import HybridModel, TARGET, plan
from simulation.mom_device import impedance_at
from simulation.panel_integrals import ConductorResistance


def direct_samples(store, settings, mask, frequencies, gpu):
    """Reuse the original coupling integrals, bypass Schur tables and rank updates."""
    from simulation.hybrid_trial_41x40 import cuda_backend
    xp, handles = cuda_backend() if gpu else (np, [])
    g = store.geometry
    ref, metal = g['feed']['reference_impedance_ohm'], g['metal_layer']
    active = store.layout.branches(mask)
    if settings.get('lc_elements'):
        from geometry.tunable_lc import groups
        pieces = groups(store.layout, settings['lc_base_mm'])
        for i in settings['lc_elements']:
            active[pieces[i][1]] = False
    ids = np.flatnonzero(np.r_[True, True, active])
    branches = ids[2:]-2
    e, l, r, cross, via_e, via_l = (np.load(store.folder/f'{k}.npy', mmap_mode='r')
                                    for k in ('e','l','r','cross','via_e','via_l'))
    terms = (e[np.ix_(ids, ids)], l[np.ix_(branches, branches)],
             ConductorResistance(r[ids], metal['conductivity'], metal['thickness']*1e-3))
    n = len(ids)
    rhs = xp.zeros((n+4, 2), complex)
    rhs[0, 0] = rhs[1, 1] = 2*np.sqrt(ref)
    answers = {}
    for f in frequencies:
        hz = f*1e9
        jw = 2j*np.pi*hz
        z = np.empty((n+4, n+4), complex)
        z[:n, :n] = impedance_at(terms, hz)
        z[:n, n:] = cross[ids]/jw
        z[n:, :n] = z[:n, n:].T
        via_z = via_impedance(Stadium(**settings['via_dimensions']), g['substrate']['thickness']*1e-3,
                              settings['conductivity_S_m'], hz)
        z[n:, n:] = via_e/jw+jw*via_l+np.eye(4)*via_z
        z = xp.asarray(z)
        current = xp.linalg.solve(z, rhs) if gpu else solve(z, rhs, assume_a='sym')
        err = float(xp.max(xp.abs(z@current-rhs)))/(2*np.sqrt(ref))
        if not np.isfinite(err) or err > 1e-6:
            raise ValueError(f'Bad residual at {f} GHz: {err}')
        s = xp.eye(2)-np.sqrt(ref)*current[:2]
        answers[f] = xp.asnumpy(s) if gpu else s
        print(f, 'residual', err, 'S21', 20*np.log10(abs(answers[f][1,0])), flush=True)
        del z
    return answers


def plot(out, samples, controls=None):
    from matplotlib import pyplot as plt, font_manager
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((n for n in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','SimSun') if n in fonts), 'sans-serif')
    runs = list(controls or ())
    if not runs:
        for folder, label, color in [('original','历史原版 · 2 BV','#64748b'), ('four_bv','双支路起点 · 4 BV','#cb6b24')]:
            with np.load(REFERENCE.parent/folder/'samples.npz') as a:
                runs.append((dict(zip(a['frequencies_ghz'], a['scattering'])), label, color))
    runs.append((samples, '本轮最佳 · 4 BV', '#006e72'))
    with plt.rc_context({'font.family':font, 'axes.unicode_minus':False}):
        fig, axes = plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
        for ax, (i, a, b, limit, title) in zip(axes.flat, [
                (1,.5,20,None,'全频段 S21'), (1,3,6.625,-20,'低侧阻带 S21 局部'),
                (0,7.125,8.4,-15,'通带 S11'), (1,7.125,8.4,-1.5,'通带 S21')]):
            if limit is not None:
                ax.axhline(limit, color='#b32039', ls='--', lw=1.1)
            else:
                ax.axvspan(7.125,8.4, color='#d9f2e9')
                for left,right in TARGET.stopbands:
                    ax.plot([left,right],[-20,-20],'--',color='#b32039',lw=1.1)
            if a == 3:
                ax.axvline(4,color='#8994a2',lw=1)
            for values, label, color in runs:
                fs = [f for f in sorted(samples) if a <= f <= b and f in values]
                ax.plot(fs, [20*np.log10(abs(values[f][i,0])) for f in fs], 'o-', ms=4,
                        lw=2 if values is samples else 1.3, color=color, label=label)
            ax.set(xlabel='频率（GHz）',ylabel='幅度（dB）',title=title,xlim=(a,b))
            ax.grid(alpha=.18)
        axes[1,1].legend(loc='lower right', fontsize=9)
        fig.suptitle(f'双支路带通滤波器  |  {len(samples)} 个实际样点 · 准静态 PEEC  |  连线仅辅助阅读',fontsize=15)
        fig.savefig(out/'comparison.png',dpi=165)
        plt.close(fig)


def check(run, gpu=False):
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    from desktop.model_selection import metadata
    g, settings = manifest['geometry'], metadata(best_checkpoint(run)).get('model_settings', manifest['model_settings'])
    model = HybridModel(settings)
    store = model.open_store(CACHE, g)
    with np.load(best_checkpoint(run)) as data:
        mask = data['mask'].astype(bool)
        if tuple(data['frequencies_ghz']) != plan():
            raise ValueError('Unexpected hybrid frequency plan')
        saved = dict(zip(plan(), data['scattering']))
    required = connection_requirement(TARGET, manifest['dc_path_policy'])
    replace(model.topology(g), require_connected=required).validate(mask)
    on = np.r_[mask.ravel(),True][store.layout.owners]
    if settings.get('lc_elements'):
        from geometry.tunable_lc import groups
        pieces = groups(store.layout, settings['lc_base_mm'])
        for i in settings['lc_elements']:
            on[pieces[i][0]] = False
    gap = clearance(store.layout.rectangles_m[on]*1e6)
    if gap < 3-1e-6:
        raise ValueError(f'Gap below 3 um: {gap}')
    ids = store.ids(mask)
    fresh = {f:response(store.port_table(f*1e9), ids) for f in plan()}
    delta = max(float(abs(saved[f]-fresh[f]).max()) for f in saved)
    print('Fresh solutions, max error', delta, 'gap', gap, flush=True)
    if not np.isfinite(delta) or delta > 2e-6:
        raise ValueError('Saved response differs from fresh solutions')
    direct = direct_samples(store, settings, mask, (4.,7.125,8.4,6.625,8.9,3.9,4.1,
                            *np.linspace(7.125,8.4,9)[1::2]), gpu)
    diff = max(float(abs(direct[f]-saved[f]).max()) for f in direct.keys() & saved.keys())
    if not np.isfinite(diff) or diff > 2e-6:
        raise ValueError('Unreduced check failed')
    out = run/'PEEC_check'
    out.mkdir(exist_ok=True)
    samples = {**fresh, **direct}
    freq = sorted(samples)
    s = np.array([samples[f] for f in freq])
    np.savez(out/'samples.npz', frequencies_ghz=freq, scattering=s, mask=mask,
             summary=json.dumps(dict(geometry=g, model_settings=settings, target=manifest['config']['target'],
                                     source='PEEC / Schur + direct checks')),
             requires_model_features=np.array(model.features))
    report = dict(fresh_max_error=delta, direct_max_error=diff, minimum_gap_um=gap,
                  direct_ghz=list(direct), original_ghz=list(saved), model_identity=manifest['model_identity'])
    (out/'check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    export_report(out, freq, s, TARGET, 'PEEC / Schur + direct checks', 'Twin LC / four BV',
                  g['feed']['reference_impedance_ohm'])
    if manifest['config'].get('tune_lc'):
        from desktop.result_files import snapshot_path
        with np.load(snapshot_path(run,0)) as a:
            initial = dict(zip(a['frequencies_ghz'],a['scattering']))
        fixed = HybridModel(manifest['model_settings']).open_store(CACHE,g)
        body = fixed.ids(mask)
        control = {f:response(fixed.port_table(f*1e9),body) for f in plan()}
        np.savez(out/'same_body.npz', mask=mask, frequencies_ghz=plan(),
                 scattering=[control[f] for f in plan()], requires_model_features=np.array(model.features),
                 summary=json.dumps(dict(geometry=g,model_settings=manifest['model_settings'],
                                         target=manifest['config']['target'],source='PNGF')))
        import csv
        with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['GHz','initial_S11_dB','initial_S21_dB','same_body_orig_LC_S11_dB',
                             'same_body_orig_LC_S21_dB','best_S11_dB','best_S21_dB'])
            for f in plan():
                db = 20*np.log10(np.maximum(np.abs([v[f][:,0] for v in (initial,control,fresh)]),1e-15))
                writer.writerow([f,*db.ravel()])
        plot(out, fresh, [(initial,'本轮起点','#64748b'), (control,'最佳主体 + 起点谐振器','#cb6b24')])
    else:
        plot(out, samples)
    print(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    check(args.run, args.gpu)
