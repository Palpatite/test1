"""Run the user-sized finite-conductivity BV prototype, never a production search."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np

from geometry.pixel_design import ROOT, load_geometry, export
from geometry.backside_via import load_spec, actual_draft, active_layout
from optimization.filter_target import FilterTarget
from simulation.bv_peec import BVNetwork, VERSION, external_inductance, via_impedance
from simulation.prepare_bv_sir import read_pdk, DEFAULT_TECH
from simulation.mom_comparison import drawing_rectangles, write_sweep
from simulation.plot_mom_comparison import plot_layout
from desktop.sparameter_report import export_report


def run(out, *, geometry_file=ROOT/'config/pixel_geometry_41x40.json',
        via_file=ROOT/'config/bv_stadium_41x40.json', tech=DEFAULT_TECH,
        frequencies=None, subdivisions=(1, 2), quadrature_power=16):
    g = load_geometry(geometry_file)
    spec, via_data = load_spec(via_file)
    mask, main, centre, draft = actual_draft(g, spec)
    if (via_data['anchor_row'], via_data['anchor_column']) != (draft['via_anchor']['row'], draft['via_anchor']['column']):
        raise ValueError('This first experiment keeps the declared BV anchor fixed')
    pdk = read_pdk(tech)
    if not np.isclose(pdk['substrate_thickness_um'], g['substrate']['thickness']*1000):
        raise ValueError('PDK and trial substrate thickness differ')
    if pdk['separate_wall_plating_enabled']:
        raise ValueError('Separate via plating requires an explicitly supported wall model')
    ghz = np.asarray(FilterTarget().sample_plan() if frequencies is None else frequencies, float)
    if (ghz.ndim != 1 or not len(ghz) or not np.isfinite(ghz).all() or (ghz <= 0).any()
            or (ghz > 20).any() or np.any(np.diff(ghz) <= 0)):
        raise ValueError('Expected sorted positive actual samples up to 20 GHz')
    if len(subdivisions) < 1 or any(n not in (1, 2, 3) for n in subdivisions):
        raise ValueError('Subdivisions must be from 1, 2, 3')
    sigma = pdk['conductivity_S_m']
    height = g['substrate']['thickness']*1e-3
    contact, outline = spec.contact_mm(centre), spec.outline_mm(centre)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    identity_data = dict(geometry=g, via=via_data, conductivity=sigma, model=VERSION,
                         centre_mm=centre.tolist())
    identity = hashlib.sha256(json.dumps(identity_data, sort_keys=True).encode()).hexdigest()
    limits = ['Quasi-static prototype; not ADS or full-wave validation.',
              'Uniform prism external inductance and perimeter-matched coth internal impedance.',
              'BV sidewall electric polarization and local 3D current crowding are not resolved.',
              'Constant cross section follows the ADS via-layer representation; fabrication taper is unverified.',
              'Process enclosure/spacing DRC remains unverified. No full-area BV PNGF or optimizer integration.']
    report = dict(status='running', model=VERSION, model_identity=identity, geometry=g, via=via_data,
                  pdk_evidence=pdk, centre_mm=centre.tolist(), target=asdict(FilterTarget()),
                  via_geometry_supplied=True, engineering_BV_model=True, ads_validated=False,
                  full_3d_BV_validated=False, full_area_pngf_ready=False, optimizer_started=False,
                  frequencies_ghz=ghz.tolist(), cases=[], limitations=limits)

    def save():
        (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    save()
    try:
        export(g, mask.astype(int).tolist(), out)
        grid = json.loads((out/'grid.json').read_text(encoding='utf-8'))
        grid.update(requires_model_features=['backside_via', 'non_grid_M1_contact'],
                    fixed_M1_contact_mm=contact, via=via_data, target=asdict(FilterTarget()))
        (out/'grid.json').write_text(json.dumps(grid, ensure_ascii=False, indent=2), encoding='utf-8')
        rects = drawing_rectangles(g, mask)+[('bv_contact', *contact)]
        plot_layout(g, mask, rects, '41x40 SIR trial / finite-conductivity BV prototype', None, out,
                    polygon_overlays=(outline,), point_markers=(dict(
                        x_mm=float(centre[0]), y_mm=float(centre[1]), label='BV 60x30 um / M1 72x102 um'),))
        with (out/'BV_polygon_mm.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f); writer.writerow(['ADS_layer', 'x_mm', 'y_mm'])
            writer.writerows((15, x, y) for x, y in outline)
        with (out/'M1_rectangles_mm.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f); writer.writerow(['role', 'ADS_layer', 'x_min_mm', 'x_max_mm', 'y_min_mm', 'y_max_mm'])
            writer.writerows((role, 9, *bounds) for role, *bounds in rects)
        l = external_inductance(spec, height, quadrature_power)
        l_coarse = external_inductance(spec, height, max(8, quadrature_power-2))
        report['BV_parameters'] = dict(area_um2=spec.area_m2*1e12,
            perimeter_um=spec.perimeter_m*1e6, height_um=height*1e6,
            DC_resistance_ohm=height/(sigma*spec.area_m2), external_inductance_H=l,
            external_L_quadrature_relative_change=abs(l-l_coarse)/abs(l),
            quadrature_power=quadrature_power,
            impedance_including_external_L_at8GHz=[float(v) for v in (
                (via_impedance(spec, height, sigma, 8e9)+2j*np.pi*8e9*l).real,
                (via_impedance(spec, height, sigma, 8e9)+2j*np.pi*8e9*l).imag)])
        all_samples = []
        for subdivision in subdivisions:
            print(f'BV prototype: {subdivision}x{subdivision} planar subdivision', flush=True)
            layout = active_layout(g, mask, contact, subdivision)
            network = BVNetwork(layout, g, spec, centre, sigma, quadrature_power=quadrature_power)
            pair = []
            for with_bv, label in ((False, 'same_M1_contact_NO_BV'), (True, 'finite_BV_prototype')):
                samples, errors = [], []
                for frequency in ghz:
                    s, error = network.solve(frequency*1e9, with_bv, check_schur=True)
                    samples.append(s); errors.append(error)
                s = np.asarray(samples)
                if not np.isfinite(s).all() or np.linalg.svd(s, compute_uv=False).max() > 1+1e-7:
                    raise ValueError('Nonfinite or nonpassive BV prototype response')
                if abs(s[:, 0, 1]-s[:, 1, 0]).max() > 1e-8 or max(errors) > 1e-8:
                    raise ValueError('Reciprocity or direct/Schur consistency check failed')
                folder = out/f'mesh_{subdivision}_{label}'
                folder.mkdir()
                source = VERSION+f' / {label} / actual samples / not ADS'
                np.savez_compressed(folder/'samples.npz', mask=mask, scattering=s, frequencies_ghz=ghz,
                    geometry=json.dumps(g), via=json.dumps(via_data), source=source,
                    model_identity=identity, BV_present=with_bv, subdivision=subdivision,
                    requires_model_features=np.array(['backside_via', 'non_grid_M1_contact']))
                export_report(folder, ghz, s, FilterTarget(), source, f'mesh {subdivision} / {label}',
                              g['feed']['reference_impedance_ohm'])
                write_sweep(folder, ghz, s, g['feed']['reference_impedance_ohm'], 'response',
                            f'pad_center; {label}; BV prototype, not ADS')
                report['cases'].append(dict(subdivision=subdivision, case=label, BV_present=with_bv,
                    planar_panels=len(layout.rectangles_m), planar_branches=len(layout.ends),
                    local_schur_max_complex_s_error=max(errors),
                    max_singular_value=float(np.linalg.svd(s, compute_uv=False).max()),
                    reciprocity_error=float(abs(s[:, 0, 1]-s[:, 1, 0]).max())))
                pair.append(s)
            all_samples.append(pair)
            save()
        changes = [float(abs(b[1]-a[1]).max()) for a, b in zip(all_samples, all_samples[1:])]
        report.update(status='prototype_simulated_not_ADS_validated',
                      successive_mesh_max_complex_s_change=changes,
                      mesh_convergence_status='not_demonstrated' if len(subdivisions) < 3 else 'review_saved_changes',
                      actual_BV_effect_max_complex_s=float(abs(all_samples[-1][1]-all_samples[-1][0]).max()))
        save()
        return report
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        (out/'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--via', type=Path, default=ROOT/'config/bv_stadium_41x40.json')
    parser.add_argument('--pdk-tech-dir', type=Path, default=DEFAULT_TECH)
    parser.add_argument('--subdivisions', default='1,2')
    parser.add_argument('--frequencies', help='Actual GHz samples, comma separated; default 0.5 and 1..20')
    args = parser.parse_args()
    out = args.output or ROOT/'output'/f'bv_stadium_41x40_{datetime.now():%Y%m%d-%H%M%S}'
    report = run(out, via_file=args.via, tech=args.pdk_tech_dir,
                 frequencies=None if args.frequencies is None else list(map(float, args.frequencies.split(','))),
                 subdivisions=tuple(map(int, args.subdivisions.split(','))))
    print(json.dumps(dict(output=str(out), status=report['status'], BV_parameters=report['BV_parameters'])))
