"""Independent mesh/frequency checks and read-only ADS simulation-input audit.

Run explicitly; never invoked by GUI startup or by a candidate evaluation.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from geometry.pixel_design import load_geometry, initial_grid, export
from geometry.mom_layout import pad_port_points_mm
from simulation.mom_device import ROOT
from simulation.mom_comparison import sweep, write_sweep, drawing_rectangles
from simulation.mom_global_pngf import VERSION, formulation_for
from simulation.plot_mom_comparison import plot_layout, plot_sweep
from optimization.filter_target import target_from


def plot_meshes(out, ghz, results, subdivisions):
    """Show the actual samples used for the convergence decision."""
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    for index, (n, s) in enumerate(zip(subdivisions, results)):
        for name, row, col, colour in (('S11', 0, 0, '#ce7620'), ('S21', 1, 0, '#2367ae')):
            ax.plot(ghz, 20*np.log10(np.maximum(abs(s[:, row, col]), 1e-15)),
                    marker=('o', 's', '^')[index % 3], color=colour,
                    linestyle=('-', '--', ':')[index % 3], label=f'{name} / {n}x{n} panels per pixel')
    ax.set(xlabel='Frequency (GHz)', ylabel='Magnitude (dB)',
           title=f'PEEC v2 mesh comparison / {len(ghz)} actual frequencies\nLines guide the eye; no ADS calibration')
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.savefig(Path(out)/'mesh_comparison.png', dpi=180)
    plt.close(fig)


def audit_ads(directory, g):
    """Inspect last exported Momentum inputs, not unsaved live GUI settings."""
    directory = Path(directory)
    sub = (directory/'proj.sub').read_text(encoding='utf-8')
    geometry = (directory/'proj_a').read_text(encoding='utf-8')
    ports = ET.parse(directory/'proj.prt').getroot()
    pins = ET.parse(directory/'proj.pin').getroot()
    layers = sorted(set(map(int, re.findall(r'ADD P(\d+)\s', geometry))))
    dielectric = [tuple(map(float, pair)) for pair in re.findall(
        r'THICKNESS\s+([\d.eE+-]+)\s+PERMITTIVITY LOSSTANGENT\s+([\d.eE+-]+)', sub)]
    positions = [[float(p.findtext('.//point/x'))*1e3,
                  float(p.findtext('.//point/y'))*1e3] for p in pins.findall('pin')]
    calibration = [e.text for e in ports.findall('.//calibration_group/type')]
    mesh_options = (directory/'proj.opt').read_text(encoding='utf-8') if (directory/'proj.opt').exists() else ''
    material = (directory/'proj.ltd').read_text(encoding='utf-8') if (directory/'proj.ltd').exists() else ''
    metal_name = re.escape(g['metal_layer']['name'])
    sigma = re.search(rf'MATERIAL {metal_name} CONDUCTIVITY=([\d.eE+-]+)', material)
    thickness = re.search(rf'OPERATION OperationThickness_{metal_name} (?:INTRUDE|EXPAND)=([\d.eE+-]+)', material)
    issues = []
    if layers not in ([9], [1]):
        issues.append('ADS flattened geometry contains unexpected layers; use pure single-layer metal pads, not multilayer PDK bondpads.')
    sub_layers = g['substrate'].get('layers')
    expected = ([(l['thickness']*1e-3, l['relative_permittivity']) for l in sub_layers]
                if sub_layers else [(g['substrate']['thickness']*1e-3, g['substrate']['relative_permittivity'])])
    if len(dielectric) != len(expected) or not np.allclose(dielectric, expected, rtol=0, atol=1e-12):
        issues.append('ADS dielectric stack differs from the configured substrate definition.')
    if len(positions) != 2 or not np.allclose(positions, pad_port_points_mm(g), rtol=0, atol=1e-8):
        issues.append('ADS pin coordinates differ from the scripted pad centres.')
    if calibration:
        issues.append('ADS port calibration is present; calibration/reference-plane equivalence to distributed pad injection has not been established.')
    if sigma and not np.isclose(float(sigma[1]), g['metal_layer']['conductivity'], rtol=1e-10):
        issues.append('ADS M1 conductivity differs from the script.')
    if thickness and not np.isclose(float(thickness[1]), g['metal_layer']['thickness']*1e-3, rtol=0, atol=1e-14):
        issues.append('ADS M1 thickness differs from the script.')
    if 'BOTTOMPLANE IMPEDANCE 0 0' not in sub or 'TOPPLANE OPEN' not in sub:
        issues.append('ADS ground or upper boundary differs from PEC ground/open air.')
    return dict(source=str(directory), scope='Last exported files only; no ADS design modified',
                metal_layers=layers, dielectric_thickness_m_er=dielectric,
                pin_positions_mm=positions, calibration=calibration,
                m1_conductivity_s_per_m=float(sigma[1]) if sigma else None,
                m1_thickness_m=float(thickness[1]) if thickness else None,
                edge_mesh_auto='edgemesh_borderwidth AUTO' in mesh_options,
                comparison_ready=not issues, issues=issues)


def validate(g, mask, out, ghz, subdivisions=(1, 2), tolerance=.03, ads_setup=None, target=None):
    """Solve actual frequency points on each mesh; report failure, never smooth."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mask = np.asarray(mask)
    if mask.shape != (g['rows_y'], g['columns_x']) or not np.isin(mask, (0, 1)).all():
        raise ValueError('Expected a binary mask matching the selected geometry')
    mask = mask.astype(bool)
    ghz = np.asarray(ghz, float)
    target = target_from(target)
    subdivisions = tuple(subdivisions)
    if (len(subdivisions) < 2 or tuple(sorted(set(subdivisions))) != subdivisions
            or not len(ghz) or not np.isfinite(ghz).all() or np.any(ghz <= 0)
            or len(np.unique(ghz)) != len(ghz) or np.any(np.diff(ghz) <= 0)
            or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError('Use increasing positive frequencies and at least two increasing mesh subdivisions')
    export(g, mask.tolist(), out)
    rects = drawing_rectangles(g, mask)
    with (out/'ads_pure_m1_rectangles_mm.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['type', 'xmin_mm', 'xmax_mm', 'ymin_mm', 'ymax_mm'])
        writer.writerows(rects)
    plot_layout(g, mask, rects, 'Model validation / pure M1 pads', None, out)
    formulation = formulation_for(g)
    results, checks = [], []
    for n in subdivisions:
        print(f'Actual direct solve: {n} x {n} panels/pixel, {len(ghz)} frequencies', flush=True)
        s, branches = sweep(g, mask, ghz, n)
        results.append(s)
        np.savez_compressed(out/f'mesh_{n}.npz', mask=mask, ghz=ghz, scattering=s,
                            formulation=formulation, subdivision=n,
                            geometry=json.dumps(g, sort_keys=True), target=json.dumps(asdict(target), sort_keys=True))
        write_sweep(out, ghz, s, g['feed']['reference_impedance_ohm'], f'mesh_{n}', 'pad_center; uncalibrated distributed injection')
        checks.append(dict(subdivision=n, branches=branches,
                           max_singular_value=float(np.linalg.svd(s, compute_uv=False).max()),
                           max_reciprocity_error=float(abs(s[:, 0, 1]-s[:, 1, 0]).max())))
    changes = [float(abs(b-a).max()) for a, b in zip(results[:-1], results[1:])]
    finite = bool(np.isfinite(results).all())
    passive = all(c['max_singular_value'] <= 1+1e-7 for c in checks)
    mesh_passed = finite and passive and changes[-1] <= tolerance
    np.savez_compressed(out/'samples.npz', mask=mask, ghz=ghz,
                        scattering=np.asarray(results), subdivisions=subdivisions,
                        formulation=formulation, geometry=json.dumps(g, sort_keys=True),
                        target=json.dumps(asdict(target), sort_keys=True))
    with (out/'samples.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subdivision', 'frequency_GHz', 'S11_dB', 'S21_dB', 'S12_dB', 'S22_dB'])
        for n, ss in zip(subdivisions, results):
            for f, s in zip(ghz, ss):
                writer.writerow([n, f, *(20*np.log10(np.maximum(abs(z), 1e-15)) for z in (s[0, 0], s[1, 0], s[0, 1], s[1, 1]))])
    plot_sweep(ghz, results[-1], np.array([]), np.empty((0, 2, 2)), 'Actual direct PEEC v2 samples / no ADS validation', out, target)
    plot_meshes(out, ghz, results, subdivisions)
    audit = audit_ads(ads_setup, g) if ads_setup else None
    report = dict(formulation=formulation, geometry=g, target=asdict(target), frequencies_ghz=ghz.tolist(),
                  meshes=checks, successive_max_complex_s_delta=changes,
                  tolerance_complex_s=tolerance, mesh_check_passed=mesh_passed,
                  numerical_status='sampled_mesh_check_passed' if mesh_passed else 'mesh_check_failed',
                  source='Direct quasi-static PEEC v2; actual samples only; not ADS',
                  ads_audit=audit, ads_validated=False,
                  limitation='Mesh checks apply only to this pattern and these samples. Uniform strips, one-sided slab metal impedance, uncalibrated ports; no automatic continuum-frequency guarantee.')
    (out/'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--grid', type=Path)
    parser.add_argument('--ghz', default=','.join(map(str, np.linspace(.5, 20, 40))))
    parser.add_argument('--subdivisions', default='1,2')
    parser.add_argument('--tolerance', type=float, default=.03)
    parser.add_argument('--ads-setup', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    g = load_geometry(args.geometry) if args.geometry else load_geometry()
    target = None
    if args.grid:
        from desktop.session import load_mask
        from desktop.run_storage import resolve_path
        args.grid = resolve_path(args.grid)
        mask = load_mask(args.grid, (g['rows_y'], g['columns_x']), g)
        if args.grid.suffix.lower() == '.npz':
            with np.load(args.grid, allow_pickle=False) as data:
                if 'summary' in data:
                    target = json.loads(str(data['summary'])).get('config', {}).get('target')
        for parent in (args.grid.parent, args.grid.parent.parent):
            if target is None and (parent/'manifest.json').is_file():
                target = json.loads((parent/'manifest.json').read_text(encoding='utf-8')).get('config', {}).get('target')
    else:
        mask = initial_grid(g)
    out = args.output or ROOT/'output'/f'model_validation_{datetime.now():%Y%m%d-%H%M%S}'
    report = validate(g, mask, out, list(map(float, args.ghz.split(','))),
                      tuple(map(int, args.subdivisions.split(','))), args.tolerance, args.ads_setup, target)
    print(json.dumps(report, indent=2))
    if not report['mesh_check_passed']:
        raise SystemExit(2)
