"""Prepare an actual-process BV trial; missing via dimensions never imply an ideal via."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from geometry.pixel_design import ROOT, load_geometry, export
from geometry.sir_lowpass import make_draft
from optimization.filter_target import FilterTarget
from simulation.mom_comparison import drawing_rectangles, sweep, write_sweep
from simulation.plot_mom_comparison import plot_layout
from desktop.sparameter_report import export_report


DEFAULT_TECH = (ROOT.parents[1]/'ADS_Workplace/PDK/HiWafer_NPA2530_v0.0.0/HiWafer_NPA25_3X_tech')


def read_pdk(tech):
    tech = Path(tech)
    stack_path, material_path = tech/'HiWafer_NPA2530.subst', tech/'materials.matdb'
    stack = ET.parse(stack_path).getroot()
    via = stack.find("./vias/via[@layer='15']")
    m1 = stack.find("./layers/layer[@layer='9']")
    sic = stack.find("./stack/material[@materialname='SiC']")
    planes = stack.findall('./stack/interface')
    if via is None or m1 is None or sic is None:
        raise ValueError('PDK does not contain the expected BV/M1/SiC definitions')
    if (not planes or via.get('index1') != '0' or via.get('index2') != m1.get('index')
            or planes[0].get('groundplane') != '1'):
        raise ValueError('PDK BV does not connect the expected M1 interface and backside ground')
    material = ET.parse(material_path).getroot().find(f"./Conductors/Conductor[@name='{via.get('materialname')}']")
    if material is None or material.get('parmtype') != '1':
        raise ValueError('Expected a conductivity-based BACKVIA material')
    return dict(source_files={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (stack_path, material_path)},
                layer_number=15, material=via.get('materialname'),
                conductivity_S_m=float(material.get('real').split()[0]),
                interface_indices=[int(via.get('index1')), int(via.get('index2'))],
                M1_layer_number=9, substrate_thickness_um=float(sic.get('thick')),
                separate_wall_plating_enabled=via.get('platingenabled') == '1',
                via_geometry_confirmed=False,
                missing_parameters=['hole_shape', 'top_opening_size_um', 'bottom_opening_size_um',
                                    'M1_contact_and_enclosure', 'process_spacing_rules'])


def prepare(out, *, geometry_path=ROOT/'config/pixel_geometry_41x40.json', tech=DEFAULT_TECH,
            gap_cells=1, open_control=False, frequencies=None):
    g = load_geometry(geometry_path)
    mask, main, draft = make_draft(g, gap_cells)
    pdk = read_pdk(tech)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='awaiting_actual_BV_geometry_and_solver', geometry=g, target=asdict(FilterTarget()),
                  draft=draft, pdk_evidence=pdk, actual_BV_simulated=False,
                  optimizer_started=False, pngf_ready=False, simulated_controls=[],
                  limitation='M1 draft only. BV marker is an anchor, not a physical via footprint. '
                             'No ideal-via substitution or actual-BV S-parameters are supplied.')

    def save_report():
        (out/'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    save_report()
    try:
        export(g, mask.astype(int).tolist(), out)
        grid_file = out/'grid.json'
        grid = json.loads(grid_file.read_text(encoding='utf-8'))
        grid.update(requires_model_features=['backside_via'], target=asdict(FilterTarget()),
                    model_status=report['status'], planned_via=draft['via_anchor'])
        grid_file.write_text(json.dumps(grid, ensure_ascii=False, indent=2), encoding='utf-8')
        rectangles = drawing_rectangles(g, mask)
        marker = dict(x_mm=draft['via_anchor']['x_mm'], y_mm=draft['via_anchor']['y_mm'],
                      label='BV anchor only; opening TBD')
        plot_layout(g, mask, rectangles, 'M1 draft / actual BV geometry pending', None, out,
                    point_markers=(marker,))
        with (out/'M1_rectangles_mm.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['role', 'ADS_layer', 'x_min_mm', 'x_max_mm', 'y_min_mm', 'y_max_mm'])
            writer.writerows((name, 9, *bounds) for name, *bounds in rectangles)
        (out/'BV_parameters_to_confirm.json').write_text(json.dumps(dict(
            anchor=draft['via_anchor'], known_pdk=pdk, hole_shape=None, top_opening_size_um=None,
            bottom_opening_size_um=None, M1_contact_and_enclosure=None, process_spacing_rules=None),
            ensure_ascii=False, indent=2), encoding='utf-8')
        if open_control:
            ghz = np.asarray(FilterTarget().sample_plan() if frequencies is None else frequencies, float)
            if ghz.ndim != 1 or not len(ghz) or not np.isfinite(ghz).all() or (ghz <= 0).any():
                raise ValueError('Control frequencies must be positive finite GHz samples')
            for name, pattern in (('stepped_main_only', main), ('floating_branch_NO_BV', mask)):
                print('Actual M1-only control, NO BV: '+name, flush=True)
                directory = out/name
                directory.mkdir()
                source = 'Direct quasi-static PEEC control / BV omitted / not actual BV or ADS result'
                scattering, branches = sweep(g, pattern, ghz, 1)
                np.savez_compressed(directory/'samples.npz', mask=pattern, frequencies_ghz=ghz,
                                    scattering=scattering, geometry=json.dumps(g), source=source,
                                    BV_present=False)
                export_report(directory, ghz, scattering, FilterTarget(), source, name+' / NO BV',
                              g['feed']['reference_impedance_ohm'])
                write_sweep(directory, ghz, scattering, g['feed']['reference_impedance_ohm'],
                            'response', 'pad_center; BV omitted control')
                report['simulated_controls'].append(dict(name=name, branches=branches,
                    frequencies_ghz=ghz.tolist(), BV_present=False,
                    max_singular_value=float(np.linalg.svd(scattering, compute_uv=False).max()),
                    reciprocity_error=float(abs(scattering[:, 0, 1]-scattering[:, 1, 0]).max())))
        save_report()
        return report
    except Exception as exc:
        report.update(preparation_error=f'{type(exc).__name__}: {exc}')
        save_report()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--geometry', type=Path, default=ROOT/'config/pixel_geometry_41x40.json')
    parser.add_argument('--pdk-tech-dir', type=Path, default=DEFAULT_TECH)
    parser.add_argument('--gap-cells', type=int, default=1)
    parser.add_argument('--open-control', action='store_true', help='Compute explicitly BV-free controls only')
    args = parser.parse_args()
    directory = args.output or ROOT/'output'/f'bv_sir_41x40_{datetime.now():%Y%m%d-%H%M%S}'
    prepare(directory, geometry_path=args.geometry, tech=args.pdk_tech_dir,
            gap_cells=args.gap_cells, open_control=args.open_control)
    print(json.dumps(dict(output=str(directory), actual_BV_simulated=False, optimizer_started=False)))
