import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import numpy as np

from geometry.pixel_design import load_geometry, initial_grid
from simulation.validate_model import audit_ads, validate


class ModelValidationTests(unittest.TestCase):
    def test_ads_audit_detects_actual_stack_pad_and_port_differences(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out/'proj.sub').write_text('BOTTOMPLANE IMPEDANCE 0 0\nTOPPLANE OPEN\n'
                'THICKNESS 2e-7\n PERMITTIVITY LOSSTANGENT 6.9 .001\n'
                'THICKNESS .0001\n PERMITTIVITY LOSSTANGENT 9.7 .001', encoding='utf-8')
            (out/'proj_a').write_text('ADD P9 x;\nADD P53 y;', encoding='utf-8')
            (out/'proj.prt').write_text('<ports><calibration_group><type>Auto</type></calibration_group></ports>', encoding='utf-8')
            (out/'proj.pin').write_text('<pins><pin><point><x>.00565</x><y>0</y></point></pin>'
                '<pin><point><x>.00835</x><y>-.0000023</y></point></pin></pins>', encoding='utf-8')
            report = audit_ads(out, load_geometry())
            self.assertFalse(report['comparison_ready'])
            self.assertEqual(report['metal_layers'], [9, 53])
            self.assertEqual(len(report['issues']), 4)

    def test_actual_small_mesh_report_and_real_sample_files(self):
        g = load_geometry()
        g.update(rows_y=3, columns_x=3)
        g['optimization_region'] = dict(x_min=0, x_max=.15, y_min=-.075, y_max=.075)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'verification'
            report = validate(g, initial_grid(g), out, [.5, 8.], (1, 2))
            self.assertFalse(report['ads_validated'])
            self.assertEqual(report['frequencies_ghz'], [.5, 8.])
            with np.load(out/'samples.npz', allow_pickle=False) as data:
                self.assertEqual(data['scattering'].shape, (2, 2, 2, 2))
            self.assertTrue((out/'ads_pure_m1_rectangles_mm.csv').is_file())
            self.assertTrue((out/'mesh_comparison.png').is_file())
            self.assertEqual(json.loads((out/'validation.json').read_text())['formulation'], report['formulation'])
            with self.assertRaises(FileExistsError):
                validate(g, initial_grid(g), out, [.5, 8.])

    def test_cli_mesh_failure_is_nonzero_and_keeps_failed_report(self):
        g = load_geometry()
        g.update(rows_y=3, columns_x=3)
        g['optimization_region'] = dict(x_min=0, x_max=.15, y_min=-.075, y_max=.075)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geometry = root/'geometry.json'
            geometry.write_text(json.dumps(g), encoding='utf-8')
            run = subprocess.run([sys.executable, '-B', '-m', 'simulation.validate_model',
                '--geometry', str(geometry), '--ghz', '.5,8', '--tolerance', '1e-15',
                '--output', str(root/'check')], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            report = json.loads((root/'check'/'validation.json').read_text())
            self.assertEqual(report['numerical_status'], 'mesh_check_failed')
            self.assertFalse(report['mesh_check_passed'])
