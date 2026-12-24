"""Actual-BV preparation stays isolated from the planar solver until geometry is known."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from geometry.pixel_design import ROOT, load_geometry
from geometry.mom_layout import build_layout
from geometry.sir_lowpass import make_draft, check_bv_isolation
from optimization.pixel_topology import PixelTopology
from desktop.session import load_mask
from simulation.prepare_bv_sir import read_pdk, prepare


def pdk_fixture(root):
    root.mkdir()
    (root/'HiWafer_NPA2530.subst').write_text('''<SubstrateModel><stack>
        <interface groundplane="1"/><material materialname="SiC" thick="100"/>
        <interface/></stack><layers><layer layer="9" index="1"/></layers><vias>
        <via layer="15" index1="0" index2="1" materialname="BACKVIA" platingenabled="0"/>
        </vias></SubstrateModel>''', encoding='utf-8')
    (root/'materials.matdb').write_text('''<Materials><Conductors>
        <Conductor name="BACKVIA" parmtype="1" real="4.1e+07 Siemens/m"/>
        </Conductors></Materials>''', encoding='utf-8')
    return root


class BVSIRTests(unittest.TestCase):
    def setUp(self):
        self.g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        self.topology = PixelTopology.from_layout(build_layout(self.g))

    def test_through_main_path_gap_and_via_component_are_distinct(self):
        for gap in (1, 2, 3):
            mask, main, draft = make_draft(self.g, gap)
            self.assertEqual(mask.shape, (41, 40))
            self.assertTrue(self.topology.validate(main).connected)
            self.assertFalse(mask[24:24+gap, 20].any())
            self.assertTrue(mask[24+gap, 20])
            self.assertAlmostEqual(draft['gap_um'], gap*50)
            self.assertFalse(draft['signal_to_ground_short'])
            self.assertIsNone(draft['via_opening'])
            self.assertAlmostEqual(draft['via_anchor']['x_mm'], 7.025)
            self.assertAlmostEqual(draft['via_anchor']['y_mm'], .8)
        for gap in (0, 4, 1.5):
            with self.assertRaises(ValueError):
                make_draft(self.g, gap)
        with self.assertRaises(ValueError):
            make_draft(load_geometry())

    def test_ground_short_empty_anchor_and_disconnected_main_are_rejected(self):
        mask, _, _ = make_draft(self.g)
        for anchors in ((), ((0, 0),), ((36, 20), (36, 20)), ((20, 0),)):
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                check_bv_isolation(mask, anchors, self.topology)
        joined = mask.copy()
        joined[24, 20] = True
        with self.assertRaisesRegex(ValueError, 'DC short'):
            check_bv_isolation(joined, ((36, 20),), self.topology)
        split = mask.copy()
        split[:, 13] = False
        with self.assertRaisesRegex(ValueError, 'connect P1'):
            check_bv_isolation(split, ((36, 20),), self.topology)

    def test_pdk_evidence_extracts_mapping_without_inventing_dimensions(self):
        with TemporaryDirectory() as temp:
            root = pdk_fixture(Path(temp)/'tech')
            data = read_pdk(root)
            self.assertEqual(data['layer_number'], 15)
            self.assertEqual(data['M1_layer_number'], 9)
            self.assertEqual(data['conductivity_S_m'], 4.1e7)
            self.assertEqual(data['interface_indices'], [0, 1])
            self.assertFalse(data['via_geometry_confirmed'])
            self.assertIn('top_opening_size_um', data['missing_parameters'])
            stack = root/'HiWafer_NPA2530.subst'
            stack.write_text(stack.read_text().replace('index2="1"', 'index2="2"'))
            with self.assertRaises(ValueError):
                read_pdk(root)

    def test_preparation_preserves_missing_geometry_and_blocks_ordinary_solver_import(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tech = pdk_fixture(root/'tech')
            out = root/'draft'
            with patch('simulation.prepare_bv_sir.plot_layout'), patch('simulation.prepare_bv_sir.sweep') as solver:
                report = prepare(out, tech=tech)
            solver.assert_not_called()
            self.assertFalse(report['actual_BV_simulated'])
            self.assertFalse(report['pngf_ready'])
            self.assertFalse(report['optimizer_started'])
            self.assertFalse(list(out.rglob('*.npz')))
            self.assertTrue((out/'M1_rectangles_mm.csv').is_file())
            with self.assertRaisesRegex(ValueError, 'backside_via'):
                load_mask(out/'grid.json', (41, 40), self.g)
            with self.assertRaises(FileExistsError):
                prepare(out, tech=tech)

    def test_actual_controls_are_explicitly_without_bv_and_keep_actual_samples(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tech = pdk_fixture(root/'tech')
            f = (.5, 8., 10., 20.)
            with patch('simulation.prepare_bv_sir.plot_layout'), patch('simulation.prepare_bv_sir.export_report'):
                report = prepare(root/'draft', tech=tech, open_control=True, frequencies=f)
            self.assertEqual(len(report['simulated_controls']), 2)
            self.assertFalse(report['actual_BV_simulated'])
            for check in report['simulated_controls']:
                self.assertFalse(check['BV_present'])
                self.assertLessEqual(check['max_singular_value'], 1+1e-7)
                self.assertLess(check['reciprocity_error'], 1e-8)
                with np.load(root/'draft'/check['name']/'samples.npz') as saved:
                    self.assertEqual(saved['scattering'].shape, (4, 2, 2))
                    np.testing.assert_array_equal(saved['frequencies_ghz'], f)
                    self.assertFalse(saved['BV_present'])
            r = json.loads((root/'draft/preparation.json').read_text(encoding='utf-8'))
            self.assertEqual(r['status'], 'awaiting_actual_BV_geometry_and_solver')
