"""Non-grid contact, stadium quadrature, nonideal branch and Schur consistency."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import solve
from scipy.stats import qmc

from geometry.pixel_design import ROOT, load_geometry
from geometry.backside_via import Stadium, load_spec, actual_draft, active_layout
from simulation.bv_peec import BVNetwork, contact_injection, external_inductance, via_impedance
from simulation.mom_device import impedance_at
from simulation.run_bv_sir import run
from desktop.session import load_mask
from tests.test_bv_sir import pdk_fixture


class BVPEECTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_geometry(ROOT/'config/pixel_geometry_41x40.json')
        cls.spec, _ = load_spec(ROOT/'config/bv_stadium_41x40.json')
        cls.mask, cls.main, cls.centre, _ = actual_draft(cls.g, cls.spec)
        cls.layout = active_layout(cls.g, cls.mask, cls.spec.contact_mm(cls.centre))
        cls.net = BVNetwork(cls.layout, cls.g, cls.spec, cls.centre, 4.1e7, quadrature_power=14)

    def test_user_dimensions_orientation_area_and_contact_enclosure(self):
        s = self.spec
        self.assertEqual((s.radius_um, s.straight_um, s.axis), (15, 30, 'y'))
        self.assertAlmostEqual(s.area_m2*1e12, 900+225*np.pi)
        self.assertAlmostEqual(s.perimeter_m*1e6, 60+30*np.pi)
        outline = s.outline_mm(self.centre)
        np.testing.assert_allclose(np.ptp(outline, axis=0)*1000, [30, 60], atol=1e-10)
        rect = s.contact_mm(self.centre)
        np.testing.assert_allclose((np.array(rect)[1::2]-np.array(rect)[::2])*1000, [72, 102])
        with self.assertRaises(ValueError):
            replace(s, contact_y_um=50)
        with self.assertRaises(ValueError):
            replace(s, axis='z')

    def test_uniform_area_map_and_exact_nonoverlapping_m1_union(self):
        uv = qmc.Sobol(2, scramble=True, seed=3).random_base2(14)
        xy = self.spec.sample_xy_m(uv)*1e6
        distance_y = np.maximum(abs(xy[:, 1])-15, 0)
        self.assertTrue(np.all(xy[:, 0]**2+distance_y**2 <= 225+1e-10))
        self.assertLess(abs(xy[:, 0].mean()), .02)
        self.assertLess(abs(xy[:, 1].mean()), .02)
        old = active_layout(self.g, self.mask)
        area = lambda rect: np.sum((rect[:, 1]-rect[:, 0])*(rect[:, 3]-rect[:, 2]))
        self.assertAlmostEqual((area(self.layout.rectangles_m)-area(old.rectangles_m))*1e12, 3544, places=5)
        r = self.layout.rectangles_m
        dx = np.minimum(r[:, None, 1], r[None, :, 1])-np.maximum(r[:, None, 0], r[None, :, 0])
        dy = np.minimum(r[:, None, 3], r[None, :, 3])-np.maximum(r[:, None, 2], r[None, :, 2])
        np.fill_diagonal(dx, 0)
        self.assertFalse(np.any((dx > 1e-12) & (dy > 1e-12)))
        self.assertAlmostEqual(contact_injection(self.layout, self.spec, self.centre, 14).sum(), 1)

    def test_via_has_finite_frequency_dependent_resistance_and_inductance(self):
        h, sigma = .0001, 4.1e7
        rdc = h/(sigma*self.spec.area_m2)
        self.assertAlmostEqual(rdc, .0015179, places=7)
        a = via_impedance(self.spec, h, sigma, 1e6)
        b = via_impedance(self.spec, h, sigma, 8e9)
        self.assertAlmostEqual(a.real/rdc, 1, places=3)
        self.assertGreater(b.real, a.real)
        self.assertGreater(b.imag, 0)
        l = external_inductance(self.spec, h, 16)
        coarse = external_inductance(self.spec, h, 14)
        self.assertTrue(1e-12 < l < 1e-9)
        self.assertLess(abs(coarse-l)/l, .02)
        scaled = Stadium(30, 60, 'y', 144, 204)
        self.assertAlmostEqual(external_inductance(scaled, 2*h, 16)/l, 2, places=10)

    def test_grounded_response_is_reciprocal_passive_and_matches_local_schur(self):
        differences = []
        for frequency in (.5e9, 8e9, 10e9, 20e9):
            s, error = self.net.solve(frequency, check_schur=True)
            self.assertLess(error, 1e-8)
            self.assertLessEqual(np.linalg.svd(s, compute_uv=False).max(), 1+1e-7)
            np.testing.assert_allclose(s, s.T, atol=1e-9)
            opened, _ = self.net.solve(frequency, False)
            z = impedance_at(self.net.base, frequency)
            ref = self.g['feed']['reference_impedance_ohm']
            drive = np.zeros((len(z), 2), complex)
            drive[:2] = 2*np.sqrt(ref)*np.eye(2)
            expected = np.eye(2)-np.sqrt(ref)*solve(z, drive, assume_a='sym')[:2]
            np.testing.assert_allclose(opened, expected, atol=1e-10)
            differences.append(abs(s-opened).max())
        self.assertGreater(max(differences), 1e-5)

    def test_exact_contact_cannot_be_grounded_on_signal_main_path(self):
        centre = np.array([7.025, 0.])
        layout = active_layout(self.g, self.mask, self.spec.contact_mm(centre))
        with self.assertRaisesRegex(ValueError, 'DC signal'):
            BVNetwork(layout, self.g, self.spec, centre, 4.1e7, quadrature_power=10)

    def test_study_saves_exact_geometry_sources_and_blocks_planar_import(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tech = pdk_fixture(root/'tech')
            with patch('simulation.run_bv_sir.plot_layout'):
                r = run(root/'run', tech=tech, frequencies=(.5, 8, 10, 20),
                        subdivisions=(1,), quadrature_power=12)
            self.assertFalse(r['optimizer_started'] or r['ads_validated'] or r['full_area_pngf_ready'])
            self.assertTrue(r['engineering_BV_model'])
            self.assertEqual(len(r['cases']), 2)
            self.assertTrue((root/'run/BV_polygon_mm.csv').is_file())
            files = list((root/'run').glob('mesh_1*/samples.npz'))
            self.assertEqual(len(files), 2)
            for path in files:
                with self.assertRaisesRegex(ValueError, 'BV'):
                    load_mask(path, (41, 40), self.g)
            saved = json.loads((root/'run/report.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['via']['M1_contact_y_um'], 102)
            self.assertEqual(saved['status'], 'prototype_simulated_not_ADS_validated')
            with self.assertRaises(FileExistsError):
                run(root/'run', tech=tech, frequencies=(.5, 8, 10, 20), subdivisions=(1,))
