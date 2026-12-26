import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.mom_layout import build_layout, pad_port_points_mm
from geometry.pixel_design import ROOT, initial_grid, load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_device import (EPS0, assemble_terms, direct, evaluate_saved,
                                   impedance_at, potential, run, two_layer_images,
                                   two_layer_potential)
from simulation.mom_global_pngf import TWO_LAYER_VERSION, Store, build
from simulation.panel_integrals import inverse_distance


class PlanarModelTests(unittest.TestCase):
    def test_vacuum_grounded_kernel_reduces_to_one_image(self):
        rectangles = 1e-6 * np.array([[0., 80., 0., 80.], [160., 240., 0., 80.]])
        h = 100e-6
        expected = (inverse_distance(rectangles[:1], rectangles[1:])[0, 0]
                    - inverse_distance(rectangles[:1], rectangles[1:], 2*h)[0, 0]) / (4 * np.pi * EPS0)
        self.assertAlmostEqual(potential(rectangles, h, 1, 0)[0, 1].real / expected, 1.)

    def test_pad_centres_are_symmetric_for_odd_and_even_meshes(self):
        g = load_geometry()
        np.testing.assert_allclose(pad_port_points_mm(g), [[5.65, 0.], [8.35, 0.]])
        for subdivision in (1, 2):
            layout = build_layout(g, subdivision)
            for p, expected in zip(layout.port_nodes, pad_port_points_mm(g)):
                r = layout.rectangles_m[p]
                average_mm = .5*(r[:, ::2]+r[:, 1::2]).mean(axis=0)*1e3
                np.testing.assert_allclose(average_mm, expected, atol=1e-10)
        g['feed'].pop('port_location')
        np.testing.assert_allclose(pad_port_points_mm(g), [[5.60, 0.], [8.40, 0.]])

    def test_straight_line_connects_pad_centres_and_open_break_disconnects(self):
        g = load_geometry()
        layout = build_layout(g)
        mask = np.asarray(initial_grid(g))
        a, b = (nodes[0] for nodes in layout.port_nodes)

        def connected():
            edges = layout.ends[layout.branches(mask)]
            graph = coo_matrix((np.ones(len(edges)), edges.T),
                               shape=(len(layout.owners),) * 2)
            _, labels = connected_components(graph, directed=False)
            return labels[a] == labels[b]

        self.assertTrue(connected())
        mask[:, 25] = 0
        self.assertFalse(connected())

    def test_table_rejects_wrong_identity_and_outside_mask(self):
        g = load_geometry()
        layout, mask = build_layout(g), np.asarray(initial_grid(g))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = run(out, None, narrow=True)
            first, second = result['results'][:2]
            path = out / first['data']
            self.assertLess(first['max_direct_error'], 1e-9)
            self.assertEqual(first['baseline_reload_error'], 0.)
            with self.assertRaisesRegex(ValueError, 'identity'):
                evaluate_saved(path, second['fingerprint'], layout, mask)
            mask[0, 0] = 1
            with self.assertRaisesRegex(ValueError, 'outside'):
                evaluate_saved(path, first['fingerprint'], layout, mask)

    def test_two_layer_kernel_limits_symmetry_and_pngf_flips(self):
        rects = 1e-6 * np.array([[0., 50., 0., 50.], [50., 100., 0., 50.], [250., 300., 100., 150.]])
        h1, h2 = 50e-6, 0.168e-6
        c0, depths, weights = two_layer_images(h1, 9.8, 0.00028, h2, 6.45, 0.0)
        k = np.r_[0.0, np.geomspace(1e-2, 1e9, 3000)]
        er1 = 9.8 * (1 - 1j * 0.00028)
        er2 = 6.45
        ydown = np.empty_like(k, complex)
        ydown[0] = np.inf
        th1 = np.tanh(np.minimum(k[1:] * h1, 350.0))
        th2 = np.tanh(np.minimum(k[1:] * h2, 350.0))
        y1 = er1 / th1
        ydown[1:] = er2 * (y1 + er2 * th2) / (er2 + y1 * th2)
        exact_spectral = np.where(k == 0, 0.0, 1.0 / (1.0 + ydown))
        approx_spectral = c0 + weights @ np.exp(-np.minimum(np.outer(depths, k), 700.0))
        np.testing.assert_allclose(approx_spectral, exact_spectral, rtol=0, atol=1e-13)

        same = two_layer_potential(rects, h1, 9.8, 0.00028, h2, 9.8, 0.00028)
        single = potential(rects, h1 + h2, 9.8, 0.00028)
        # Single-layer potential() truncates its geometric series at |coeff| < 1e-12.
        np.testing.assert_allclose(same[:2, :2], single[:2, :2], rtol=1e-8, atol=0)
        np.testing.assert_allclose(same, single, rtol=1e-6, atol=0)

        p1 = two_layer_potential(rects, h1, 9.8, 0.00028, h2, 6.45, 0.0, workers=1)
        p2 = two_layer_potential(rects, h1, 9.8, 0.00028, h2, 6.45, 0.0, workers=2)
        np.testing.assert_allclose(p1, p2, rtol=1e-10, atol=0)
        np.testing.assert_allclose(p1, p1.T, rtol=1e-10, atol=0)

        wide = np.array([[0., 40e-3, 0., 40e-3]])
        plate_p = two_layer_potential(wide, h1, 9.8, 0.00028, h2, 6.45, 0.0)[0, 0]
        er1 = 9.8 * (1 - 1j * 0.00028)
        expected_plate = (h1 / er1 + h2 / 6.45) / (EPS0 * (40e-3) ** 2)
        self.assertLess(abs(plate_p.real - expected_plate.real) / abs(expected_plate.real), 0.01)

        g = load_geometry(ROOT / 'config/pixel_geometry_2026_12_17_SiC.json')
        g.update(columns_x=5, rows_y=5)
        g['optimization_region'] = dict(x_min=0., x_max=5*g['pixel_size'],
                                        y_min=-2.5*g['pixel_size'], y_max=2.5*g['pixel_size'])
        old = load_geometry()
        old.update(columns_x=5, rows_y=5)
        old['optimization_region'] = dict(g['optimization_region'])
        frequencies = [0.5e9, 12e9]
        with tempfile.TemporaryDirectory() as out:
            info = build(out, g, workers=2)
            self.assertEqual(info['formulation'], TWO_LAYER_VERSION)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                Store(out, old)
            store = Store(out, g)
            network = PixelNetwork(store, frequencies, np.zeros((5, 5), bool))
            for r, c in ((2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (1, 2)):
                proposal = network.propose_flip(r, c)
                cand = proposal[0]
                terms = assemble_terms(store.layout, g, store.layout.branches(cand))
                exact = [direct(impedance_at(terms, f), np.ones(len(terms[2]), bool), store.ref)
                         for f in frequencies]
                np.testing.assert_allclose(network.result(proposal), exact, rtol=0, atol=1e-10)
                network.accept(proposal)
            del network, store
