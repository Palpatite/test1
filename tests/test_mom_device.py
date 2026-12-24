import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.mom_layout import build_layout, pad_port_points_mm
from geometry.pixel_design import initial_grid, load_geometry
from simulation.mom_device import EPS0, evaluate_saved, potential, run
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
