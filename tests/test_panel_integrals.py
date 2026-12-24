"""Independent integration and physical limit checks for the revised kernel."""
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
from simulation.panel_integrals import inverse_distance, conductor_impedance
from simulation.mom_device import potential


def quadrature(a, b, z, order=16):
    x, w = leggauss(order)
    points, weights = [], []
    for rect in (a, b):
        nodes = [(rect[2*k]+rect[2*k+1])/2 + x*(rect[2*k+1]-rect[2*k])/2 for k in range(2)]
        xx, yy = np.meshgrid(*nodes)
        points.append(np.column_stack((xx.ravel(), yy.ravel())))
        weights.append(np.outer(w, w).ravel()/4)
    delta = points[0][:, None]-points[1]
    return np.sum(weights[0][:, None]*weights[1]/np.sqrt(np.sum(delta*delta, axis=-1)+z*z))


class PanelIntegralTests(unittest.TestCase):
    def test_square_self_has_known_integral_and_scales(self):
        expected = 4*np.arcsinh(1)+(4-4*np.sqrt(2))/3
        r = np.array([[0., 1., 0., 1.]])
        self.assertAlmostEqual(inverse_distance(r, r)[0, 0], expected, places=13)
        self.assertAlmostEqual(inverse_distance(r*1e-6, r*1e-6)[0, 0]*1e-6, expected, places=12)

    def test_mutual_and_images_against_independent_four_dimensional_quadrature(self):
        a = np.array([0., 1., -.3, .7])
        for b, z in ((np.array([1.2, 1.8, -.7, .5]), 0.),
                     (a, .8), (np.array([-.2, .6, -.7, 1.1]), .6),
                     (np.array([40., 42., 2., 4.]), .3)):
            got = inverse_distance(a[None], b[None], z)[0, 0]
            self.assertAlmostEqual(got/quadrature(a, b, z), 1., delta=3e-6)

    def test_partition_invariance_for_self_and_touching_rectangles(self):
        full = np.array([[0., 1., 0., 1.]])
        split = np.array([[0., .5, 0., .5], [.5, 1., 0., .5],
                          [0., .5, .5, 1.], [.5, 1., .5, 1.]])
        for z in (0., .3, 2.):
            self.assertAlmostEqual(inverse_distance(full, full, z)[0, 0],
                                   inverse_distance(split, split, z).mean(), places=10)

    def test_grounded_dielectric_reciprocal_positive_energy(self):
        rect = 1e-6*np.array([[0., 50., 0., 50.], [50., 100., 0., 50.], [0., 50., 50., 100.]])
        p = potential(rect, 100e-6, 9.7, 0.)
        np.testing.assert_allclose(p, p.T, rtol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(p).min(), 0.)

    def test_slab_dc_and_skin_limits_reference_resistors_unchanged(self):
        dc = np.array([50., 50., 2.])
        sigma, t = 4.1e7, .4e-6
        low = conductor_impedance(dc, 1., sigma, t)
        np.testing.assert_allclose(low.real, dc, rtol=1e-12)
        high = conductor_impedance(dc, 1e15, sigma, t)
        np.testing.assert_array_equal(high[:2], dc[:2])
        self.assertAlmostEqual(high[2].real/high[2].imag, 1., places=10)
        self.assertGreater(conductor_impedance(dc, 20e9, sigma, t)[2].real, dc[2])
