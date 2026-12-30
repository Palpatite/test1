import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from geometry.pixel_design import load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from optimization.physics_maps import maps
from simulation.mom_global_pngf import Store, build


class PhysicsMapTests(unittest.TestCase):
    def test_gaps_and_visits_without_electrical_state(self):
        mask = np.zeros((1, 30), bool)
        mask[0, [1, 3, 7, 12, 21, 29]] = True
        visits = np.zeros(mask.shape)
        visits[0, 2] = 9
        for grid, counts in ((mask, visits), (mask.T, visits.T)):
            result = maps(None, (), None, counts, base=grid)
            np.testing.assert_array_equal(result['coupling'].ravel(),
                [0, 0, 1, 0, 1, 1, 1, 0] + [2]*4 + [0] + [2]*8 + [0] + [2]*7 + [0])
            self.assertLess(result['exploration'].flat[2], result['exploration'].flat[4])
            self.assertFalse(result['loss'].any())
        mask[0, 21] = False
        self.assertEqual(maps(SimpleNamespace(mask=mask), (), None, visits)['coupling'][0, 21], 3)

    def test_unit_incident_power_and_passband_projection(self):
        geometry = load_geometry()
        geometry.update(columns_x=5, rows_y=5)
        pitch = geometry['pixel_size']
        geometry['optimization_region'] = dict(x_min=0, x_max=5*pitch,
                                               y_min=-2.5*pitch, y_max=2.5*pitch)
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        mask[1, :2] = True
        with tempfile.TemporaryDirectory() as root, ExitStack() as cleanup:
            build(root, geometry)
            store = Store(root, geometry)
            for term in (store.e, store.r, store.l):
                cleanup.callback(term._mmap.close)
            network = PixelNetwork(store, [2e9, 7e9, 12e9], mask)
            with patch('numpy.linalg.inv', side_effect=AssertionError), \
                    patch('numpy.linalg.solve', side_effect=AssertionError), \
                    patch.object(store, 'port_table', side_effect=AssertionError):
                result = maps(network, [2, 7, 12], None, np.zeros(mask.shape))
                base = np.zeros_like(mask)
                base[2, 2] = True
                projected = maps(network, [2, 7, 12], None, None, base=base)
                self.assertFalse(projected['loss'].any())
            expected = np.zeros((mask.size, 3))
            for state in network.states[:2]:
                table = state.table
                ids = np.r_[store.fixed, state.ids]
                drive = np.zeros((len(ids), 2), complex)
                drive[:2] = 2*np.sqrt(store.ref)*np.eye(2)
                current = np.linalg.solve(table.raw(ids, ids), drive)
                power = abs(current)**2 * table.resistance[ids, None].real
                cut = len(store.fixed)
                fixed = power[2:cut].sum(axis=0)
                variable = power[cut:].sum(axis=0)
                dielectric_z = store.e[np.ix_(ids, ids)]/(2j*np.pi*table.frequency)
                dielectric = (current.conj()*(dielectric_z @ current)).real.sum(axis=0)
                self.assertTrue(np.all(np.array([fixed, variable, dielectric]) > 0))
                np.testing.assert_allclose(fixed + variable + dielectric,
                    1 - (abs(state.scattering)**2).sum(axis=0), atol=1e-11, rtol=0)
                for i, edge in enumerate(state.ids, start=cut):
                    owners = set(store.layout.owners[store.layout.ends[edge-2]]) - {-1}
                    for pixel in owners:
                        expected[pixel] += np.r_[abs(current[i])**2, power[i].mean()]/len(owners)/2
            for column, name in enumerate(('p1', 'p2', 'loss')):
                np.testing.assert_allclose(result[name].ravel(), expected[:, column], atol=1e-13)

    def test_only_opposing_ports_form_coupling_gaps(self):
        from optimization.pixel_topology import PixelTopology
        mask = np.zeros((3,10),bool)
        mask[0,:5] = mask[1,[0,4,9]] = True
        topology = PixelTopology(mask.shape,(10,),(19,),False)
        result = maps(None, (), None, None, base=mask, topology=topology)
        np.testing.assert_array_equal(result['coupling'][1], [0,0,0,0,0,2,2,2,2,0])

    def test_irregular_current_weights(self):
        from optimization.physics_maps import _weights
        from optimization.filter_target import FilterTarget
        np.testing.assert_allclose(_weights([8.,1.,2.,20.], FilterTarget()), [3/7, .5/7, .5, 0.])
