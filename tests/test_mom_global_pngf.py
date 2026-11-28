import copy
import tempfile
import unittest

import numpy as np

from geometry.pixel_design import load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_device import assemble_terms, impedance_at, direct
from simulation.mom_global_pngf import Store, build


class GlobalPNGFTests(unittest.TestCase):
    def test_saved_table_and_sequential_pixel_flips(self):
        g = load_geometry()
        g.update(columns_x=5, rows_y=5)
        g['optimization_region'] = dict(x_min=0, x_max=5*g['pixel_size'],
                                      y_min=-2.5*g['pixel_size'], y_max=2.5*g['pixel_size'])
        frequencies = [0.5e9, 8e9]
        with tempfile.TemporaryDirectory() as out:
            info = build(out, g)
            store = Store(out, g)
            self.assertEqual(len(store.ids(np.ones((5, 5)))), info['candidate_branches'])
            wrong = copy.deepcopy(g)
            wrong['metal_layer']['conductivity'] *= .9
            with self.assertRaisesRegex(ValueError, 'does not match'):
                Store(out, wrong)
            network = PixelNetwork(store, frequencies, np.zeros((5, 5), bool))
            for state in network.states:
                state.refresh_every = 3
            for row, col in ((2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 2), (2, 4), (2, 0)):
                proposal = network.propose_flip(row, col)
                mask = proposal[0]
                self.assertNotEqual(network.mask[row, col], mask[row, col])
                terms = assemble_terms(store.layout, g, store.layout.branches(mask))
                active = np.ones(len(terms[2]), bool)
                expected = [direct(impedance_at(terms, f), active, store.ref) for f in frequencies]
                np.testing.assert_allclose(network.result(proposal), expected, rtol=0, atol=1e-10)
                network.accept(proposal)
                np.testing.assert_allclose([s.scattering for s in network.states], expected, rtol=0, atol=1e-10)
                with self.assertRaisesRegex(ValueError, 'no longer matches'):
                    network.accept(proposal)
            del state, network, store
