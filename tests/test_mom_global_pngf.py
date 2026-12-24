import copy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from geometry.pixel_design import load_geometry
from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_device import assemble_terms, impedance_at, direct
from simulation.mom_global_pngf import Store, build


class GlobalPNGFTests(unittest.TestCase):
    def test_paper_uses_every_frequency_slot(self):
        from optimization.mom_search import SearchConfig, search_mom
        from unittest.mock import Mock
        frequencies = tuple(range(1, 25))
        with patch('optimization.mom_search.PixelTopology.from_layout'), \
                patch('optimization.mom_search.PixelNetwork'), \
                patch('optimization.mom_search.search'), \
                patch('optimization.mom_search.ThreadPoolExecutor') as pool:
            search_mom(Mock(), frequencies, None, SearchConfig(enhancement='paper_ga'))
            self.assertEqual(pool.call_args.kwargs['max_workers'], len(frequencies))
            pool.return_value.__exit__.assert_called_once()
            pool.reset_mock()
            search_mom(Mock(), frequencies, None, SearchConfig(enhancement='tabu'))
            pool.assert_not_called()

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
                with ThreadPoolExecutor(len(frequencies)) as network.frequency_pool:
                    np.testing.assert_allclose(network.evaluate_mask(mask), expected, rtol=0, atol=1e-10)
                network.accept(proposal)
                np.testing.assert_allclose([s.scattering for s in network.states], expected, rtol=0, atol=1e-10)
                with self.assertRaisesRegex(ValueError, 'no longer matches'):
                    network.accept(proposal)
            del state, network, store
