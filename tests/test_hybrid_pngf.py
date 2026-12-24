"""Hybrid model guards, frozen geometry, actual cache and desktop round trip."""
import json
import os
import unittest

import numpy as np

from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import SearchConfig, assess, protection_limits, violates_protection
from optimization.pixel_topology import TopologyResult
from simulation.hybrid_pngf import CACHE, plan, response
from simulation.hybrid_search_model import HybridModel, HybridStore, RESULTS, SEED, TARGET


class ProtectionTest(unittest.TestCase):
    def test_exact_four_ghz_and_optional_guard(self):
        freq = plan()
        self.assertEqual(len(freq), 32)
        cfg = SearchConfig(target=TARGET, lc_pass_priority=True)
        # Unit-test fixture for the scoring function only.
        s = np.full((len(freq), 2, 2), .1, complex)
        topo = TopologyResult(True, 0, 0, 0)
        def metrics():
            return assess(freq, s, topo, 0, target=TARGET, lc_pass_priority=True)
        initial = metrics()
        limits = protection_limits(initial, cfg)
        self.assertFalse(violates_protection(initial, cfg, limits))
        s[freq.index(4), 1, 0] = .11
        self.assertTrue(violates_protection(metrics(), cfg, limits))
        with self.assertRaises(ValueError):
            protection_limits(metrics(), cfg)
        self.assertIsNone(protection_limits(metrics(), SearchConfig(target=TARGET)))
        s[freq.index(4), 1, 0] = .09
        s[freq.index(3.8), 1, 0] = .2
        self.assertFalse(violates_protection(metrics(), cfg, limits))
        s[np.logical_and(np.array(freq) >= 7.125, np.array(freq) <= 8.4), 1, 0] = .9
        self.assertLess(metrics()['total'], initial['total'])
        i = np.array(freq) != 4
        with self.assertRaises(ValueError):
            assess(np.array(freq)[i], s[i], topo, 0, target=TARGET, lc_pass_priority=True)


@unittest.skipUnless((CACHE/'manifest.json').exists(), 'requires local twin-LC geometry')
class HybridCacheTest(unittest.TestCase):
    def setUp(self):
        meta = json.loads((CACHE/'manifest.json').read_text(encoding='utf-8'))
        self.model = HybridModel(meta['model_settings'])
        self.g = meta['geometry']
        self.store = HybridStore(CACHE, self.g, self.model.settings)

    def test_reserved_and_capacitive_taps(self):
        topology = self.model.topology(self.g)
        m = self.store.start
        self.assertTrue(topology.inspect(m).valid)
        self.assertEqual(len(topology.contact_groups), 2)
        self.assertEqual(len(topology.empty_cells), 182)
        self.assertEqual(len(self.model.locked_cells(self.g)), 4)
        for i in topology.required_taps + topology.empty_cells[:1]:
            changed = m.copy()
            changed.flat[i] ^= True
            self.assertFalse(topology.inspect(changed).valid)

    @unittest.skipUnless((CACHE/'schur_4000000000.npy').exists(), 'requires actual 4 GHz table')
    def test_low_rank_preview_commit_and_reversal(self):
        st = self.store
        oracle = PixelNetwork(st, [4e9], st.start)
        first = oracle.current_result().copy()
        for _ in range(2):
            trial = oracle.propose_flip(21, 0)
            direct = response(st.port_table(4e9), st.ids(trial[0]))
            np.testing.assert_allclose(oracle.result(trial)[0], direct, atol=1e-7)
            oracle.accept(trial)
            np.testing.assert_allclose(oracle.current_result()[0], direct, atol=1e-7)
        np.testing.assert_allclose(first, oracle.current_result(), atol=1e-7)

    @unittest.skipUnless(SEED.exists(), 'requires verified seed')
    def test_seed_in_desktop(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PySide6.QtWidgets import QApplication
        from desktop.app import MainWindow
        app = QApplication.instance() or QApplication([])
        window = MainWindow(self.g)
        try:
            window._set_initial_grid(SEED)
            app.processEvents()
            self.assertIsNone(window.worker)
            self.assertEqual(window.target, TARGET)
            self.assertEqual(window.result_root, RESULTS)
            self.assertEqual(window._search_frequencies(), plan())
            self.assertTrue(window.lc_priority.isChecked())
            self.assertEqual(window._path_choice(), 'connected')
            self.assertEqual(len(window.boards[1].bv_items), 13)
            self.assertIsNotNone(window.preview_response)
            self.assertEqual(window.preview_response.source, 'PEEC 直接求解')
            with window.model.open_store(CACHE, self.g) as store:
                np.testing.assert_array_equal(store.start, window.preview_mask)
            window.model.check_cache(self.g)
        finally:
            window.close()
