"""Tests of discrete LC changes, coupled solves and reversible state."""
import json
from unittest import TestCase, skipUnless

import numpy as np

from geometry.tunable_lc import ELEMENTS, variant
from optimization.lc_moves import ResonatorMoves
from simulation.hybrid_pngf import CACHE, response
from simulation.hybrid_search_model import HybridModel, TunableNetwork
from simulation.tunable_pngf import EXTRA, TunableTable, extend


class ConstraintTest(TestCase):
    def test_constraint_port_signs_and_reciprocity(self):
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(3)
        z = rng.normal(size=(11,11)) + 1j*rng.normal(size=(11,11))
        z += z.T + np.eye(11)*12
        ff, fd = z[:7,:7], z[:7,7:]
        rows = np.array([2,4,5])
        extra, err = extend(ff, fd, 50, rows, np)
        self.assertLess(err, 1e-10)
        inv = np.linalg.inv(ff)
        full = np.block([[np.eye(2)-100*inv[:2,:2], np.sqrt(50)*inv[:2]@fd],
                         [-2*np.sqrt(50)*fd.T@inv[:,:2], z[7:,7:]-fd.T@inv@fd]])
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            np.save(p/'base.npy', full)
            np.save(p/'constraints.npy', extra)
            table = TunableTable(p/'base.npy', p/'constraints.npy')
            for disabled in ([],[1],[0,1,2]):
                active = np.delete(np.arange(11),rows[disabled])
                expected = np.eye(2)-100*np.linalg.inv(z[np.ix_(active,active)])[:2,:2]
                ids = np.array([2,1,3,0]+[k+4 for k in disabled])
                np.testing.assert_allclose(response(table,ids), expected,atol=1e-10)
            del table

    def test_schedule_includes_both_sides(self):
        moves = ResonatorMoves(np.random.default_rng(42))
        stream = list(moves.interleave([((4,5),)]*120, ()))
        singles = {m[0][1] for m in stream if m[0][0]==-1 and len(m)==1}
        self.assertEqual(singles, set(ELEMENTS))
        self.assertTrue(any(len(m)>1 for m in stream))


@skipUnless((EXTRA/'direct_check.json').exists() and (EXTRA/'schur_20000000000.npy').exists(),
            'requires local verified tunable resonator cache')
class RealResonatorTest(TestCase):
    def test_commit_restore_and_checkpoint(self):
        meta = json.loads((CACHE/'manifest.json').read_text())
        settings = meta['model_settings']
        g = meta['geometry']
        store = HybridModel(settings).open_store(CACHE,g)
        store.enable_tuning()
        oracle = TunableNetwork(store,[4e9],store.start)
        initial = oracle.current_result().copy()
        elements = (14, 79)
        trial = oracle.propose_lc(elements)
        self.assertFalse(store.selected)
        np.testing.assert_array_equal(oracle.current_result(),initial)
        oracle.accept(trial)
        self.assertGreater(abs(oracle.current_result()-initial).max(),1e-6)
        np.testing.assert_array_equal(oracle.mask,store.start)
        np.testing.assert_allclose(oracle.evaluate_mask(oracle.mask),oracle.current_result(),atol=2e-6)
        saved = store.checkpoint_geometry['model_settings']
        self.assertEqual(saved,variant(settings,elements))
        self.assertEqual(len(saved['lc_mm']),137)
        self.assertEqual(HybridModel(saved).open_store(CACHE,g).selected,elements)
        oracle.accept(oracle.propose_lc(elements))
        self.assertFalse(store.selected)
        np.testing.assert_allclose(oracle.current_result(),initial,atol=2e-6)
        self.assertEqual(store.settings['lc_mm'],settings['lc_mm'])
