import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from geometry.pixel_design import load_geometry
from geometry.mom_layout import build_layout
from optimization.mom_search import SearchConfig, assess, multistart, search, search_mom
from optimization.pixel_topology import PixelTopology
from optimization.random_seed import make_seed, make_distributed_seed, make_independent_seed
from optimization.regional_moves import RegionalMoves
from optimization.mom_pixel_updates import PixelNetwork
from optimization.genetic import Population
from simulation.mom_device import assemble_terms, direct, impedance_at
from simulation.mom_global_pngf import Store, build


FREQS = (.5, 8., 10., 20.)
CELLS = ((1, 2), (1, 4))
TOPO = PixelTopology((5, 7), (14,), (20,))


def base_mask():
    mask = np.zeros(TOPO.shape, bool)
    mask[2] = True
    return mask


def sample_s(worst):
    s = np.zeros((4, 2, 2), complex)
    s[:, 0, 0] = 10**(-18/20)
    s[:2, 1, 0] = 10**(-1/20)
    s[2:, 1, 0] = 10**(worst/20)
    return s


class SyntheticOracle:
    def __init__(self, mask):
        self.mask = mask.copy()
        self.previews = []

    def current_result(self):
        a, b = (self.mask[cell] for cell in CELLS)
        return sample_s({(False, False): -24, (True, False): -23,
                         (False, True): -23.5, (True, True): -29}[a, b])

    def propose_flip(self, row, col):
        self.previews.append((row, col))
        nxt = SyntheticOracle(self.mask)
        nxt.mask[row, col] ^= True
        return nxt.mask, nxt.current_result()

    @staticmethod
    def result(trial):
        return trial[1]

    def accept(self, trial):
        self.mask = trial[0]


class TopologyAndSearchTests(unittest.TestCase):
    def test_direct_genetic_skips_greedy_even_without_plateau_switch(self):
        class Oracle(SyntheticOracle):
            def evaluate_mask(self, mask):
                return SyntheticOracle(mask).current_result()

        alternative = base_mask()
        for cell in CELLS:
            alternative[cell] = True
        cfg = SearchConfig(enhancement='genetic', genetic_on_stall=False, evaluation_budget=5)
        result = search(Oracle(base_mask()), TOPO, FREQS, cfg, CELLS, genetic_seeds=[alternative])
        self.assertEqual(result['genetic_trigger'], 'direct_genetic')
        self.assertEqual(result['history'][0]['phase'], 'genetic')
        self.assertFalse(any(row['phase'] == 'greedy' for row in result['history']))
        self.assertLessEqual(result['evaluations'], 5)
        self.assertAlmostEqual(result['best']['worst_stop_s21_db'], -29)

    def test_population_preserves_diversity_and_relocates_both_add_and_remove(self):
        mask = np.zeros((12, 12), bool)
        mask[4:8, 4:8] = True
        pop = Population(mask.shape, tuple(np.ndindex(mask.shape)), np.random.default_rng(8), 3)
        pop.offer(mask, (1, 1.))
        close = mask.copy()
        close[4, 4] = False
        pop.offer(close, (1, 2.))
        different = ~mask
        pop.offer(different, (1, 4.))
        close2 = mask.copy()
        close2[4, 5] = False
        pop.offer(close2, (1, 3.))
        self.assertTrue(any(np.array_equal(m, mask) for _, m in pop.members))
        self.assertTrue(any(np.array_equal(m, different) for _, m in pop.members))
        moved = [pop.replacement(mask) for _ in range(20)]
        self.assertTrue(any(np.any(m & ~mask) and np.any(mask & ~m) for m in moved))

    def test_hybrid_alternates_batches_and_refines_with_one_total_budget(self):
        class Oracle(SyntheticOracle):
            def evaluate_mask(self, mask):
                return sample_s(-24-.01*int(mask.sum()))

            def current_result(self):
                return self.evaluate_mask(self.mask)

            def propose_flip(self, row, col):
                mask = self.mask.copy()
                mask[row, col] ^= True
                return mask, self.evaluate_mask(mask)

        cfg = SearchConfig(seed=12, enhancement='none', evaluation_budget=18,
                           genetic_on_stall=True, genetic_patience=1, genetic_trials=2,
                           refinement_trials=4)
        result = search(Oracle(base_mask()), TOPO, FREQS, cfg, tuple((1, c) for c in range(7)))
        self.assertLessEqual(result['evaluations'], cfg.evaluation_budget)
        self.assertGreater(result['refinement_evaluations'], 0)
        self.assertGreater(result['genetic_rounds'], 1)
        distance = result['population_min_pixel_distance']
        self.assertTrue(distance is None or isinstance(distance, int))
        self.assertNotEqual(result['stop_reason'], 'genetic_budget')
        self.assertEqual(result['evaluations'],
                         sum(t['phase'] == 'greedy' for t in result['history']) +
                         result['genetic_evaluations'] + result['refinement_evaluations'])
        self.assertTrue(TOPO.inspect(result['best_mask']).valid)

    def test_lowband_first_switches_then_locks_lowband(self):
        ghz = (.5, 4., 8., 10., 20.)

        class Oracle(SyntheticOracle):
            def current_result(self):
                a, b = (bool(self.mask[c]) for c in CELLS)
                s = np.zeros((5, 2, 2), complex)
                low = -16 if a and not b else -10
                s[:, 0, 0] = 10**(low/20)
                s[:3, 1, 0] = 10**(-1/20)
                s[3:, 1, 0] = 10**((-30 if b else -12)/20)
                return s

            def propose_flip(self, row, col):
                next_state = Oracle(self.mask)
                next_state.mask[row, col] ^= True
                return next_state.mask, next_state.current_result()

        cfg = SearchConfig(seed=1, lowband_first=True, enhancement='none', evaluation_budget=20)
        result = search(Oracle(base_mask()), TOPO, ghz, cfg, CELLS)
        self.assertTrue(result['best']['lowband_feasible'])
        self.assertEqual(result['best']['objective_stage'], 'fullband')
        self.assertTrue(result['best_mask'][CELLS[0]])
        self.assertFalse(result['best_mask'][CELLS[1]])
        self.assertTrue(any(t.get('guard_rejection') for t in result['history']))
        accepted = [t['candidate']['objective_stage'] for t in result['history'] if t['accepted']]
        self.assertEqual(accepted, ['fullband'])

    def test_independent_start_is_reproducible_and_connected(self):
        layout = build_layout(load_geometry())
        a, topology, attempt, count = make_independent_seed(layout, 20261118)
        b, _, repeated, _ = make_independent_seed(layout, 20261118)
        self.assertTrue(topology.valid)
        self.assertEqual(topology.singletons, 0)
        self.assertGreater(topology.floating_islands, 0)
        self.assertEqual(attempt, repeated)
        self.assertFalse(a[25].all())
        rng = np.random.default_rng(20261118)
        for _ in range(attempt):
            drawn = rng.random(layout.shape) < .58
        self.assertEqual(int(drawn.sum()), count)
        self.assertTrue(np.all(a[drawn]))
        np.testing.assert_array_equal(a, b)

    def test_distributed_seeds_and_persistent_region_rotation(self):
        layout = build_layout(load_geometry())
        a, topo = make_distributed_seed(layout, 12)
        b, _ = make_distributed_seed(layout, 41)
        self.assertTrue(topo.valid and not topo.floating_islands)
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(all(tile.sum() >= 4 for row in np.array_split(a, 5)
                            for tile in np.array_split(row, 5, axis=1)))
        plan = RegionalMoves(layout.shape, tuple(np.ndindex(layout.shape)))
        rng = np.random.default_rng(4)
        starts = [plan.region(next(plan.sweep(rng))[0]) for _ in range(25)]
        self.assertEqual(len(set(starts)), 25)

    def test_group_can_cross_a_single_flip_barrier(self):
        cells = ((1, 2), (1, 3))

        class GroupOracle(SyntheticOracle):
            def current_result(self):
                n = sum(int(self.mask[c]) for c in cells)
                return sample_s((-24, -23, -29)[n])

            def propose_group(self, move):
                nxt = GroupOracle(self.mask)
                for c in move:
                    nxt.mask[c] ^= True
                return nxt.mask, nxt.current_result()

            def propose_flip(self, row, col):
                return self.propose_group(((row, col),))

        cfg = SearchConfig(seed=4, enhancement='none', evaluation_budget=20)
        single = search(GroupOracle(base_mask()), TOPO, FREQS, cfg, cells)
        group = search(GroupOracle(base_mask()), TOPO, FREQS, replace(cfg, regional_groups=True), cells)
        self.assertAlmostEqual(single['best']['worst_stop_s21_db'], -24)
        self.assertAlmostEqual(group['best']['worst_stop_s21_db'], -29)
        self.assertTrue(any(r['accepted'] and r['size'] == 2 for r in group['history']))

    def test_matching_focus_refuses_to_trade_away_s21(self):
        ghz = (.5, 4., 8., 10., 20.)

        class Oracle(SyntheticOracle):
            def current_result(self):
                a, b = (bool(self.mask[c]) for c in CELLS)
                s = np.zeros((5, 2, 2), complex)
                s[:3, 0, 0] = 10**(-(6+4*a+2*b)/20)
                s[:3, 1, 0] = 10**(-(2+.6*a)/20)
                s[3:, 1, 0] = 10**(-12/20)
                return s

            def propose_flip(self, row, col):
                new = Oracle(self.mask)
                new.mask[row, col] ^= True
                return new.mask, new.current_result()

        cfg = SearchConfig(matching_focus=True, enhancement='none', evaluation_budget=15)
        result = search(Oracle(base_mask()), TOPO, ghz, cfg, CELLS)
        self.assertFalse(result['best_mask'][CELLS[0]])
        self.assertTrue(result['best_mask'][CELLS[1]])
        self.assertAlmostEqual(result['best']['worst_pass_s21_db'], -2.)
        self.assertAlmostEqual(result['guard_limits']['min_pass_s21_db'], -2.25)
        self.assertTrue(any(row['guard_rejection'] and not row['accepted'] for row in result['history']))

    def test_stalled_search_runs_genetic_population_and_respects_budget(self):
        class Plateau(SyntheticOracle):
            def evaluate_mask(self, mask):
                return SyntheticOracle(mask).current_result()

        cfg = SearchConfig(seed=5, enhancement='none', evaluation_budget=6,
                           genetic_on_stall=True, genetic_patience=1, genetic_trials=3)
        alt = base_mask()
        for cell in CELLS:
            alt[cell] = True
        result = search(Plateau(base_mask()), TOPO, FREQS, cfg, CELLS, genetic_seeds=[alt])
        self.assertEqual(result['genetic_trigger'], 'bottleneck_plateau')
        self.assertLessEqual(result['evaluations'], cfg.evaluation_budget)
        self.assertGreater(cfg.evaluation_budget, result['genetic_evaluations'])
        self.assertTrue(any(r['phase'] == 'genetic' and r['accepted'] for r in result['history']))
        self.assertAlmostEqual(result['best']['worst_stop_s21_db'], -29.)
        self.assertTrue(TOPO.inspect(result['final_mask']).valid)

    def test_random_seed_reaches_both_outer_regions_without_islands(self):
        layout = build_layout(load_geometry())
        masks = []
        for seed in (2, 17, 20261118):
            mask, topology = make_seed(layout, seed)
            masks.append(mask)
            self.assertTrue(topology.valid)
            self.assertEqual(topology.floating_islands, 0)
            self.assertTrue(mask[:17].any() and mask[-17:].any())
            np.testing.assert_array_equal(mask, make_seed(layout, seed)[0])
        self.assertFalse(np.array_equal(masks[0], masks[1]))

    def test_edge_connected_routes_and_island_penalty(self):
        mask = base_mask()
        mask[1, 3] = True
        mask[0, 2] = True  # diagonal-only contact to (1, 3)
        self.assertEqual(TOPO.inspect(mask).singletons, 1)
        mask[0, 1] = True
        topo = TOPO.inspect(mask)
        self.assertTrue(topo.valid)
        self.assertEqual((topo.floating_islands, topo.floating_pixels), (1, 2))
        self.assertAlmostEqual(assess(FREQS, sample_s(-25), topo, .7)['island_penalty'], .7)
        mask[2, 4] = False
        self.assertFalse(TOPO.inspect(mask).connected)

    def test_tabu_escapes_local_minimum_and_rejects_reverse(self):
        oracle = SyntheticOracle(base_mask())
        cfg = SearchConfig(seed=4, escape_steps=3, evaluation_budget=50)
        cells = CELLS + ((2, 3), (0, 0))
        greedy = search(oracle, TOPO, FREQS, replace(cfg, enhancement='none'), cells)
        self.assertAlmostEqual(greedy['best']['worst_stop_s21_db'], -24)
        self.assertNotIn((2, 3), oracle.previews)
        self.assertNotIn((0, 0), oracle.previews)
        result = search(SyntheticOracle(base_mask()), TOPO, FREQS, cfg, cells)
        self.assertAlmostEqual(result['best']['worst_stop_s21_db'], -29)
        accepted = [x for x in result['history'] if x['accepted']]
        self.assertEqual(accepted[0]['phase'], 'tabu')
        self.assertFalse(accepted[0]['new_best'])
        self.assertTrue(any(t['tabu'] and not t['accepted'] for t in result['history']))

    def test_history_best_survives_worse_last_state_and_restarts(self):
        cfg = SearchConfig(seed=5, enhancement='anneal', temperature=100, escape_steps=1)
        a = search(SyntheticOracle(base_mask()), TOPO, FREQS, cfg, CELLS)
        b = search(SyntheticOracle(base_mask()), TOPO, FREQS, cfg, CELLS)
        self.assertEqual(a['history'], b['history'])
        self.assertLess(a['best']['rank'], a['final']['rank'])
        np.testing.assert_array_equal(a['best_mask'], base_mask())
        result = multistart(SyntheticOracle, TOPO, iter(FREQS),
                            [(base_mask(), cfg), (base_mask(), replace(cfg, seed=6, enhancement='tabu',
                                                                       escape_steps=3))], CELLS)
        self.assertEqual(len(result['runs']), 2)
        self.assertAlmostEqual(result['best_run']['best']['worst_stop_s21_db'], -29)

    def test_miniature_mom_search_returns_directly_verifiable_best(self):
        g = load_geometry()
        g.update(columns_x=5, rows_y=5)
        g['optimization_region'] = dict(x_min=0, x_max=5*g['pixel_size'],
                                      y_min=-2.5*g['pixel_size'], y_max=2.5*g['pixel_size'])
        mask = np.zeros((5, 5), bool)
        mask[2] = True
        with tempfile.TemporaryDirectory() as out:
            build(out, g)
            store = Store(out, g)
            cfg = SearchConfig(enhancement='none', evaluation_budget=4)
            checkpoint = Path(out) / 'best.npz'
            result = search_mom(store, FREQS, mask, cfg, ((1, 1), (1, 3), (2, 2)), checkpoint)
            self.assertGreater(result['evaluations'], 0)
            self.assertGreater(result['topology_rejections'], 0)
            self.assertTrue(PixelTopology.from_layout(store.layout).inspect(result['best_mask']).valid)
            terms = assemble_terms(store.layout, g, store.layout.branches(result['best_mask']))
            active = np.ones(len(terms[2]), bool)
            expected = [direct(impedance_at(terms, f*1e9), active, store.ref) for f in FREQS]
            np.testing.assert_allclose(result['best_scattering'], expected, rtol=0, atol=1e-10)
            with np.load(checkpoint, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['mask'], result['best_mask'])
                np.testing.assert_allclose(saved['scattering'], expected, rtol=0, atol=1e-10)
            net = PixelNetwork(store, [f*1e9 for f in FREQS], mask)
            for _ in range(2):  # grouped addition, then grouped removal
                trial = net.propose_group(((1, 1), (1, 2)))
                terms = assemble_terms(store.layout, g, store.layout.branches(trial[0]))
                active = np.ones(len(terms[2]), bool)
                direct_s = [direct(impedance_at(terms, f*1e9), active, store.ref) for f in FREQS]
                np.testing.assert_allclose(net.result(trial), direct_s, rtol=0, atol=1e-10)
                net.accept(trial)
            hybrid = search_mom(store, FREQS, mask, SearchConfig(
                evaluation_budget=16, genetic_on_stall=True, genetic_patience=1,
                genetic_trials=2, refinement_trials=3), cells=((1, 1), (1, 2), (1, 3), (3, 2)))
            self.assertLessEqual(hybrid['evaluations'], 16)
            terms = assemble_terms(store.layout, g, store.layout.branches(hybrid['best_mask']))
            active = np.ones(len(terms[2]), bool)
            expected = [direct(impedance_at(terms, f*1e9), active, store.ref) for f in FREQS]
            np.testing.assert_allclose(hybrid['best_scattering'], expected, rtol=0, atol=1e-10)
            del net, store
