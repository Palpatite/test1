import unittest
from geometry.pixel_design import load_geometry, initial_grid, flip_group
from optimization.objective import score


class Basics(unittest.TestCase):
    def test_geometry_and_flip(self):
        g = load_geometry(); a = initial_grid(g)
        self.assertEqual((len(a), len(a[0])), (51, 50))
        b = flip_group(a, 0, 0, 5)
        self.assertEqual(sum(a[y][x] != b[y][x] for y in range(51) for x in range(50)), 25)
        self.assertEqual(flip_group(b, 0, 0, 5), a)

    def test_score_and_coverage(self):
        edge = [(0.5, -15, -1.5), (8, -15, -1.5), (10, 0, -20), (20, 0, -35)]
        result = score(edge + [(9, 0, 0)])
        self.assertTrue(result['feasible'])
        self.assertEqual(result['score'], 0)
        self.assertEqual((result['pass_points'], result['stop_points']), (2, 2))
        for i, bad in [(1, (8, -14, -1.5)), (1, (8, -15, -1.6)), (2, (10, 0, -19))]:
            candidate = edge.copy()
            candidate[i] = bad
            self.assertGreater(score(candidate)['score'], 0)
        for i in range(len(edge)):
            with self.assertRaisesRegex(ValueError, 'endpoints'):
                score(edge[:i] + edge[i+1:])

    def test_score_rewards_worst_stopband_point_after_feasibility(self):
        band = [(0.5, -15, -1.5), (8, -15, -1.5)]
        a = score(band + [(10, 0, -31), (16, 0, -26), (20, 0, -30)])
        b = score(band + [(10, 0, -70), (16, 0, -24), (20, 0, -65)])
        fail = score([(0.5, -14, -1.5), band[1], (10, 0, -70), (20, 0, -65)])
        self.assertEqual(a['worst_stop_attenuation_db'], 26)
        self.assertLess(a['score'], b['score'])
        self.assertLess(b['score'], fail['score'])

if __name__ == '__main__': unittest.main()
