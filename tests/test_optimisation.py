import unittest
import numpy as np
from src.optimisation import solve, solve_limited


class FlowTests(unittest.TestCase):
    def test_cheaper_indirect_path(self):
        flow = solve([4, 0, -4], [0, 1, 0], [1, 2, 2], [1, 1, 3])
        self.assertEqual(flow.tolist(), [4, 4, 0])

    def test_unbalanced(self):
        with self.assertRaises(ValueError):
            solve([2, -1], [0], [1], [1])

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            solve([1, -1], [1], [0], [1])


class LimitTests(unittest.TestCase):
    # Three stations in a line, 1 km apart, with links both ways.
    u, v, km = np.array([0, 1, 1, 2]), np.array([1, 0, 2, 1]), np.ones(4)

    def limited(self, target, lower, upper):
        flow, net = solve_limited(target, lower, upper, self.u, self.v, self.km)
        return net.tolist(), float(flow @ self.km)

    def test_loose_limits_match_original_solver(self):
        net, km = self.limited([4, 0, -4], [-9] * 3, [9] * 3)
        self.assertEqual(net, [4, 0, -4])
        self.assertEqual(km, solve([4, 0, -4], self.u, self.v, self.km) @ self.km)

    def test_cannot_take_more_than_stock(self):
        self.assertEqual(self.limited([4, 0, -4], [-9] * 3, [3, 0, 9])[0], [3, 0, -3])

    def test_cannot_overfill_docks(self):
        self.assertEqual(self.limited([4, 0, -4], [0, 0, -1], [9] * 3)[0], [1, 0, -1])

    def test_unbalanced_target(self):
        with self.assertRaises(ValueError):
            self.limited([4, 0, -3], [-9] * 3, [9] * 3)
