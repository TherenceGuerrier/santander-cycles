import unittest
import numpy as np
from src.trucks import route


class TruckTests(unittest.TestCase):
    def setUp(self):
        # Four stations in a line, 10 minutes apart.
        x = np.arange(4) * 10.0
        self.minutes = np.abs(x[:, None] - x)

    def run_route(self, plan, capacity=20, shift=120):
        plan = np.array(plan)
        return route(plan, self.minutes, capacity, shift, stop=3, per_bike=0.5), plan

    def test_finishes_a_simple_plan(self):
        stops, left = self.run_route([5, -5, 0, 0])
        self.assertEqual(stops, [(0, 5), (1, -5)])
        self.assertFalse(left.any())

    def test_never_exceeds_capacity_and_ends_empty(self):
        stops, _ = self.run_route([30, -10, 12, -32], capacity=8, shift=300)
        load = np.cumsum([bikes for _, bikes in stops])
        self.assertTrue(((load >= 0) & (load <= 8)).all())
        self.assertEqual(load[-1], 0)

    def test_stays_put_if_shift_is_too_short(self):
        stops, left = self.run_route([5, 0, 0, -5], shift=20)
        self.assertEqual(stops, [])
        self.assertEqual(left.tolist(), [5, 0, 0, -5])

    def test_respects_shift(self):
        plan = [15, -9, 20, -26]
        stops, _ = self.run_route(plan, capacity=10, shift=70)
        nodes = [node for node, _ in stops]
        time = sum(self.minutes[a, b] for a, b in zip(nodes, nodes[1:]))
        time += sum(3 + 0.5 * abs(bikes) for _, bikes in stops)
        self.assertTrue(stops)
        self.assertLessEqual(time, 70)
