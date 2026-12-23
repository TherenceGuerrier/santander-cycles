import unittest
from src.optimisation import solve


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
