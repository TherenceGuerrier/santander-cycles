import unittest
import pandas as pd
from src.network import balances


class NetworkTests(unittest.TestCase):
    def test_transfers_cancel(self):
        routes = pd.DataFrame(dict(origin_id=[0, 1], destination_id=[1, 2], bikes=[5, 5]))
        self.assertEqual(balances(routes).tolist(), [5, 0, -5])
