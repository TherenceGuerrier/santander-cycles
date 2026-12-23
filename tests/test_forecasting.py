import unittest
import pandas as pd
from src.forecasting import backtest
from main import OUT, audit


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(OUT / "simulation_results.csv", parse_dates=["date"])

    def test_export_and_count(self):
        self.assertEqual(len(backtest(audit())), 72)

    def test_no_lookahead(self):
        base = backtest(self.data)
        for date in base.date.unique():
            changed = self.data.copy()
            changed.loc[changed.date >= date, "bikes"] += 10000
            new = backtest(changed)
            pd.testing.assert_series_equal(base.forecast[base.date == date],
                                           new.forecast[new.date == date])

    def test_missing_window(self):
        with self.assertRaises(ValueError):
            backtest(self.data.iloc[1:])

    def test_weekly_lag(self):
        result = backtest(self.data)
        actual = self.data.set_index(["date", "period"]).bikes
        for row in result[result.model == "Last week"].itertuples():
            self.assertEqual(row.forecast, actual.loc[row.date - pd.Timedelta(days=7), row.period])
