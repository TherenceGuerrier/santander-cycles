"""Audit the published CSVs and run a rolling forecast without external data."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.network import balances
from src.optimisation import solve
from src.forecasting import backtest

OUT = Path(__file__).resolve().parent / "outputs"


def audit():
    s = pd.read_csv(OUT / "simulation_results.csv", parse_dates=["date"])
    routes = pd.read_csv(OUT / "optimal_network_routes.csv")
    methods = pd.read_csv(OUT / "algorithm_comparison.csv").set_index("Algorithm")
    formulations = pd.read_csv(OUT / "formulation_comparison.csv")
    expected = pd.MultiIndex.from_product([pd.date_range("2025-06-01", periods=15),
                                           ["Morning", "Afternoon", "Evening"]])
    indexed = s.set_index(["date", "period"])
    if not indexed.index.is_unique or len(s) != len(expected) or len(expected.difference(indexed.index)):
        raise ValueError("Unexpected scenario grid")
    diff = s.greedy_cost - s.optimal_cost
    np.testing.assert_allclose(diff, s.distance_saved)
    np.testing.assert_allclose(100 * diff / s.greedy_cost, s.improvement)
    np.testing.assert_allclose(s.optimal_cost / s.bikes, s.cost_per_bike)
    if (diff < -1e-6).any():
        raise ValueError("Optimal cost exceeds greedy")
    example = indexed.loc[(pd.Timestamp("2025-06-11"), "Morning")]
    np.testing.assert_allclose(routes.bikes * routes.distance_km, routes.bike_km)
    np.testing.assert_allclose(routes.bike_km.sum(), example.optimal_cost)
    np.testing.assert_allclose(formulations["Optimal cost"], example.optimal_cost)
    np.testing.assert_allclose(methods.loc[["Greedy", "Linear Programming"], "Total Bike-Km"],
                               [example.greedy_cost, example.optimal_cost])
    b = balances(routes)
    np.testing.assert_equal(b[b > 0].sum(), float(example.bikes))
    # Only the active arcs were exported. This checks consistency on that subset.
    x = solve(b, routes.origin_id, routes.destination_id, routes.distance_km)
    np.testing.assert_allclose(x @ routes.distance_km, example.optimal_cost)
    daily = s.groupby("date")[["optimal_cost", "greedy_cost"]].sum().to_numpy()
    sample = np.random.default_rng(42).integers(len(daily), size=(10000, len(daily)))
    opt, greedy = daily[sample].sum(axis=1).T
    lo, hi = np.percentile(100 * (1 - opt / greedy), [2.5, 97.5])
    print(f"{len(s)} windows | {diff.sum():,.2f} bike-km saved "
          f"({100 * diff.sum()/s.greedy_cost.sum():.2f}%) | day bootstrap 95%: {lo:.2f}% to {hi:.2f}%")
    return s


if __name__ == "__main__":
    predictions = backtest(audit())
    predictions.to_csv(OUT / "forecast_backtest.csv", index=False)
    print("Mean absolute error (bikes per window)")
    print(predictions.groupby("model").absolute_error.mean().sort_values().round(1))
