"""Do the four-week plans still work once stations have docks?

Bikes are moved before each window, so a station can't give up more bikes than
it holds or receive more than its free docks. Trip data has no stock levels, so
every station is assumed to start each window at the same fill level.
Run validate_cached.py first, since it saves the forecasts used here.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from predictive_rebalancing import equivalent_graph, integer_plan
from src.optimisation import solve, solve_limited

DATA = Path("data/processed")
OUT = Path("outputs/validation")
FILLS = (30, 50, 70)
SCALE = 0.75


def beyond_limits(stock, capacity):
    """Bikes that would push a station below empty or above full."""
    return int(np.maximum(-stock, 0).sum() + np.maximum(stock - capacity, 0).sum())


def main():
    source = DATA / "validation_predictions.csv"
    if not source.exists():
        raise SystemExit("Run validate_cached.py first to save the forecasts.")
    pred = pd.read_csv(source)
    stations = pd.read_csv(DATA / "stations_final.csv").sort_values("node_id")
    capacity = stations.capacity.to_numpy(dtype=int)
    cost = np.load(DATA / "cost_matrix.npy")
    np.testing.assert_array_equal(stations.node_id, np.arange(len(cost)))
    u, v, km = equivalent_graph(cost)
    groups = pred.groupby(["date", "period"])
    rows = []
    for i, ((date, period), g) in enumerate(groups, 1):
        g = g.sort_values("node_id")
        np.testing.assert_array_equal(g.node_id, np.arange(len(cost)))
        actual = g.balance.to_numpy(dtype=int)
        before = np.abs(actual).sum() / 2
        for method in ("Forest", "Last week"):
            target = integer_plan(g[method].to_numpy() * SCALE)
            free = solve(target, u, v, km) if target.any() else np.zeros(len(u), dtype=int)
            for fill in FILLS:
                stock = np.rint(capacity * fill / 100).astype(int)
                flow, net = solve_limited(target, stock - capacity, stock, u, v, km)
                broken = int(((target > stock) | (target < stock - capacity)).sum())
                for name, plan, distance in (("No limits", target, free @ km),
                                             ("Dock limits", net, flow @ km)):
                    rows.append((date, period, method, fill, name, before,
                                 before - np.abs(actual - plan).sum() / 2,
                                 int(plan.clip(min=0).sum()), distance,
                                 broken if name == "No limits" else 0,
                                 beyond_limits(stock + actual, capacity),
                                 beyond_limits(stock - net + actual, capacity)
                                 if name == "Dock limits" else np.nan))
        if i % 12 == 0:
            print(f"{i}/{len(groups)} windows", flush=True)
    detail = pd.DataFrame(rows, columns=[
        "date", "period", "method", "fill_pct", "plan", "before", "resolved", "moved",
        "bike_km", "stations_over_limit", "beyond_no_plan", "beyond_with_plan"])
    keys = ["method", "fill_pct", "plan"]
    summary = detail.groupby(keys)[detail.columns[5:].tolist()].sum(min_count=1)
    summary.insert(2, "resolved_pct", 100 * summary.resolved / summary.before)
    detail.to_csv(OUT / "dock_limits_windows.csv", index=False)
    summary.to_csv(OUT / "dock_limits_summary.csv")
    print(summary.drop(columns="before").round(1).to_string())


if __name__ == "__main__":
    main()
