"""How many trucks would it take to carry out the dock-limited plans?

Every truck follows a greedy route within a fixed shift before each window.
Trucks are added one at a time, so one run covers every fleet size.
The settings below are assumptions, not TfL figures.
Run validate_cached.py first, since it saves the forecasts used here.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from predictive_rebalancing import equivalent_graph, integer_plan
from src.optimisation import solve_limited
from src.trucks import route

DATA = Path("data/processed")
OUT = Path("outputs/validation")
SCALE = 0.75        # Share of the forecast to act on
FILL = 0.50         # Starting stock as a share of docks
CAPACITY = 20       # Bikes per truck
SHIFT = 120         # Minutes per truck before each window
SPEED = 15          # Average km/h in traffic
STOP = 3            # Minutes to park and leave, per stop
PER_BIKE = 0.5      # Minutes to load or unload one bike
MAX_TRUCKS = 100
SHOW = [5, 10, 20, 30, 40, 60, 80, 100]


def main():
    source = DATA / "validation_predictions.csv"
    if not source.exists():
        raise SystemExit("Run validate_cached.py first to save the forecasts.")
    pred = pd.read_csv(source, parse_dates=["date"])
    stations = pd.read_csv(DATA / "stations_final.csv").sort_values("node_id")
    docks = stations.capacity.to_numpy(dtype=int)
    stock = np.rint(docks * FILL).astype(int)
    cost = np.load(DATA / "cost_matrix.npy")
    np.testing.assert_array_equal(stations.node_id, np.arange(len(cost)))
    u, v, km = equivalent_graph(cost)
    minutes = cost / SPEED * 60
    groups = pred.groupby(["date", "period"])
    rows = []
    for i, ((date, period), g) in enumerate(groups, 1):
        g = g.sort_values("node_id")
        np.testing.assert_array_equal(g.node_id, np.arange(len(cost)))
        actual = g.balance.to_numpy(dtype=int)
        before = np.abs(actual).sum() / 2
        for method in ("Forest", "Last week"):
            target = integer_plan(g[method].to_numpy() * SCALE)
            _, plan = solve_limited(target, stock - docks, stock, u, v, km)
            full = before - np.abs(actual - plan).sum() / 2
            left, done = plan.copy(), np.zeros(len(plan), dtype=int)
            moved = distance = 0
            for truck in range(1, MAX_TRUCKS + 1):
                stops = route(left, minutes, CAPACITY, SHIFT, STOP, PER_BIKE)
                for node, bikes in stops:
                    done[node] += bikes
                    moved += max(bikes, 0)
                nodes = [node for node, _ in stops]
                distance += cost[nodes[:-1], nodes[1:]].sum()
                rows.append((date, period, method, truck, before, full,
                             before - np.abs(actual - done).sum() / 2, moved, distance))
            np.testing.assert_array_equal(done + left, plan)
        if i % 12 == 0:
            print(f"{i}/{len(groups)} windows", flush=True)
    detail = pd.DataFrame(rows, columns=["date", "period", "method", "trucks", "before",
                                         "no_truck_limit", "resolved", "moved", "truck_km"])
    peak = (detail.date.dt.dayofweek < 5) & detail.period.isin(["Morning", "Evening"])
    parts = []
    for label, part in (("All windows", detail), ("Weekday peaks", detail[peak])):
        s = part.groupby(["method", "trucks"])[["before", "no_truck_limit", "resolved",
                                                "moved", "truck_km"]].sum()
        s["resolved_pct"] = 100 * s.resolved / s.before
        s["share_of_plan"] = 100 * s.resolved / s.no_truck_limit
        parts.append(pd.concat({label: s}, names=["windows"]))
    summary = pd.concat(parts)
    summary.to_csv(OUT / "truck_fleet_summary.csv")
    show = summary[summary.index.get_level_values("trucks").isin(SHOW)]
    print(show[["resolved_pct", "share_of_plan", "moved", "truck_km"]].round(1).to_string())


if __name__ == "__main__":
    main()
