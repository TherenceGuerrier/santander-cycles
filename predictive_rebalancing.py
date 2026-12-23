"""Run from the Santander Cycles project root. Uses local exports only."""
from pathlib import Path
import os
os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "active")
import numpy as np
import pandas as pd
from src.stations import DAYS, KEY, WINDOWS, build, features, forecast, lookup, verify

ROOT = Path.cwd()


def train():
    data = ROOT / "data" / "processed"
    out = ROOT / "outputs"
    flow = pd.read_csv(data / "flow.csv", usecols=[
        "start_date", "end_date", "start_station_id", "end_station_id", "start_station", "end_station"])
    for col in ["start_date", "end_date"]:
        flow[col] = pd.to_datetime(flow[col], format="ISO8601")
    coords = pd.read_csv(ROOT / "data/raw/station_coordinates.csv")
    stations = pd.read_csv(data / "stations_final.csv")
    panel = build(flow, lookup(flow, coords, stations), stations.node_id)
    verify(panel, pd.read_csv(out / "simulation_results.csv", parse_dates=["date"]))
    p, cols = features(panel)
    p.to_csv(data / "station_training.csv", index=False)
    print(f"Verified all 45 windows | {len(stations)} stations | {len(p):,} rows", flush=True)
    pred, metrics = forecast(p, cols)
    pred.merge(stations[["node_id", "station"]], on="node_id", validate="many_to_one").to_csv(
        out / "station_predictions.csv", index=False)
    metrics.to_csv(out / "station_metrics.csv", index_label="model")
    print("12-15 June 2025 | errors in bikes per station per window")
    print(metrics.round(4))


def integer_plan(values):
    # Project onto zero net flow, then round with the largest remainder rule.
    centered = values - values.mean()
    base = np.floor(centered).astype(int)
    count = int(-base.sum())
    if not 0 <= count <= len(values):
        raise ValueError("Invalid forecast total")
    base[np.argsort(base - centered, kind="stable")[:count]] += 1
    return base


def equivalent_graph(cost):
    """Retain a sparse set of links only if all shortest distances are preserved."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(cost)
    if (cost.shape != (n, n) or not np.isfinite(cost).all() or (cost < 0).any()
            or not np.allclose(cost, cost.T) or not np.allclose(cost.diagonal(), 0)):
        raise ValueError("Check cost_matrix.npy")
    order = np.argsort(cost, axis=1)
    for k in (12, 24, 48, 96, n):
        mask = np.zeros_like(cost, dtype=bool)
        np.put_along_axis(mask, order[:, :k], True, axis=1)
        mask = mask | mask.T
        np.fill_diagonal(mask, False)
        u, v = np.where(mask)
        lengths = cost[u, v]
        graph = csr_matrix((lengths, (u, v)), shape=cost.shape)
        if np.allclose(dijkstra(graph), cost, rtol=1e-8, atol=1e-8):
            return u, v, lengths
    raise ValueError("Matrix does not represent shortest-path distances")


def evaluate():
    from src.optimisation import solve
    out = ROOT / "outputs"
    data = ROOT / "data/processed"
    cost = np.load(data / "cost_matrix.npy")
    u, v, km = equivalent_graph(cost)
    pred = pd.read_csv(out / "station_predictions.csv", parse_dates=["date"])
    ref = pd.read_csv(out / "simulation_results.csv", parse_dates=["date"]).set_index(KEY)
    models = ["Forest", "Boosting", "Linear", "Last week", "Yesterday", "Zero"]
    expected = {(day, period) for day in DAYS[11:] for period in WINDOWS.values()}
    if set(pred.groupby(KEY).groups) != expected or not np.isfinite(pred[models + ["balance"]]).all().all():
        raise ValueError("Incomplete forecast file")
    stats, links = [], []
    for i, (key, frame) in enumerate(pred.groupby(KEY), 1):
        day, period = key
        frame = frame.sort_values("node_id")
        np.testing.assert_array_equal(frame.node_id, np.arange(len(cost)))
        actual = frame.balance.to_numpy(dtype=float)
        np.testing.assert_array_equal(actual, np.rint(actual))
        before = np.abs(actual).sum() / 2
        if actual.sum() != 0 or before != ref.loc[key, "bikes"]:
            raise ValueError(f"Mismatch with simulation at {key}")
        # Hindsight cost validates the solver and station ordering. Never used for planning.
        oracle = solve(actual, u, v, km)
        np.testing.assert_allclose(oracle @ km, ref.loc[key, "optimal_cost"], rtol=1e-6)
        for model in models:
            plan = integer_plan(frame[model].to_numpy(dtype=float))
            flow = solve(plan, u, v, km) if plan.any() else np.zeros(len(u), dtype=int)
            dispatched = np.bincount(u, flow, minlength=len(cost)) - np.bincount(v, flow, minlength=len(cost))
            np.testing.assert_array_equal(dispatched, plan)
            after = np.abs(actual - dispatched).sum() / 2
            stats.append([day, period, model, before, after, before-after,
                          int(plan.clip(min=0).sum()), flow @ km])
            if model == "Forest":
                for j in np.flatnonzero(flow):
                    links.append([day, period, u[j], v[j], flow[j], km[j]])
        print(f"{i}/12 verified and solved: {day.date()} {period}", flush=True)
    results = pd.DataFrame(stats, columns=KEY + ["model", "before", "after", "resolved", "planned", "bike_km"])
    summary = results.groupby("model")[["before", "after", "resolved", "planned", "bike_km"]].sum()
    summary["reduction_pct"] = 100 * summary.resolved / summary.before
    summary = summary.sort_values("after")
    results.to_csv(out / "rebalancing_windows.csv", index=False)
    summary.to_csv(out / "rebalancing_summary.csv")
    pd.DataFrame(links, columns=KEY + ["from_node", "to_node", "bikes", "distance_km"]).to_csv(
        out / "forest_network_links.csv", index=False)
    print("Simulated residual imbalance | no inventory, dock or truck constraints")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    import sys
    if "--retrain" in sys.argv:
        train()
    evaluate()
