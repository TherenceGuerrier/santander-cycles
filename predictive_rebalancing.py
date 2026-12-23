"""Run from the Santander Cycles project root. Uses local exports only."""
from pathlib import Path
import os
os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "active")
import numpy as np
import pandas as pd

ROOT = Path.cwd()
DAYS = pd.date_range("2025-06-01", periods=15)
WINDOWS = {7: "Morning", 12: "Afternoon", 16: "Evening"}
KEY = ["date", "period"]


def clean(names):
    return (names.str.lower().str.replace(r"_old$", "", regex=True)
            .str.replace("&", "and", regex=False).str.replace("[^a-z0-9]", "", regex=True))


def exact(names):
    return names.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def lookup(flow, coords, stations):
    # Reproduce notebook matching, retaining historical aliases as one node.
    names = pd.concat([flow.set_index("start_station_id").start_station,
                       flow.dropna(subset=["end_station_id", "end_station"])
                       .set_index("end_station_id").end_station])
    names = names[~names.index.duplicated()]
    ok = coords.latitude.notna() & coords.longitude.notna()

    def unique(keys):
        return keys[ok & ~keys.duplicated(keep=False)]

    keep = exact(names).isin(unique(exact(coords.station)))
    keep |= names.str.endswith("_OLD", na=False) & clean(names).isin(unique(clean(coords.station)))
    keep &= ~names.str.contains("Mechanical Workshop", case=False, na=False)
    nodes = stations.set_index("clean_name").node_id
    return clean(names[keep]).map(nodes).dropna()


def build(flow, mapping, nodes):
    start, end = flow.start_date, flow.end_date
    day = start.dt.normalize()
    panel = []
    for hour, label in WINDOWS.items():
        lower = day + pd.Timedelta(hours=hour)
        mask = day.isin(DAYS) & (start >= lower) & (end >= start) & (end < lower + pd.Timedelta(hours=3))
        trips = pd.DataFrame({"date": day[mask],
                              "origin": flow.loc[mask, "start_station_id"].map(mapping),
                              "destination": flow.loc[mask, "end_station_id"].map(mapping)}).dropna()
        index = pd.MultiIndex.from_product([DAYS, nodes], names=["date", "node_id"])
        part = pd.DataFrame(index=index)
        for field, count in [("origin", "departures"), ("destination", "arrivals")]:
            totals = trips.groupby(["date", field]).size()
            totals.index.names = index.names
            part[count] = totals.reindex(index, fill_value=0)
        part["balance"] = part.arrivals - part.departures
        part["period"], part["hour"] = label, hour
        panel.append(part.reset_index())
    return pd.concat(panel, ignore_index=True).sort_values(["date", "hour", "node_id"]).reset_index(drop=True)


def verify(panel, reference):
    actual = panel.assign(bikes=panel.balance.clip(lower=0)).groupby(KEY).agg(
        journeys=("departures", "sum"), bikes=("bikes", "sum"), net=("balance", "sum"))
    expected = reference.set_index(KEY)[["journeys", "bikes"]]
    if len(expected) != len(actual) or not expected.index.is_unique or actual.net.ne(0).any():
        raise ValueError("Check simulation windows and flow conservation.")
    check = actual.join(expected.add_suffix("_saved"))
    bad = check[(check.journeys != check.journeys_saved) | (check.bikes != check.bikes_saved)]
    if len(bad):
        raise ValueError(f"Station mapping or trip dates differ from the notebook. First mismatches:\n{bad.head()}")


def features(panel):
    p = panel.copy()
    p["weekday"] = p.date.dt.day_of_week
    p["weekend"] = (p.weekday >= 5).astype(int)
    cols = ["hour", "weekday", "weekend"]
    for field in ["balance", "arrivals", "departures"]:
        g = p.groupby(["node_id", "period"])[field]
        for lag in (1, 7):
            name = f"{field}_lag{lag}"
            p[name] = g.shift(lag)
            cols.append(name)
        name = field + "_mean3"
        p[name] = sum(g.shift(i) for i in (1, 2, 3)) / 3
        cols.append(name)
    return p, cols


def forecast(p, cols):
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    complete = p.dropna(subset=cols)
    parts = []
    # Seven days of lag history, four initial training days, four test days.
    for date in DAYS[11:]:
        train = complete[complete.date < date]
        test = complete[complete.date == date]
        out = test[["date", "period", "node_id", "balance"]].copy()
        out["Zero"] = 0
        out["Yesterday"] = test.balance_lag1
        out["Last week"] = test.balance_lag7
        models = {"Linear": LinearRegression(),
                  "Forest": RandomForestRegressor(n_estimators=60, min_samples_leaf=8,
                                                  max_depth=12, random_state=42, n_jobs=2),
                  "Boosting": HistGradientBoostingRegressor(max_iter=80, early_stopping=False,
                                                            random_state=42)}
        with threadpool_limits(limits=2):
            for name, model in models.items():
                model.fit(train[cols], train.balance)
                out[name] = model.predict(test[cols])
        parts.append(out)
    pred = pd.concat(parts)
    err = pred.iloc[:, 4:].sub(pred.balance, axis=0)
    metrics = pd.DataFrame({"MAE": err.abs().mean(), "RMSE": (err**2).mean()**0.5})
    return pred, metrics.sort_values("MAE")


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
