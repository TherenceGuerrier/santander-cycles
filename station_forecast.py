"""Run from the Santander Cycles project root. Uses local exports only."""
from pathlib import Path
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
    check = actual.join(expected, rsuffix="_saved")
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


def main():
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


if __name__ == "__main__":
    main()
