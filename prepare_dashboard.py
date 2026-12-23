"""Save the small files the dashboard reads, so it runs without the trip data.

Run validate_cached.py first, since it saves the forecasts used here.
"""
from pathlib import Path
import pandas as pd

DATA = Path("data/processed")
OUT = Path("outputs/dashboard")


def main():
    source = DATA / "validation_predictions.csv"
    if not source.exists():
        raise SystemExit("Run validate_cached.py first to save the forecasts.")
    OUT.mkdir(parents=True, exist_ok=True)
    forecasts = pd.read_csv(source).rename(columns={"balance": "Actual"})
    forecasts["Forest"] = forecasts.Forest.round(1)
    forecasts[["Actual", "Last week"]] = forecasts[["Actual", "Last week"]].astype(int)
    forecasts.to_csv(OUT / "forecasts.csv", index=False)
    stations = pd.read_csv(DATA / "stations_final.csv").sort_values("node_id")
    stations = stations.rename(columns={"capacity": "docks"})
    stations[["node_id", "station", "latitude", "longitude", "docks"]].to_csv(
        OUT / "stations.csv", index=False)
    print(f"Saved {len(stations)} stations and {len(forecasts):,} forecasts to {OUT}")


if __name__ == "__main__":
    main()
