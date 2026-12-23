"""Sensitivity analysis on existing forecasts. Run beside predictive_rebalancing.py."""
import numpy as np
import pandas as pd
from predictive_rebalancing import ROOT, KEY, equivalent_graph, integer_plan
from src.optimisation import solve


def main():
    out = ROOT / "outputs"
    pred = pd.read_csv(out / "station_predictions.csv")
    ref = pd.read_csv(out / "rebalancing_windows.csv")
    ref = ref[ref.model == "Forest"].set_index(KEY)
    groups = pred.groupby(KEY)
    if len(ref) != 12 or set(groups.groups) != set(ref.index):
        raise ValueError("Expected the same 12 windows in both files.")
    cost = np.load(ROOT / "data/processed/cost_matrix.npy")
    u, v, km = equivalent_graph(cost)
    rows = []
    for i, (key, frame) in enumerate(groups, 1):
        frame = frame.sort_values("node_id")
        np.testing.assert_array_equal(frame.node_id, np.arange(len(cost)))
        actual = frame.balance.to_numpy(float)
        forecast = frame.Forest.to_numpy(float)
        if not np.isfinite(forecast).all() or actual.sum() != 0:
            raise ValueError(f"Invalid window {key}")
        before = np.abs(actual).sum()/2
        for pct in (0, 25, 50, 75, 100):
            # Scale before integer rounding. Actual outcomes are only used to score.
            plan = integer_plan(forecast * (pct/100))
            distance = float(solve(plan, u, v, km) @ km) if plan.any() else 0.
            planned = plan.clip(min=0).sum()
            after = np.abs(actual - plan).sum()/2
            if pct == 100:
                np.testing.assert_allclose([before, after, planned, distance],
                    ref.loc[key, ["before","after","planned","bike_km"]].to_numpy(float),
                    rtol=1e-6, atol=1e-6)
            rows.append((*key, pct, before, after, before-after, planned, distance))
        print(f"{i}/12 full plan matched | {key[0]} {key[1]}", flush=True)
    detail = pd.DataFrame(rows, columns=KEY + ["scale_pct","before","after","resolved","planned","bike_km"])
    summary = detail.groupby("scale_pct")[["resolved","planned","bike_km"]].sum()
    summary["reduction_pct"] = 100 * summary.resolved / detail.loc[detail.scale_pct == 100,"before"].sum()
    summary["resolved_per_100_km"] = 100 * summary.resolved / summary.bike_km.replace(0, np.nan)
    summary["worse_windows"] = detail.resolved.lt(0).groupby(detail.scale_pct).sum()
    detail.to_csv(out / "forest_scale_windows.csv", index=False)
    summary.to_csv(out / "forest_scale_summary.csv")
    print("12-15 June | exploratory comparison | scale applies before rounding")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
