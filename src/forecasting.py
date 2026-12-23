"""Rolling one-day-ahead baselines for system-wide redistribution volume."""
import pandas as pd


def backtest(frame):
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    wide = data.pivot(index="date", columns="period", values="bikes").sort_index()
    if len(wide) < 8 or wide.asfreq("D").isna().any().any():
        raise ValueError("Need at least eight consecutive complete days")
    rows = []
    for i in range(7, len(wide)):
        past = wide.iloc[:i]
        day = wide.index[i]
        matching = past[(past.index.day_of_week >= 5) == (day.weekday() >= 5)]
        forecasts = {
            "Yesterday": past.iloc[-1],
            "Last week": past.iloc[-7],
            "Weekday/weekend mean": matching.mean(),
        }
        for model, prediction in forecasts.items():
            for period, value in prediction.items():
                rows.append((day, period, model, value, wide.loc[day, period]))
    result = pd.DataFrame(rows, columns=["date", "period", "model", "forecast", "actual"])
    result["absolute_error"] = (result.forecast - result.actual).abs()
    return result
