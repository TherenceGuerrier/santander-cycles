# Santander Cycles | London bike redistribution

How much does a network flow model reduce redistribution distance compared with assigning bikes to the closest available station pairs? How well can we anticipate the volume to move one day ahead?

## Run from the project root

Use a Python environment with NumPy, pandas and SciPy. No API key or raw trips are needed for this workflow.

```powershell
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -v
```

The first script checks the four original CSV exports and regenerates outputs/forecast_backtest.csv. The tests also exercise flow conservation, infeasibility, missing windows and forecast timing. The original development environment list is preserved as requirements-original.txt.

## Redistribution results

Across 1–15 June 2025, each day has three windows (07–10, 12–15 and 16–19 London time). Only journeys starting and ending within the same window with both stations matched contribute. This excludes boundary crossings and bikes in transit.

| Method | Total modelled bike-km |
| --- | ---: |
| Greedy nearest available pairs | 154,256.61 |
| Minimum-cost flow | 134,576.84 |
| Difference | 19,679.77 |

The distance reduction is **12.76%** of total greedy distance. Resampling 15 whole days with replacement 10,000 times (seed 42) gives a 95% percentile interval of 12.14% to 13.74%. This describes variation within a short sample. Consecutive days may be dependent. The optimiser can always match a feasible greedy solution, so the magnitude of the difference is more informative than a significance test for direction.

![Results across simulation windows](outputs/figures/simulation_performance.png)

The notebook computes station surplus as arrivals minus departures. The LP minimises the sum of distance times nonnegative edge flow, with outgoing minus incoming flow equal to each surplus. The graph connects nearby stations by great-circle distance. This is a static estimate of bike movement, excluding truck capacity, actual roads, station stock limits and travel schedules.

For 11 June in the morning the transportation and network LPs both report 8,484.83 bike-km for 3,710 bikes. The saved 763 active arcs allow a restricted re-solve using balances inferred from those flows. This verifies internal consistency only. Independent replication would require the full graph and original balances for each window.

## Forecasting volume

At each daily cutoff from 8 to 15 June, predict the number of bikes requiring redistribution in each period using only earlier days. This target is the sum of positive balances across stations. The evaluation covers 24 windows per method.

| Same-period predictor | Mean absolute error in bikes |
| --- | ---: |
| Seven days earlier | 236.9 |
| Mean of previous days of the same type (weekday or weekend) | 281.6 |
| Previous day | 467.1 |

Eight evaluation days give a preliminary comparison. System totals cannot identify which stations need bikes. The next step is to export station balances by date and period, retain the full edge list and evaluate on additional weeks.

## Original notebook

The original analysis is in notebooks/01_data_exploration.ipynb. For a separate rerun, install requirements-notebook.txt, supply the matching June 2025 JourneyDataExtract CSV in data/raw, and create data/processed and outputs/maps. The notebook uses the live TfL station service, so station matches can change. Skip the optional map cells unless you have a CARTO key. Keep generated map HTML and notebook outputs containing keys private. The raw data and original station snapshot are absent from this archive.

The practice notebook and remaining empty source placeholders are preserved from the original project. They are outside the command-line workflow.
