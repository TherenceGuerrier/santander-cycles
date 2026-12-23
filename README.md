# London Santander Cycles: demand prediction and rebalancing

Every morning, commuters leave some docking stations empty and others full. This project asks two questions:

1. If you know how many bikes each station gained or lost, what's the shortest way to move them back?
2. Can you predict those gains and losses a day ahead, well enough to plan the moves in advance?

**Short answer:** a random forest plan resolves 35.9% of station imbalance over four unseen weeks, against 28.6% if you just repeat last week. Nearly all of that comes from weekday commuter peaks. Outside them, moving bikes on a forecast barely helps.

## Results

### Predictive rebalancing, 16 June to 13 July 2025

The model is retrained each day using earlier days only, then tested on three windows per day (07-10, 12-15 and 16-19), for 84 windows across 787 stations. Imbalance is the number of bikes that would need to move to undo each window's net change.

Both methods move 75% of the predicted amount. That setting resolved the most imbalance in a separate four-day test (12 to 15 June), before the four-week validation.

| Method | Imbalance resolved | Bike-km | Windows made worse |
| --- | ---: | ---: | ---: |
| Random forest | **35.9%** | 196,133 | 15 of 84 |
| Same as last week | 28.6% | 216,116 | 38 of 84 |

### Where it works

| Window | Random forest | Same as last week |
| --- | ---: | ---: |
| Weekday morning | 55.8% | 53.8% |
| Weekday evening | 36.4% | 31.7% |
| Weekend morning | 14.6% | 5.1% |
| Weekday afternoon | -0.4% | -21.7% |
| Weekend afternoon | 0.8% | -19.3% |
| Weekend evening | 0.4% | -20.0% |

A negative number means the plan left the network worse off than doing nothing.

Commuter peaks repeat so reliably that last week is already a strong forecast, and the forest only improves on it slightly. Its bigger advantage is knowing when to leave the bikes alone. In practice, I'd plan ahead for weekday peaks and skip forecast-based moves in the afternoons and on weekend evenings.

### Optimization with known demand, 1 to 15 June 2025

| Method | Total bike-km |
| --- | ---: |
| Greedy nearest pairs | 154,257 |
| Minimum-cost flow | 134,577 |

Minimum-cost flow cuts distance by **12.76%** over 45 windows. Resampling whole days gives a 95% bootstrap interval of 12.14% to 13.74%, although 15 consecutive days is a small sample.

![Results across simulation windows](outputs/figures/simulation_performance.png)

## How it works

1. **Balance:** arrivals minus departures for each station and window.
2. **Forecast:** a random forest uses the time window, the day of the week, and each station's recent and week-old activity.
3. **Plan:** forecasts are scaled, then rounded to whole bikes that sum to zero.
4. **Optimize:** a linear program finds the minimum-distance flow through a network of nearby stations.
5. **Score:** the plan is compared with what actually happened.

## Limitations

- There are no truck, dock or stock constraints. The model doesn't know how many bikes a station holds, how many docks are free, or how trucks would be routed.
- Distances are based on straight lines between nearby stations, not roads.
- Only trips that start and end within the same window at matched stations count. About 97.6% of eligible validation trips were matched.
- The data covers six weeks of one summer, with no weather, holidays or events.
- These are simulated results, not measured operational savings.

## Run it

```powershell
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -v
```

These work straight from a clone. They check the saved optimization results and run the tests.

The forecasting scripts need trip data, which is too large to include:

1. Install `requirements-notebook.txt`.
2. Download the June and July 2025 journey files from [TfL's cycling data](https://cycling.data.tfl.gov.uk/). Put extract 421 in `data/raw`, and extracts 422 and 423 in `data/raw/validation`.
3. Create `data/processed` and `outputs/maps`, then run `notebooks/01_data_exploration.ipynb`. Skip the map cells unless you have a CARTO key. It saves the station and trip files that the scripts use.
4. Run the scripts:

```powershell
python predictive_rebalancing.py --retrain
python compare_plans.py
python validate_cached.py
```

The notebook uses TfL's live station list, so matches can change slightly over time.

## Project layout

| Path | Purpose |
| --- | --- |
| `notebooks/` | Exploration, network construction and the first optimization |
| `src/` | Shared station, forecasting, network and optimization code |
| `predictive_rebalancing.py` | Trains the models and scores their plans |
| `compare_plans.py` | Tests how much of the forecast to act on |
| `validate_cached.py` | Four-week validation against the baseline |
| `main.py` | Checks the saved optimization results |

Powered by TfL Open Data.
