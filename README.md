# London Santander Cycles: demand prediction and rebalancing

**[Try the live dashboard](https://santander-cycles-8pxj6b8jiutc3zazqlmavr.streamlit.app/)**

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

### With dock limits

A station can't give up more bikes than it holds or take more than its free docks. This version moves bikes before each window and builds both rules into the linear program. Trip data doesn't include stock levels, so I assumed every station starts each window equally full and tested three levels.

| Starting fill | Random forest | Same as last week |
| --- | ---: | ---: |
| No limits | 35.9% | 28.6% |
| 30% | 24.7% | 17.1% |
| 50% | 30.5% | 23.3% |
| 70% | 29.9% | 21.8% |

Dock limits cost the forest 5 to 11 percentage points, but it stays ahead of last week at every level. At 50% full, the plan also cuts the number of bikes that would push a station below empty or above full by 62%, from 40,833 to 15,392 over the four weeks.

### With a limited number of trucks

Each truck gets a greedy route: it keeps choosing the stop that handles the most bikes per minute, and only picks up bikes it still has time to drop off. This uses the 50% full plan from the previous section.

| Trucks | Random forest | Same as last week | Share of the forest plan's benefit |
| ---: | ---: | ---: | ---: |
| 10 | 9.4% | 5.8% | 31% |
| 20 | 16.0% | 10.8% | 53% |
| 40 | 25.6% | 18.7% | 84% |
| 60 | 30.2% | 22.9% | 99% |
| No limit | 30.5% | 23.3% | 100% |

Returns shrink quickly: the first 40 trucks deliver 84% of the benefit, and the next 20 add only 15 percentage points.

I assumed 20 bikes per truck, a two-hour shift before each window, 15 km/h, 3 minutes per stop and 30 seconds per bike. These are my estimates, not TfL figures, and they matter. The plan needs 37 trucks to reach 80% of its benefit, but 81 with one-hour shifts and 25 with three-hour shifts.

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

- Dock limits rely on assumed starting stock, reset before every window. Real stock levels would differ by station and carry over through the day.
- Truck routes are greedy, so better routing could need fewer trucks. They also ignore depots, crew breaks and changing traffic, and there's only about an hour between the afternoon and evening windows, less than the assumed shift.
- Distances are based on straight lines between nearby stations, not roads.
- Only trips that start and end within the same window at matched stations count. About 97.6% of eligible validation trips were matched.
- The data covers six weeks of one summer, with no weather, holidays or events.
- These are simulated results, not measured operational savings.

## Dashboard

`dashboard.py` shows station forecasts on a map, compares them with what happened, and lets you change the number of trucks. It reads small saved files, so it works straight from a clone:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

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
python dock_limits.py
python truck_fleet.py
python prepare_dashboard.py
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
| `dock_limits.py` | Repeats the validation with station capacity |
| `truck_fleet.py` | Tests how many trucks the plans need |
| `prepare_dashboard.py` | Saves the files the dashboard needs |
| `dashboard.py` | Interactive results |
| `main.py` | Checks the saved optimization results |

Powered by TfL Open Data.
