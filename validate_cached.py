"""Four-week rolling-origin validation. Run from the project root."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from predictive_rebalancing import equivalent_graph, integer_plan
from src import stations as st
from src.optimisation import solve
from sklearn.ensemble import RandomForestRegressor

CACHE = Path("data/raw/validation")
OUT = Path("outputs/validation")
DATES = pd.date_range("2025-06-16", periods=28)
FIELDS = ["journey_id","start_date","start_station_id","start_station","end_date","end_station_id","end_station"]



def read_trips(path):
    for enc in ("utf-8-sig","cp1252"):
        try:
            raw = pd.read_csv(path,encoding=enc,dtype=str,usecols=range(7))
            break
        except UnicodeDecodeError:
            if enc=="cp1252":
                raise
    print(path.name, raw.columns.tolist(),flush=True)
    # Resolve each endpoint by its header, independent of station ID/name order.
    headers = [re.sub("[^a-z0-9]", "", c.lower()) for c in raw.columns]
    columns = {raw.columns[0]:"journey_id"}
    for side in ("start","end"):
        for label, key in zip(raw.columns[1:],headers[1:]):
            if not key.startswith(side):
                continue
            if "date" in key or "time" in key:
                field = "_date"
            elif key.endswith(("id","number","code","no")):
                field = "_station_id"
            elif "station" in key or "name" in key:
                field = "_station"
            else:
                continue
            columns[label] = side + field
    if set(columns.values()) != set(FIELDS):
        raise ValueError("Unexpected CSV headers. Share the header line printed above.")
    df=raw.rename(columns=columns)
    for col in ("start_date","end_date"):
        iso = df[col].dropna().iloc[0].strip()[:4].isdigit()
        df[col] = pd.to_datetime(df[col].str.strip(),format="ISO8601" if iso else "mixed",dayfirst=not iso)
    for col in ("start_station_id","end_station_id"):
        df[col]=pd.to_numeric(df[col],errors="coerce")
    df=df[df.start_date.dt.normalize().isin(DATES)].copy()
    print(f"{len(df):,} rows in range | valid end times: {df.end_date.ge(df.start_date).mean():.1%}")
    return df


def match(trips,mapping,stations):
    # Keep the 787-node training network fixed. Reject conflicting matches.
    index=stations.set_index("clean_name").node_id
    index=index[index.index.notna() & ~index.index.duplicated(keep=False) & (index.index!="")]
    for side in ("start","end"):
        col=side+"_station_id"
        ids=trips[col].map(mapping)
        names=trips[side+"_station"]
        keys=names.map(st.clean(pd.Series(names.dropna().unique())).set_axis(names.dropna().unique()))
        by_name=keys.map(index)
        conflict=ids.notna() & by_name.notna() & ids.ne(by_name)
        fallback=ids.isna() & by_name.notna()
        resolved=ids.fillna(by_name).mask(conflict)
        print(f"{side}: ID {ids.notna().mean():.1%} | name fallback {fallback.mean():.1%} | "
              f"conflicts excluded {conflict.sum():,} | matched {resolved.notna().mean():.1%}")
        if resolved.isna().any():
            print("Most common unmatched names:",names[resolved.isna()].value_counts().head(3).to_dict())
        trips[col]=resolved
    return pd.Series(stations.node_id.to_numpy(), index=stations.node_id.to_numpy())


def main():
    files=sorted(CACHE.glob("*.csv"))
    if not files:
        raise SystemExit("Place TfL journey CSVs covering 16 June to 13 July 2025 in data/raw/validation and retry.")
    trips=pd.concat([read_trips(f) for f in files],ignore_index=True)
    if trips.journey_id.isna().any():
        raise ValueError("Missing journey IDs")
    trips=trips.drop_duplicates("journey_id")
    days=trips.start_date.dt.normalize()
    counts=trips.groupby([days,trips.start_date.dt.hour]).size()
    missing=[(str(day.date()),h) for day in DATES for start in st.WINDOWS for h in range(start,start+3)
             if counts.get((day,h),0)==0]
    if missing:
        raise ValueError(f"Missing start hours: {missing[:6]}. Check CSV coverage in {CACHE}")
    data=Path("data/processed")
    old=pd.read_csv(data/"flow.csv",usecols=FIELDS[1:],parse_dates=["start_date","end_date"],date_format="ISO8601")
    stations=pd.read_csv(data/"stations_final.csv").sort_values("node_id")
    mapping=st.lookup(old,pd.read_csv("data/raw/station_coordinates.csv"),stations)
    history=st.build(old,mapping,stations.node_id)
    st.verify(history,pd.read_csv("outputs/simulation_results.csv",parse_dates=["date"]))
    node_lookup=match(trips,mapping,stations)
    future=st.build(trips,node_lookup,stations.node_id,DATES)
    report=[]
    for h,period in st.WINDOWS.items():
        lo=days+pd.Timedelta(hours=h)
        subset=trips[(trips.start_date>=lo)&(trips.end_date>=trips.start_date)&(trips.end_date<lo+pd.Timedelta(hours=3))]
        total=subset.groupby(subset.start_date.dt.normalize()).size()
        mapped=future[future.period==period].groupby("date").departures.sum()
        for day in DATES:
            n=total.get(day,0)
            report.append((day,period,n,mapped[day],mapped[day]/n if n else 0))
    OUT.mkdir(parents=True,exist_ok=True)
    cov=pd.DataFrame(report,columns=["date","period","eligible","mapped","coverage"])
    cov.to_csv(OUT/"coverage.csv",index=False)
    print("Lowest coverage windows:")
    print(cov.nsmallest(6,"coverage").to_string(index=False))
    print(f"Minimum mapped coverage: {cov.coverage.min():.1%}",flush=True)
    if cov.coverage.min()<0.90:
        raise SystemExit("Stopped before training. Share the lines above, including the lowest coverage windows.")
    panel,cols=st.features(pd.concat([history,future],ignore_index=True))
    panel=panel.dropna(subset=cols)
    cost=np.load(data/"cost_matrix.npy")
    np.testing.assert_array_equal(stations.node_id,np.arange(len(cost)))
    u,v,km=equivalent_graph(cost)
    rows,saved=[],[]
    for i,day in enumerate(DATES,1):
        train=panel[panel.date<day]
        test=panel[panel.date==day].copy()
        model=RandomForestRegressor(n_estimators=60,min_samples_leaf=8,max_depth=12,random_state=42,n_jobs=2)
        model.fit(train[cols],train.balance)
        test["Forest"]=model.predict(test[cols])
        test["Last week"]=test.balance_lag7
        saved.append(test[["date","period","node_id","balance","Forest","Last week"]])
        for period,g in test.groupby("period"):
            g=g.sort_values("node_id")
            actual=g.balance.to_numpy()
            before=np.abs(actual).sum()/2
            for method in ("Forest","Last week"):
                for pct in (0,25,50,75,100):
                    plan=integer_plan(g[method].to_numpy()*(pct/100))
                    distance=float(solve(plan,u,v,km)@km) if plan.any() else 0.
                    resolved=before-np.abs(actual-plan).sum()/2
                    rows.append([day,period,method,pct,before,resolved,plan.clip(min=0).sum(),distance,int(resolved<0)])
        print(f"{i}/28 {day.date()}",flush=True)
    pd.concat(saved).to_csv(data/"validation_predictions.csv",index=False)
    detail=pd.DataFrame(rows,columns=["date","period","method","scale","before","resolved","planned","bike_km","worse_windows"])
    detail.to_csv(OUT/"windows.csv",index=False)
    summary=detail.groupby(["method","scale"])[["before","resolved","planned","bike_km","worse_windows"]].sum()
    summary["reduction_pct"]=100*summary.resolved/summary.before
    summary["resolved_per_100_km"]=100*summary.resolved/summary.bike_km.replace(0,np.nan)
    summary.to_csv(OUT/"summary.csv")
    print(summary.round(2).to_string())


if __name__=="__main__":
    main()
