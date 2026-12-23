"""Four-week rolling-origin validation. Run beside predictive_rebalancing.py."""
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET
from urllib.parse import urlencode, quote
from urllib.request import urlopen
import numpy as np
import pandas as pd
import predictive_rebalancing as pr
from src.optimisation import solve
from sklearn.ensemble import RandomForestRegressor

BASE = "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk/"
CACHE = Path("data/raw/validation")
OUT = Path("outputs/validation")
DATES = pd.date_range("2025-06-16", periods=28)
FIELDS = ["journey_id","start_date","start_station_id","start_station","end_date","end_station_id","end_station"]


def catalogue():
    params = {"list-type": "2", "prefix": "usage-stats/"}
    while True:
        with urlopen(BASE+"?"+urlencode(params), timeout=50) as response:
            root = ET.parse(response)
        for entry in root.findall(".//{*}Contents"):
            yield entry.findtext("{*}Key"), int(entry.findtext("{*}Size"))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token


def relevant(key):
    dates = re.findall(r"(\d{1,2})[ _-]*([A-Za-z]{3,9})[ _-]*(2025|25)(?!\d)",key)
    if len(dates)!=2 or not key.lower().endswith(".csv"):
        return False
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    try:
        a,b = [pd.Timestamp(2025,months.index(m[:3].lower())+1,int(d)) for d,m,_ in dates]
    except ValueError:
        return False
    return a <= DATES[-1] and b >= DATES[0]


def fetch():
    CACHE.mkdir(parents=True,exist_ok=True)
    for key,size in catalogue():
        if not relevant(key):
            continue
        path = CACHE / Path(key).name
        if path.exists() and path.stat().st_size == size:
            continue
        print("Downloading",path.name,flush=True)
        tmp = path.with_suffix(".part")
        with urlopen(BASE+quote(key),timeout=100) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response,f)
        if tmp.stat().st_size != size:
            raise IOError(f"Incomplete download: {path}")
        tmp.replace(path)


def read_trips(path):
    for enc in ("utf-8-sig","cp1252"):
        try:
            df = pd.read_csv(path,encoding=enc,usecols=range(7),dtype=str)
            break
        except UnicodeDecodeError:
            if enc=="cp1252":
                raise
    if "start" not in df.columns[1].lower() or "end" not in df.columns[4].lower():
        raise ValueError(f"Unexpected columns in {path}: {df.columns.tolist()}")
    df.columns=FIELDS
    for col in ("start_date","end_date"):
        iso = df[col].dropna().iloc[0][:4].isdigit()
        df[col] = pd.to_datetime(df[col],format="ISO8601" if iso else "mixed",dayfirst=not iso)
    for col in ("start_station_id","end_station_id"):
        df[col]=pd.to_numeric(df[col],errors="coerce")
    return df[df.start_date.dt.normalize().isin(DATES)].copy()


def main():
    try:
        fetch()
    except (OSError, ET.ParseError) as exc:
        print("Archive unavailable, checking local CSVs:",exc)
    files=sorted(CACHE.glob("*.csv"))
    if not files:
        raise SystemExit("Place TfL journey CSVs covering 16 June to 13 July 2025 in data/raw/validation and retry.")
    trips=pd.concat([read_trips(f) for f in files],ignore_index=True)
    if trips.journey_id.isna().any():
        raise ValueError("Missing journey IDs")
    trips=trips.drop_duplicates("journey_id")
    days=trips.start_date.dt.normalize()
    counts=trips.groupby([days,trips.start_date.dt.hour]).size()
    missing=[(str(day.date()),h) for day in DATES for start in pr.WINDOWS for h in range(start,start+3)
             if counts.get((day,h),0)==0]
    if missing:
        raise ValueError(f"Missing start hours: {missing[:6]}. Check CSV coverage in {CACHE}")
    data=Path("data/processed")
    old=pd.read_csv(data/"flow.csv",usecols=FIELDS[1:],parse_dates=["start_date","end_date"],date_format="ISO8601")
    stations=pd.read_csv(data/"stations_final.csv").sort_values("node_id")
    mapping=pr.lookup(old,pd.read_csv("data/raw/station_coordinates.csv"),stations)
    history=pr.build(old,mapping,stations.node_id)
    pr.verify(history,pd.read_csv("outputs/simulation_results.csv",parse_dates=["date"]))
    pr.DAYS=DATES
    future=pr.build(trips,mapping,stations.node_id)
    report=[]
    for h,period in pr.WINDOWS.items():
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
    print(f"Minimum mapped coverage: {cov.coverage.min():.1%}",flush=True)
    if cov.coverage.min()<0.90:
        raise ValueError("Below 90% mapped coverage. Inspect outputs/validation/coverage.csv")
    panel,cols=pr.features(pd.concat([history,future],ignore_index=True))
    panel=panel.dropna(subset=cols)
    cost=np.load(data/"cost_matrix.npy")
    np.testing.assert_array_equal(stations.node_id,np.arange(len(cost)))
    u,v,km=pr.equivalent_graph(cost)
    rows=[]
    for i,day in enumerate(DATES,1):
        train=panel[panel.date<day]
        test=panel[panel.date==day].copy()
        model=RandomForestRegressor(n_estimators=60,min_samples_leaf=8,max_depth=12,random_state=42,n_jobs=2)
        model.fit(train[cols],train.balance)
        test["pred"]=model.predict(test[cols])
        for period,g in test.groupby("period"):
            g=g.sort_values("node_id")
            actual=g.balance.to_numpy()
            before=np.abs(actual).sum()/2
            for pct in (0,25,50,75,100):
                plan=pr.integer_plan(g.pred.to_numpy()*(pct/100))
                distance=float(solve(plan,u,v,km)@km) if plan.any() else 0.
                resolved=before-np.abs(actual-plan).sum()/2
                rows.append([day,period,pct,before,resolved,plan.clip(min=0).sum(),distance,int(resolved<0)])
        print(f"{i}/28 {day.date()}",flush=True)
    detail=pd.DataFrame(rows,columns=["date","period","scale","before","resolved","planned","bike_km","worse_windows"])
    detail.to_csv(OUT/"windows.csv",index=False)
    summary=detail.groupby("scale")[["before","resolved","planned","bike_km","worse_windows"]].sum()
    summary["reduction_pct"]=100*summary.resolved/summary.before
    summary["resolved_per_100_km"]=100*summary.resolved/summary.bike_km.replace(0,np.nan)
    summary.to_csv(OUT/"summary.csv")
    print(summary.round(2).to_string())


if __name__=="__main__":
    main()
