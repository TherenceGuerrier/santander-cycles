"""Interactive summary of the results. Run with: streamlit run dashboard.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parent / "outputs"
WINDOWS = {"Morning": "Morning (7 to 10 am)", "Afternoon": "Afternoon (12 to 3 pm)",
           "Evening": "Evening (4 to 7 pm)"}
BLUE, ORANGE, RED, GREY = "#257de0", "#f47230", "#e23b3b", "#d9d9d9"
REPO = "https://github.com/TherenceGuerrier/santander-cycles"


@st.cache_data
def load():
    stations = pd.read_csv(OUT / "dashboard" / "stations.csv")
    forecasts = pd.read_csv(OUT / "dashboard" / "forecasts.csv", parse_dates=["date"])
    fleet = pd.read_csv(OUT / "validation" / "truck_fleet_summary.csv")
    return forecasts.merge(stations, on="node_id", validate="many_to_one"), fleet


def station_map(frame, column):
    """Blue stations gain bikes, red ones lose them. Bigger dots mean bigger changes."""
    value = frame[column]
    size = 5 + 2.6 * np.sqrt(value.abs().clip(upper=60))
    fig = go.Figure(go.Scattermap(
        lat=frame.latitude, lon=frame.longitude, mode="markers",
        marker=dict(size=size, color=value, cmin=-20, cmax=20, opacity=0.85,
                    colorscale=[[0, RED], [0.5, GREY], [1, BLUE]],
                    colorbar=dict(title="Net bikes", thickness=12, tickvals=[-20, -10, 0, 10, 20],
                                  ticktext=["-20 or less", "-10", "0", "+10", "+20 or more"])),
        customdata=frame[["station", "Forest", "Actual", "docks"]],
        hovertemplate="<b>%{customdata[0]}</b><br>Predicted: %{customdata[1]:+.0f}<br>"
                      "Actual: %{customdata[2]:+.0f}<br>Docks: %{customdata[3]:.0f}<extra></extra>"))
    fig.update_layout(map=dict(style="carto-positron", zoom=10.9,
                               center=dict(lat=51.507, lon=-0.125)),
                      height=520, margin=dict(l=0, r=0, t=0, b=0))
    return fig


def forecast_scatter(frame):
    limit = 5 + max(frame.Forest.abs().max(), frame.Actual.abs().max())
    fig = go.Figure()
    fig.add_scatter(x=[-limit, limit], y=[-limit, limit], mode="lines", name="Perfect forecast",
                    line=dict(color="#9c9c9c", width=1.5, dash="dash"), hoverinfo="skip")
    fig.add_scatter(x=frame.Forest, y=frame.Actual, mode="markers", name="Station",
                    marker=dict(size=8, color=BLUE, opacity=0.55, line=dict(color="white", width=1)),
                    customdata=frame.station,
                    hovertemplate="<b>%{customdata}</b><br>Predicted: %{x:+.0f}<br>"
                                  "Actual: %{y:+.0f}<extra></extra>")
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.08),
                      xaxis=dict(title="Predicted net bikes", range=[-limit, limit], gridcolor="#eeeeee"),
                      yaxis=dict(title="Actual net bikes", range=[-limit, limit], gridcolor="#eeeeee"))
    return fig


def fleet_chart(fleet, trucks):
    fig = go.Figure()
    for method, label, color in (("Forest", "Random forest", BLUE),
                                 ("Last week", "Same as last week", ORANGE)):
        line = fleet[fleet.method == method]
        now = line[line.trucks == trucks]
        fig.add_scatter(x=line.trucks, y=line.resolved_pct, mode="lines", name=label,
                        line=dict(color=color, width=2.5),
                        hovertemplate="%{y:.1f}%<extra>" + label + "</extra>")
        fig.add_scatter(x=now.trucks, y=now.resolved_pct, mode="markers", showlegend=False,
                        marker=dict(size=11, color=color, line=dict(color="white", width=2)),
                        hoverinfo="skip")
    fig.add_vline(x=trucks, line=dict(color="#9c9c9c", width=1, dash="dot"))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      hovermode="x unified", legend=dict(orientation="h", y=1.1),
                      xaxis=dict(title="Trucks", range=[0, 101], gridcolor="#eeeeee"),
                      yaxis=dict(title="Imbalance resolved (%)", rangemode="tozero", gridcolor="#eeeeee"))
    return fig


def main():
    st.set_page_config(page_title="Santander Cycles rebalancing", page_icon="🚲", layout="wide")
    data, fleet = load()

    st.title("Where will London's bikes be needed?")
    st.write("Commuters leave some Santander Cycles stations empty and others full. This project "
             "predicts those changes a day ahead, then plans which bikes to move. "
             f"[See the code and method]({REPO})")

    st.header("Station forecasts")
    left, middle, right = st.columns(3)
    days = [d.date() for d in sorted(data.date.unique())]
    day = left.selectbox("Day", days, index=days.index(pd.Timestamp("2025-06-18").date()),
                         format_func=lambda d: f"{d:%A} {d.day} {d:%B %Y}")
    period = middle.selectbox("Time", list(WINDOWS), format_func=WINDOWS.get)
    view = right.radio("Show on map", ["Predicted", "Actual"], horizontal=True)
    window = data[(data.date == pd.Timestamp(day)) & (data.period == period)]

    st.plotly_chart(station_map(window, "Forest" if view == "Predicted" else "Actual"),
                    width="stretch", config={"scrollZoom": True})
    st.caption("Blue stations gain bikes and red ones lose them. Bigger dots mean bigger changes. "
               "Hover over a station for details.")

    chart, facts = st.columns([2, 1])
    with chart:
        st.subheader("Predicted vs actual")
        st.plotly_chart(forecast_scatter(window), width="stretch")
    with facts:
        st.subheader("Average error")
        forest = (window.Forest - window.Actual).abs().mean()
        week = (window["Last week"] - window.Actual).abs().mean()
        st.metric("Random forest", f"{forest:.1f} bikes per station")
        st.metric("Same as last week", f"{week:.1f} bikes per station")
        st.write("Each dot is a station. The closer it is to the dashed line, the better the forecast.")
    with st.expander("See the numbers"):
        table = window[["station", "docks", "Forest", "Last week", "Actual"]].sort_values("Forest")
        st.dataframe(table.rename(columns={"station": "Station", "docks": "Docks", "Forest": "Predicted"}),
                     hide_index=True, width="stretch")

    st.header("How many trucks would it take?")
    left, right = st.columns([2, 1])
    trucks = left.slider("Trucks", 1, 100, 40)
    scope = right.radio("Count", ["All windows", "Weekday peaks"], horizontal=True)
    part = fleet[fleet.windows == scope]
    now = part[part.trucks == trucks].set_index("method")
    a, b, c = st.columns(3)
    a.metric("Imbalance resolved", f"{now.resolved_pct['Forest']:.1f}%",
             f"{now.resolved_pct['Forest'] - now.resolved_pct['Last week']:+.1f} points vs last week")
    b.metric("Share of the plan's full benefit", f"{now.share_of_plan['Forest']:.0f}%")
    windows = 84 if scope == "All windows" else 40
    c.metric("Bikes moved per window", f"{now.moved['Forest'] / windows:,.0f}")
    st.plotly_chart(fleet_chart(part, trucks), width="stretch")
    st.caption("Four-week simulation, 16 June to 13 July 2025. Assumes stations start each window half full, "
               "20 bikes per truck, two-hour shifts and 15 km/h. These are estimates, not TfL figures.")
    st.caption("Powered by TfL Open Data. Not affiliated with TfL or Santander.")


main()
