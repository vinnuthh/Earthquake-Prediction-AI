
from datetime import datetime, timedelta, timezone

import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Earthquake Time Machine",
    page_icon="🌍",
    layout="wide"
)

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# ============================================================
# STYLE
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: white;
}
div[data-testid="stMetric"] {
    background: #101f33;
    border: 1px solid #263b55;
    padding: 15px;
    border-radius: 12px;
}
section[data-testid="stSidebar"] {
    background-color: #0b1728;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.title("🌍 EARTHQUAKE TIME MACHINE V4")

st.caption(
    "Interactive historical earthquake animation using real USGS observations."
)

st.info(
    "This tool visualizes recorded earthquakes over time. "
    "It does not predict future earthquakes."
)

# ============================================================
# FETCH USGS DATA
# ============================================================

@st.cache_data(ttl=600, show_spinner=False)
def fetch_earthquakes():

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=30)

    params = {
        "format": "geojson",
        "starttime": start_time.strftime("%Y-%m-%d"),
        "endtime": end_time.strftime("%Y-%m-%d"),
        "minmagnitude": 2.5,
        "orderby": "time",
        "limit": 20000
    }

    response = requests.get(
        USGS_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    features = response.json().get("features", [])

    records = []

    for feature in features:

        properties = feature.get("properties", {})
        coordinates = feature.get("geometry", {}).get("coordinates", [])

        if len(coordinates) < 3:
            continue

        magnitude = properties.get("mag")

        if magnitude is None:
            continue

        records.append({
            "event_id": feature.get("id", ""),
            "place": properties.get("place") or "Unknown location",
            "magnitude": float(magnitude),
            "time": pd.to_datetime(
                properties.get("time"),
                unit="ms",
                utc=True
            ),
            "longitude": float(coordinates[0]),
            "latitude": float(coordinates[1]),
            "depth": (
                float(coordinates[2])
                if coordinates[2] is not None else np.nan
            ),
            "url": properties.get("url", "")
        })

    return pd.DataFrame(
        records,
        columns=[
            "event_id",
            "place",
            "magnitude",
            "time",
            "longitude",
            "latitude",
            "depth",
            "url"
        ]
    )

# ============================================================
# LOAD DATA
# ============================================================

try:

    with st.spinner("Downloading global earthquake observations..."):
        earthquakes = fetch_earthquakes()

except Exception as error:

    st.error(f"USGS data error: {error}")
    st.stop()

if earthquakes.empty:

    st.warning("No earthquake records were returned.")
    st.stop()

earthquakes["date"] = earthquakes["time"].dt.strftime("%Y-%m-%d")

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🎛️ Animation Settings")

minimum_magnitude = float(earthquakes["magnitude"].min())
maximum_magnitude = float(earthquakes["magnitude"].max())

if minimum_magnitude == maximum_magnitude:

    magnitude_range = (
        minimum_magnitude,
        maximum_magnitude
    )

    st.sidebar.write(
        f"Available magnitude: {minimum_magnitude:.1f}"
    )

else:

    magnitude_range = st.sidebar.slider(
        "Magnitude filter",
        min_value=float(np.floor(minimum_magnitude * 10) / 10),
        max_value=float(np.ceil(maximum_magnitude * 10) / 10),
        value=(
            float(np.floor(minimum_magnitude * 10) / 10),
            float(np.ceil(maximum_magnitude * 10) / 10)
        ),
        step=0.1
    )

filtered = earthquakes[
    earthquakes["magnitude"].between(
        magnitude_range[0],
        magnitude_range[1]
    )
].copy()

if filtered.empty:

    st.warning("No earthquakes match your magnitude filter.")
    st.stop()

# ============================================================
# DAILY FRAMES
# ============================================================

available_dates = sorted(filtered["date"].unique().tolist())

# Include all dates in the observation window, including days
# without earthquakes matching the magnitude filter.
start_date = pd.Timestamp(
    datetime.now(timezone.utc).date() - timedelta(days=30)
)

end_date = pd.Timestamp(
    datetime.now(timezone.utc).date()
)

all_dates = pd.date_range(
    start=start_date,
    end=end_date,
    freq="D"
).strftime("%Y-%m-%d").tolist()

# Keep all calendar days so the animation does not skip quiet days.
dates = all_dates

# ============================================================
# CREATE ANIMATED GLOBE
# ============================================================

def create_animated_globe(events, dates):

    fig = go.Figure()

    # Initial frame
    first_date = dates[0]

    first_events = events[
        events["date"] <= first_date
    ].copy()

    fig.add_trace(
        go.Scattergeo(
            lon=first_events["longitude"],
            lat=first_events["latitude"],
            mode="markers",
            name="Recorded earthquakes",
            text=first_events["place"],

            customdata=np.column_stack([
                first_events["magnitude"],
                first_events["depth"],
                first_events["time"].astype(str)
            ]) if not first_events.empty else np.empty((0, 3)),

            hovertemplate=(
                "<b>🌋 EARTHQUAKE</b><br>"
                "Place: %{text}<br>"
                "Magnitude: %{customdata[0]:.1f}<br>"
                "Depth: %{customdata[1]:.1f} km<br>"
                "Time: %{customdata[2]}<br>"
                "Latitude: %{lat:.3f}<br>"
                "Longitude: %{lon:.3f}"
                "<extra></extra>"
            ),

            marker=dict(
                size=np.clip(
                    first_events["magnitude"].to_numpy() * 2.5,
                    5,
                    25
                ),
                color=first_events["magnitude"],
                colorscale="YlOrRd",
                opacity=0.85,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="Magnitude",
                        font=dict(color="white")
                    ),
                    tickfont=dict(color="white"),
                    outlinecolor="white"
                )
            )
        )
    )

    frames = []

    for date in dates:

        # Cumulative display: events remain visible as time advances.
        day_events = events[
            events["date"] <= date
        ].copy()

        customdata = (
            np.column_stack([
                day_events["magnitude"],
                day_events["depth"],
                day_events["time"].astype(str)
            ])
            if not day_events.empty
            else np.empty((0, 3))
        )

        frames.append(
            go.Frame(
                name=date,
                data=[
                    go.Scattergeo(
                        lon=day_events["longitude"],
                        lat=day_events["latitude"],
                        text=day_events["place"],
                        customdata=customdata,
                        marker=dict(
                            size=np.clip(
                                day_events["magnitude"].to_numpy() * 2.5,
                                5,
                                25
                            ),
                            color=day_events["magnitude"],
                            colorscale="YlOrRd",
                            opacity=0.85
                        )
                    )
                ],
                traces=[0]
            )
        )

    fig.frames = frames

    # Timeline slider
    slider_steps = []

    for date in dates:

        slider_steps.append(
            dict(
                method="animate",
                label=date[5:],
                args=[
                    [date],
                    {
                        "mode": "immediate",
                        "frame": {
                            "duration": 300,
                            "redraw": True
                        },
                        "transition": {
                            "duration": 0
                        }
                    }
                ]
            )
        )

    fig.update_layout(
        title=dict(
            text="GLOBAL EARTHQUAKE ACTIVITY",
            font=dict(color="white", size=20),
            x=0.5
        ),

        height=780,

        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(color="white"),

        margin=dict(
            l=0,
            r=0,
            t=70,
            b=20
        ),

        geo=dict(
            projection=dict(
                type="orthographic",
                rotation=dict(
                    lon=78,
                    lat=20
                )
            ),
            showland=True,
            landcolor="#c7b99b",
            showocean=True,
            oceancolor="#123b60",
            showlakes=True,
            lakecolor="#123b60",
            showcoastlines=True,
            coastlinecolor="white",
            coastlinewidth=0.7,
            showcountries=True,
            countrycolor="white",
            countrywidth=0.5,
            showrivers=True,
            bgcolor="#07111f"
        ),

        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=0,
                xanchor="left",
                yanchor="top",
                direction="left",
                buttons=[
                    dict(
                        label="▶ PLAY",
                        method="animate",
                        args=[
                            None,
                            {
                                "fromcurrent": True,
                                "frame": {
                                    "duration": 500,
                                    "redraw": True
                                },
                                "transition": {
                                    "duration": 0
                                }
                            }
                        ]
                    ),
                    dict(
                        label="⏸ PAUSE",
                        method="animate",
                        args=[
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {
                                    "duration": 0,
                                    "redraw": False
                                },
                                "transition": {
                                    "duration": 0
                                }
                            }
                        ]
                    )
                ]
            )
        ],

        sliders=[
            dict(
                active=0,
                currentvalue=dict(
                    prefix="Date: ",
                    font=dict(color="white", size=14)
                ),
                pad=dict(
                    t=45,
                    b=10
                ),
                steps=slider_steps
            )
        ]
    )

    return fig

# ============================================================
# BUILD ANIMATION
# ============================================================

st.markdown("---")
st.subheader("🌍 Animated Global Earthquake Globe")

st.markdown("""
**How to use:**

- Press PLAY to move through the historical timeline.
- Press PAUSE to stop.
- Drag the timeline slider to jump to a date.
- Hover over markers to inspect earthquake details.
- Red/yellow marker size represents earthquake magnitude.
""")

with st.spinner("Preparing 30-day globe animation..."):

    animated_fig = create_animated_globe(
        filtered,
        dates
    )

st.plotly_chart(
    animated_fig,
    use_container_width=True,
    config={
        "scrollZoom": True,
        "displayModeBar": True,
        "responsive": True
    }
)

# ============================================================
# DAILY STATISTICS
# ============================================================

st.markdown("---")
st.subheader("📊 Historical Daily Activity")

daily_counts = (
    filtered.groupby("date")
    .size()
    .reindex(dates, fill_value=0)
    .reset_index()
)

daily_counts.columns = [
    "Date",
    "Earthquake Count"
]

chart = go.Figure()

chart.add_trace(
    go.Bar(
        x=daily_counts["Date"],
        y=daily_counts["Earthquake Count"],
        marker=dict(
            color=daily_counts["Earthquake Count"],
            colorscale="YlOrRd"
        ),
        hovertemplate=(
            "Date: %{x}<br>"
            "Earthquakes: %{y}"
            "<extra></extra>"
        )
    )
)

chart.update_layout(
    height=350,
    paper_bgcolor="#07111f",
    plot_bgcolor="#101f33",
    font=dict(color="white"),
    xaxis_title="Date",
    yaxis_title="Earthquake count"
)

st.plotly_chart(
    chart,
    use_container_width=True
)

# ============================================================
# DATE EXPLORER
# ============================================================

st.markdown("---")
st.subheader("📅 Inspect an Individual Day")

selected_date = st.selectbox(
    "Choose date",
    dates,
    index=len(dates) - 1
)

selected_events = filtered[
    filtered["date"] == selected_date
].sort_values(
    "magnitude",
    ascending=False
)

a, b, c = st.columns(3)

a.metric(
    "Earthquakes",
    len(selected_events)
)

b.metric(
    "Magnitude 5+",
    int((selected_events["magnitude"] >= 5).sum())
)

c.metric(
    "Largest magnitude",
    (
        f"{selected_events['magnitude'].max():.1f}"
        if not selected_events.empty
        else "None"
    )
)

if selected_events.empty:

    st.info("No matching earthquakes were recorded on this date.")

else:

    st.dataframe(
        selected_events[
            [
                "time",
                "place",
                "magnitude",
                "depth",
                "latitude",
                "longitude"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download selected-day records",
        selected_events.to_csv(index=False).encode("utf-8"),
        f"earthquakes_{selected_date}.csv",
        "text/csv"
    )

# ============================================================
# DATA DOWNLOAD
# ============================================================

st.markdown("---")
st.subheader("📥 Export Historical Data")

st.download_button(
    "Download all filtered earthquake observations",
    filtered.to_csv(index=False).encode("utf-8"),
    "earthquake_history_30days.csv",
    "text/csv"
)

# ============================================================
# INFORMATION
# ============================================================

with st.expander("ℹ️ Data and methodology"):

    st.write("Source: USGS Earthquake Hazards Program")

    st.write("Observation window: Approximately 30 days.")

    st.write("Minimum downloaded magnitude: 2.5.")

    st.write("Animation: Cumulative daily earthquake observations.")

    st.write(
        "The animation displays historical observations, not future "
        "events. The marker positions are geographic coordinates "
        "reported by USGS."
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "EARTHQUAKE TIME MACHINE V4 | USGS observations | "
    "Research and educational visualization"
)