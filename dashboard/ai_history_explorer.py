
from datetime import timedelta

import requests
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from pathlib import Path

# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "random_forest_model_5years.pkl"

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

GRID_SIZE = 5
LAT_BINS = 36
LON_BINS = 72
TOTAL_CELLS = LAT_BINS * LON_BINS

MIN_MAGNITUDE = 2.5
TOP_DEFAULT = 30

# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Earthquake Time Machine",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AI Earthquake Time Machine")

st.markdown(
    """
    Explore actual earthquake observations alongside the AI model's
    highest-ranked seismic grid cells.

    **Red = actual USGS earthquakes**

    **Orange = AI-ranked grid cells**

    The AI scores are experimental model-ranking scores, not calibrated
    earthquake probabilities or public warnings.
    """
)

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}"
        )

    package = joblib.load(MODEL_FILE)

    if isinstance(package, dict):
        model = package["model"]
        features = package.get("features", None)
    else:
        model = package
        features = None

    if features is None:
        features = [
            "events_30d",
            "average_magnitude_30d",
            "max_magnitude_30d",
            "average_depth_30d",
            "magnitude_4_plus_30d",
            "latitude_sin",
            "latitude_cos",
            "longitude_sin",
            "longitude_cos"
        ]

    return model, features

# ============================================================
# FETCH USGS DATA IN SMALL TIME CHUNKS
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_usgs_data(start_date, end_date):

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    if start.tzinfo is None:
        start = start.tz_localize("UTC")

    if end.tzinfo is None:
        end = end.tz_localize("UTC")

    all_records = []

    chunk_start = start

    while chunk_start < end:

        chunk_end = min(
            chunk_start + timedelta(days=14),
            end
        )

        params = {
            "format": "geojson",
            "starttime": chunk_start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": chunk_end.strftime("%Y-%m-%dT%H:%M:%S"),
            "minmagnitude": MIN_MAGNITUDE,
            "orderby": "time-asc",
            "limit": 20000
        }

        response = requests.get(
            USGS_URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        for feature in data.get("features", []):

            properties = feature.get("properties", {})
            geometry = feature.get("geometry")

            if not geometry:
                continue

            coordinates = geometry.get("coordinates", [])

            if len(coordinates) < 3:
                continue

            longitude = coordinates[0]
            latitude = coordinates[1]
            depth = coordinates[2]

            if latitude is None or longitude is None:
                continue

            all_records.append({
                "id": feature.get("id"),
                "time": pd.to_datetime(
                    properties.get("time"),
                    unit="ms",
                    utc=True
                ),
                "latitude": float(latitude),
                "longitude": float(longitude),
                "depth": float(depth) if depth is not None else np.nan,
                "magnitude": float(properties.get("mag") or 0),
                "place": properties.get("place") or "Unknown location"
            })

        chunk_start = chunk_end

    columns = [
        "id",
        "time",
        "latitude",
        "longitude",
        "depth",
        "magnitude",
        "place"
    ]

    df = pd.DataFrame(all_records, columns=columns)

    if df.empty:
        return df

    df = df.drop_duplicates(subset=["id"])

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    df["date"] = df["time"].dt.floor("D")

    df["lat_bin"] = np.floor(
        (df["latitude"] + 90) / GRID_SIZE
    ).astype(int)

    df["lon_bin"] = np.floor(
        (df["longitude"] + 180) / GRID_SIZE
    ).astype(int)

    df["lat_bin"] = df["lat_bin"].clip(0, LAT_BINS - 1)
    df["lon_bin"] = df["lon_bin"].clip(0, LON_BINS - 1)

    df["cell_id"] = (
        df["lat_bin"] * LON_BINS + df["lon_bin"]
    )

    return df

# ============================================================
# BUILD FEATURES FOR ONE HISTORICAL DATE
# ============================================================

def build_daily_features(events, prediction_date):

    prediction_date = pd.Timestamp(prediction_date)

    if prediction_date.tzinfo is None:
        prediction_date = prediction_date.tz_localize("UTC")

    history_start = prediction_date - timedelta(days=30)

    history = events[
        (events["time"] >= history_start) &
        (events["time"] < prediction_date)
    ].copy()

    grouped = history.groupby("cell_id").agg(
        events_30d=("magnitude", "count"),
        average_magnitude_30d=("magnitude", "mean"),
        max_magnitude_30d=("magnitude", "max"),
        average_depth_30d=("depth", "mean"),
        magnitude_4_plus_30d=(
            "magnitude",
            lambda values: (values >= 4.0).sum()
        )
    )

    grid = pd.DataFrame({
        "cell_id": np.arange(TOTAL_CELLS)
    })

    grid = grid.merge(
        grouped,
        left_on="cell_id",
        right_index=True,
        how="left"
    )

    numeric_columns = [
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d"
    ]

    grid[numeric_columns] = grid[numeric_columns].fillna(0)

    grid["lat_bin"] = grid["cell_id"] // LON_BINS
    grid["lon_bin"] = grid["cell_id"] % LON_BINS

    grid["latitude"] = (
        -90 + grid["lat_bin"] * GRID_SIZE + GRID_SIZE / 2
    )

    grid["longitude"] = (
        -180 + grid["lon_bin"] * GRID_SIZE + GRID_SIZE / 2
    )

    lat_radians = np.radians(grid["latitude"])
    lon_radians = np.radians(grid["longitude"])

    grid["latitude_sin"] = np.sin(lat_radians)
    grid["latitude_cos"] = np.cos(lat_radians)
    grid["longitude_sin"] = np.sin(lon_radians)
    grid["longitude_cos"] = np.cos(lon_radians)

    return grid

# ============================================================
# GENERATE AI RANKINGS FOR ONE DATE
# ============================================================

def predict_daily_zones(events, prediction_date, model, features):

    grid = build_daily_features(
        events,
        prediction_date
    )

    X = grid[features]

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The loaded model does not contain positive class 1."
        )

    positive_index = classes.index(1)

    grid["ai_score"] = probabilities[:, positive_index]

    ranked = grid.sort_values(
        "ai_score",
        ascending=False
    ).head(TOP_DEFAULT).copy()

    return ranked

# ============================================================
# CREATE ANIMATED GLOBE
# ============================================================

def create_animated_globe(
    events,
    dates,
    daily_rankings,
    top_n
):

    first_date = dates[0]

    first_events = events[
        events["date"] == first_date
    ]

    first_ai = daily_rankings[first_date].head(top_n)

    actual_trace = go.Scattergeo(
        lon=first_events["longitude"],
        lat=first_events["latitude"],
        mode="markers",
        name="Actual earthquakes",
        text=first_events["place"],
        customdata=np.column_stack([
            first_events["magnitude"],
            first_events["depth"],
            first_events["time"].astype(str)
        ]),
        hovertemplate=(
            "<b>ACTUAL EARTHQUAKE</b><br>"
            "%{text}<br>"
            "Magnitude: %{customdata[0]:.2f}<br>"
            "Depth: %{customdata[1]:.1f} km<br>"
            "Time: %{customdata[2]}<br>"
            "Latitude: %{lat:.2f}<br>"
            "Longitude: %{lon:.2f}"
            "<extra></extra>"
        ),
        marker=dict(
            size=7,
            color="red",
            opacity=0.9,
            line=dict(width=0.5, color="white")
        )
    )

    ai_trace = go.Scattergeo(
        lon=first_ai["longitude"],
        lat=first_ai["latitude"],
        mode="markers",
        name="AI-ranked grid cells",
        customdata=np.column_stack([
            first_ai["cell_id"],
            first_ai["ai_score"],
            first_ai["events_30d"]
        ]),
        hovertemplate=(
            "<b>AI-RANKED GRID CELL</b><br>"
            "Cell ID: %{customdata[0]}<br>"
            "AI ranking score: %{customdata[1]:.4f}<br>"
            "Events in previous 30 days: %{customdata[2]}<br>"
            "Latitude: %{lat:.2f}<br>"
            "Longitude: %{lon:.2f}"
            "<extra></extra>"
        ),
        marker=dict(
            size=10,
            color=first_ai["ai_score"],
            colorscale="YlOrRd",
            cmin=0,
            cmax=1,
            opacity=0.85,
            line=dict(width=0.8, color="white"),
            colorbar=dict(
                title=dict(
                    text="AI score",
                    font=dict(color="white")
                ),
                tickfont=dict(color="white"),
                outlinecolor="white",
                thickness=15,
                len=0.7
            )
        )
    )

    frames = []

    for date in dates:

        day_events = events[
            events["date"] == date
        ]

        day_ai = daily_rankings[date].head(top_n)

        actual_frame = go.Scattergeo(
            lon=day_events["longitude"],
            lat=day_events["latitude"],
            text=day_events["place"],
            customdata=np.column_stack([
                day_events["magnitude"],
                day_events["depth"],
                day_events["time"].astype(str)
            ]) if not day_events.empty else [],
            marker=dict(
                size=7,
                color="red",
                opacity=0.9,
                line=dict(width=0.5, color="white")
            )
        )

        ai_frame = go.Scattergeo(
            lon=day_ai["longitude"],
            lat=day_ai["latitude"],
            customdata=np.column_stack([
                day_ai["cell_id"],
                day_ai["ai_score"],
                day_ai["events_30d"]
            ]),
            marker=dict(
                size=10,
                color=day_ai["ai_score"],
                colorscale="YlOrRd",
                cmin=0,
                cmax=1,
                opacity=0.85,
                line=dict(width=0.8, color="white")
            )
        )

        frames.append(
            go.Frame(
                name=date.strftime("%Y-%m-%d"),
                data=[actual_frame, ai_frame],
                traces=[0, 1]
            )
        )

    slider_steps = []

    for date in dates:

        date_name = date.strftime("%Y-%m-%d")

        slider_steps.append({
            "method": "animate",
            "label": date.strftime("%d %b"),
            "args": [
                [date_name],
                {
                    "mode": "immediate",
                    "frame": {
                        "duration": 450,
                        "redraw": True
                    },
                    "transition": {
                        "duration": 250
                    }
                }
            ]
        })

    fig = go.Figure(
        data=[actual_trace, ai_trace],
        frames=frames
    )

    fig.update_layout(
        title={
            "text": "AI + Actual Earthquake Historical Replay",
            "font": {
                "size": 22,
                "color": "white"
            }
        },
        height=720,
        paper_bgcolor="#080d19",
        plot_bgcolor="#080d19",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=65, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        geo=dict(
            projection_type="orthographic",
            projection_rotation=dict(
                lon=0,
                lat=15
            ),
            showland=True,
            landcolor="#253447",
            showocean=True,
            oceancolor="#071426",
            showcountries=True,
            countrycolor="#8293a8",
            showcoastlines=True,
            coastlinecolor="#9aabba",
            showframe=False,
            bgcolor="#080d19",
            lataxis=dict(
                showgrid=True,
                gridcolor="#26364a"
            ),
            lonaxis=dict(
                showgrid=True,
                gridcolor="#26364a"
            )
        ),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.05,
                "y": -0.08,
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ PLAY",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "fromcurrent": True,
                                "frame": {
                                    "duration": 450,
                                    "redraw": True
                                },
                                "transition": {
                                    "duration": 250
                                }
                            }
                        ]
                    },
                    {
                        "label": "⏸ PAUSE",
                        "method": "animate",
                        "args": [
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
                    }
                ]
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {
                    "prefix": "Replay date: ",
                    "font": {
                        "color": "white",
                        "size": 15
                    }
                },
                "pad": {
                    "t": 50,
                    "b": 10
                },
                "steps": slider_steps
            }
        ]
    )

    return fig

# ============================================================
# MAIN APPLICATION
# ============================================================

try:

    model, model_features = load_model()

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()

# Last 30 completed UTC days
today = pd.Timestamp.now(tz="UTC").normalize()

dates = list(
    pd.date_range(
        end=today - timedelta(days=1),
        periods=30,
        freq="D"
    )
)

replay_start = dates[0]

# We need 30 days of history before the first replay date.
fetch_start = replay_start - timedelta(days=30)

fetch_end = today

st.info(
    "Loading USGS data for the replay period and its preceding "
    "30-day feature windows."
)

try:

    with st.spinner("Downloading earthquake data from USGS..."):

        events = fetch_usgs_data(
            fetch_start.isoformat(),
            fetch_end.isoformat()
        )

except Exception as error:

    st.error(f"USGS data download failed: {error}")
    st.stop()

if events.empty:

    st.warning("No earthquake records were returned by USGS.")
    st.stop()

st.success(
    f"Loaded {len(events):,} earthquake records from USGS."
)

# ============================================================
# MODEL INFERENCE FOR EVERY REPLAY DAY
# ============================================================

daily_rankings = {}

progress = st.progress(0)
status = st.empty()

try:

    for index, date in enumerate(dates):

        status.write(
            f"AI analysing historical day "
            f"{index + 1} of {len(dates)}: "
            f"{date.strftime('%Y-%m-%d')}"
        )

        daily_rankings[date] = predict_daily_zones(
            events,
            date,
            model,
            model_features
        )

        progress.progress(
            (index + 1) / len(dates)
        )

except Exception as error:

    st.error(f"AI prediction failed: {error}")
    st.stop()

status.success("Historical AI analysis completed.")
progress.empty()

# ============================================================
# DASHBOARD CONTROLS
# ============================================================

st.divider()

col1, col2, col3 = st.columns(3)

with col1:

    top_n = st.slider(
        "Number of AI-ranked grid cells",
        min_value=5,
        max_value=100,
        value=TOP_DEFAULT,
        step=5
    )

with col2:

    selected_day = st.selectbox(
        "Inspect a historical day",
        options=dates,
        index=len(dates) - 1,
        format_func=lambda x: x.strftime("%d %B %Y")
    )

with col3:

    st.metric(
        "Replay period",
        "30 days"
    )

# ============================================================
# ANIMATED GLOBE
# ============================================================

st.subheader("🌎 Historical Earthquake + AI Replay")

st.caption(
    "Use PLAY and PAUSE, or move the date slider below the globe. "
    "Red markers show actual events on each day. Orange markers show "
    "the AI's highest-ranked grid cells for that day."
)

globe = create_animated_globe(
    events,
    dates,
    daily_rankings,
    top_n
)

st.plotly_chart(
    globe,
    use_container_width=True,
    config={
        "displayModeBar": True,
        "scrollZoom": True
    }
)

# ============================================================
# SELECTED DAY ANALYSIS
# ============================================================

st.divider()

st.subheader(
    f"📊 Daily Analysis — {selected_day.strftime('%d %B %Y')}"
)

selected_events = events[
    events["date"] == selected_day
].copy()

selected_ai = daily_rankings[selected_day].head(top_n).copy()

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.metric(
        "Actual earthquakes",
        len(selected_events)
    )

with metric2:

    st.metric(
        "Highest AI ranking score",
        f"{selected_ai['ai_score'].max():.4f}"
    )

with metric3:

    st.metric(
        "AI-ranked cells displayed",
        len(selected_ai)
    )

# ============================================================
# AI RANKING TABLE
# ============================================================

st.subheader("🔥 Highest-Ranked AI Grid Cells")

display_columns = [
    "cell_id",
    "latitude",
    "longitude",
    "ai_score",
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d"
]

ranking_table = selected_ai[display_columns].copy()

ranking_table = ranking_table.rename(
    columns={
        "cell_id": "Grid Cell",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "ai_score": "AI Ranking Score",
        "events_30d": "Previous 30-Day Events",
        "average_magnitude_30d": "Average Magnitude",
        "max_magnitude_30d": "Maximum Magnitude",
        "average_depth_30d": "Average Depth (km)"
    }
)

st.dataframe(
    ranking_table,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# ACTUAL EARTHQUAKE TABLE
# ============================================================

st.subheader("🔴 Actual USGS Earthquake Records")

if selected_events.empty:

    st.info("No earthquakes of magnitude 2.5 or greater were recorded on this day.")

else:

    actual_table = selected_events[
        [
            "time",
            "place",
            "magnitude",
            "depth",
            "latitude",
            "longitude"
        ]
    ].sort_values(
        "magnitude",
        ascending=False
    )

    st.dataframe(
        actual_table,
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# DAILY EARTHQUAKE ACTIVITY CHART
# ============================================================

st.divider()

st.subheader("📈 Actual Daily Earthquake Activity")

daily_counts = (
    events[
        (events["date"] >= replay_start) &
        (events["date"] <= dates[-1])
    ]
    .groupby("date")
    .size()
    .reindex(dates, fill_value=0)
)

chart_data = pd.DataFrame({
    "Date": dates,
    "Earthquakes": daily_counts.values
})

st.bar_chart(
    chart_data.set_index("Date"),
    y="Earthquakes"
)

# ============================================================
# DOWNLOADS
# ============================================================

st.divider()

st.subheader("⬇️ Export Data")

download_col1, download_col2 = st.columns(2)

with download_col1:

    csv_actual = selected_events.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download actual earthquakes CSV",
        data=csv_actual,
        file_name=f"actual_earthquakes_{selected_day.date()}.csv",
        mime="text/csv"
    )

with download_col2:

    csv_ai = ranking_table.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download AI ranking CSV",
        data=csv_ai,
        file_name=f"ai_rankings_{selected_day.date()}.csv",
        mime="text/csv"
    )

# ============================================================
# METHODOLOGY
# ============================================================

with st.expander("🧠 How this AI historical replay works"):

    st.markdown(
        """
        **1. Historical observations**

        Earthquake observations are downloaded from the USGS earthquake
        catalogue. This page uses events with magnitude 2.5 or greater.

        **2. Spatial grid**

        The world is divided into 5° × 5° cells, giving 2,592 grid cells.

        **3. Historical features**

        For each replay date, the model receives seismic activity features
        calculated from the preceding 30 days.

        **4. AI ranking**

        The trained five-year Random Forest model assigns a score to each
        grid cell. The dashboard displays the highest-ranked cells.

        **5. Actual observations**

        Red markers show actual earthquakes recorded on the selected date.

        **Important scientific limitation**

        This visualization does not establish that an earthquake was
        predicted in advance. It is a historical model-ranking experiment.
        Scores are not calibrated probabilities, and this dashboard must
        not be used for emergency decisions or public earthquake warnings.
        """
    )

st.caption(
    "Data source: USGS Earthquake Hazards Program. "
    "Model: experimental five-year Random Forest."
)