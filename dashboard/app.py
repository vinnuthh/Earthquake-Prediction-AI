from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Earthquake Intelligence AI",
    page_icon="🌍",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "random_forest_model_5years.pkl"
ENGINE_SCRIPT = ROOT / "src" / "final_prediction_engine.py"
ENGINE_OUTPUT_DIR = ROOT / "reports" / "live_prediction"
ENGINE_SCORES_FILE = ENGINE_OUTPUT_DIR / "current_global_activity_scores.csv"
ENGINE_METADATA_FILE = ENGINE_OUTPUT_DIR / "current_prediction_metadata.json"

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

GRID_SIZE = 5
LAT_BINS = 36
LON_BINS = 72
TOTAL_CELLS = LAT_BINS * LON_BINS

FEATURE_COLUMNS = [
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

# ============================================================
# STYLE
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: white;
}
h1, h2, h3 {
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

st.title("🌍 EARTHQUAKE INTELLIGENCE AI")
st.caption(
    "Global earthquake monitoring | AI activity ranking | USGS live observations"
)
st.info(
    "Experimental research dashboard. AI scores rank seismic activity "
    "patterns; they are not validated earthquake probabilities or warnings."
)

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    package = joblib.load(MODEL_FILE)

    if isinstance(package, dict):
        model = package["model"]
        features = package.get("features", FEATURE_COLUMNS)
        threshold = package.get("threshold", 0.5)
    else:
        model = package
        features = FEATURE_COLUMNS
        threshold = 0.5

    return model, features, float(threshold)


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

    response = requests.get(USGS_URL, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    records = []
    for feature in data.get("features", []):
        properties = feature.get("properties", {})
        coordinates = feature.get("geometry", {}).get("coordinates", [])

        if len(coordinates) < 3:
            continue

        magnitude = properties.get("mag")
        if magnitude is None:
            continue

        records.append({
            "place": properties.get("place") or "Unknown location",
            "magnitude": float(magnitude),
            "time": pd.to_datetime(
                properties.get("time"), unit="ms", utc=True
            ),
            "longitude": float(coordinates[0]),
            "latitude": float(coordinates[1]),
            "depth": (
                float(coordinates[2])
                if coordinates[2] is not None else np.nan
            ),
            "event_id": feature.get("id", ""),
            "url": properties.get("url", "")
        })

    return pd.DataFrame(
        records,
        columns=[
            "place", "magnitude", "time", "longitude",
            "latitude", "depth", "event_id", "url"
        ]
    )


# ============================================================
# CREATE GRID AND ASSIGN PLACE NAMES
# ============================================================

def create_grid_features(earthquakes):
    grid = pd.DataFrame({"cell_id": np.arange(TOTAL_CELLS)})
    grid["lat_bin"] = grid["cell_id"] // LON_BINS
    grid["lon_bin"] = grid["cell_id"] % LON_BINS
    grid["latitude"] = (
        -90 + grid["lat_bin"] * GRID_SIZE + GRID_SIZE / 2
    )
    grid["longitude"] = (
        -180 + grid["lon_bin"] * GRID_SIZE + GRID_SIZE / 2
    )

    grid["place"] = "No recent named location"
    grid["events_30d"] = 0
    grid["average_magnitude_30d"] = 0.0
    grid["max_magnitude_30d"] = 0.0
    grid["average_depth_30d"] = 0.0
    grid["magnitude_4_plus_30d"] = 0

    if earthquakes.empty:
        return grid

    events = earthquakes.copy()
    events["lat_bin"] = np.floor(
        (events["latitude"] + 90) / GRID_SIZE
    ).astype(int).clip(0, LAT_BINS - 1)
    events["lon_bin"] = np.floor(
        (events["longitude"] + 180) / GRID_SIZE
    ).astype(int).clip(0, LON_BINS - 1)
    events["cell_id"] = events["lat_bin"] * LON_BINS + events["lon_bin"]

    grouped = events.groupby("cell_id").agg(
        events_30d=("magnitude", "count"),
        average_magnitude_30d=("magnitude", "mean"),
        max_magnitude_30d=("magnitude", "max"),
        average_depth_30d=("depth", "mean"),
        magnitude_4_plus_30d=(
            "magnitude",
            lambda values: int((values >= 4.0).sum())
        )
    ).reset_index()

    place_names = (
        events[events["place"].notna()]
        .groupby("cell_id")["place"]
        .agg(lambda values: values.value_counts().index[0])
        .reset_index()
    )

    grid = grid.drop(
        columns=[
            "events_30d", "average_magnitude_30d",
            "max_magnitude_30d", "average_depth_30d",
            "magnitude_4_plus_30d"
        ]
    ).merge(grouped, on="cell_id", how="left")

    grid = grid.merge(
        place_names, on="cell_id", how="left",
        suffixes=("", "_reported")
    )
    grid["place"] = grid["place_reported"].fillna(
        "No recent named location"
    )
    grid.drop(columns=["place_reported"], inplace=True)

    feature_columns = [
        "events_30d", "average_magnitude_30d",
        "max_magnitude_30d", "average_depth_30d",
        "magnitude_4_plus_30d"
    ]
    grid[feature_columns] = grid[feature_columns].fillna(0)
    return grid


# ============================================================
# AI SCORING
# ============================================================

@st.cache_data(ttl=60, show_spinner=False)
def load_engine_results():
    """Load the latest global scores generated by the final prediction engine."""
    if not ENGINE_SCORES_FILE.exists() or not ENGINE_METADATA_FILE.exists():
        return None, None

    engine_scores = pd.read_csv(ENGINE_SCORES_FILE)
    with open(ENGINE_METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    required = {"cell_id", "relative_model_score", "rank"}
    missing = required.difference(engine_scores.columns)
    if missing:
        raise ValueError(
            f"Engine output is missing columns: {sorted(missing)}"
        )
    return engine_scores, metadata


def apply_engine_scores(current_predictions, engine_scores):
    """Use saved engine scores while retaining current USGS place labels."""
    if engine_scores is None:
        return current_predictions, False

    columns = ["cell_id", "relative_model_score", "rank"]
    if "score_percentile" in engine_scores.columns:
        columns.append("score_percentile")

    merged = current_predictions.drop(
        columns=["ai_score", "rank"], errors="ignore"
    ).merge(
        engine_scores[columns],
        on="cell_id",
        how="left",
        validate="one_to_one"
    )

    if merged["relative_model_score"].isna().any():
        raise ValueError(
            "Engine output does not contain a score for every grid cell. "
            "Run the final prediction engine again."
        )

    merged["ai_score"] = merged["relative_model_score"]
    merged = merged.sort_values("rank").reset_index(drop=True)
    return merged, True


def predict_activity(grid, model, feature_names):
    grid = grid.copy()
    grid["latitude_sin"] = np.sin(np.radians(grid["latitude"]))
    grid["latitude_cos"] = np.cos(np.radians(grid["latitude"]))
    grid["longitude_sin"] = np.sin(np.radians(grid["longitude"]))
    grid["longitude_cos"] = np.cos(np.radians(grid["longitude"]))

    missing = [
        feature for feature in feature_names if feature not in grid.columns
    ]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    scores = model.predict_proba(grid[feature_names])[:, 1]
    grid["ai_score"] = scores
    grid = grid.sort_values(
        "ai_score", ascending=False
    ).reset_index(drop=True)
    grid["rank"] = np.arange(1, len(grid) + 1)
    return grid


# ============================================================
# GEOGRAPHIC COORDINATE HELPERS
# ============================================================

def format_latitude(value):
    if value == 0:
        return "0°"
    return f"{abs(int(value))}°{'N' if value > 0 else 'S'}"


def format_longitude(value):
    value = ((int(value) + 180) % 360) - 180
    if value == 0:
        return "0°"
    if abs(value) == 180:
        return "180°"
    return f"{abs(value)}°{'E' if value > 0 else 'W'}"


def create_graticule_traces(rotation_lon):
    """
    Draw latitude/longitude graticules and coordinate labels as Scattergeo
    traces. Plotly's geo lataxis/lonaxis do not support tick-label styling
    consistently, so labels are rendered as ordinary geographic text.
    """
    traces = []

    # Latitude circles every 30 degrees.
    for latitude in range(-60, 90, 30):
        longitudes = np.linspace(-180, 180, 181)
        latitudes = np.full(longitudes.shape, latitude, dtype=float)
        traces.append(
            go.Scattergeo(
                lon=longitudes,
                lat=latitudes,
                mode="lines",
                line=dict(
                    color="rgba(220,235,255,0.34)",
                    width=0.7
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )

    # Longitude semicircles every 30 degrees.
    for longitude in range(-180, 180, 30):
        latitudes = np.linspace(-89.5, 89.5, 181)
        longitudes = np.full(latitudes.shape, longitude, dtype=float)
        traces.append(
            go.Scattergeo(
                lon=longitudes,
                lat=latitudes,
                mode="lines",
                line=dict(
                    color="rgba(220,235,255,0.34)",
                    width=0.7
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )

    # Latitude labels along the centre meridian of the current view.
    centre_lon = ((float(rotation_lon) + 180) % 360) - 180
    lat_label_values = [-60, -30, 0, 30, 60]
    traces.append(
        go.Scattergeo(
            lon=[centre_lon] * len(lat_label_values),
            lat=lat_label_values,
            mode="text",
            text=[format_latitude(v) for v in lat_label_values],
            textfont=dict(
                family="Arial, sans-serif",
                size=11,
                color="#F4F8FF"
            ),
            textposition="middle right",
            hoverinfo="skip",
            showlegend=False
        )
    )

    # Longitude labels use fixed geographic meridians, not offsets from
    # the current camera centre. This keeps labels at standard 30-degree
    # values (30E, 60E, 90E, etc.) while the globe is rotated.
    label_lons = list(range(-180, 180, 30))
    traces.append(
        go.Scattergeo(
            lon=label_lons,
            lat=[0] * len(label_lons),
            mode="text",
            text=[format_longitude(v) for v in label_lons],
            textfont=dict(
                family="Arial, sans-serif",
                size=10,
                color="#F4F8FF"
            ),
            textposition="bottom center",
            hoverinfo="skip",
            showlegend=False
        )
    )

    return traces


# ============================================================
# 3D GLOBE
# ============================================================

def create_globe(earthquakes, predictions, rotation_lon):
    fig = go.Figure()

    # Add graticule lines and coordinate labels first, behind the markers.
    for trace in create_graticule_traces(rotation_lon):
        fig.add_trace(trace)

    top_cells = predictions.head(150)

    fig.add_trace(
        go.Scattergeo(
            lon=top_cells["longitude"],
            lat=top_cells["latitude"],
            mode="markers",
            name="AI activity zones",
            text=top_cells["place"],
            customdata=np.column_stack([
                top_cells["rank"],
                top_cells["cell_id"],
                top_cells["ai_score"],
                top_cells["events_30d"],
                top_cells["max_magnitude_30d"]
            ]),
            hovertemplate=(
                "<b>🤖 AI ACTIVITY ZONE</b><br>"
                "Place: %{text}<br>"
                "Rank: %{customdata[0]}<br>"
                "Grid Cell: %{customdata[1]}<br>"
                "AI Score: %{customdata[2]:.4f}<br>"
                "Historical Events: %{customdata[3]}<br>"
                "Maximum Magnitude: %{customdata[4]:.1f}<br>"
                "Latitude: %{lat:.2f}°<br>"
                "Longitude: %{lon:.2f}°"
                "<extra></extra>"
            ),
            marker=dict(
                size=9,
                color=top_cells["ai_score"],
                colorscale=[
                    [0.0, "#FFE082"],
                    [0.5, "#FFB52E"],
                    [1.0, "#F97316"]
                ],
                cmin=0,
                cmax=1,
                opacity=0.92,
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text="AI Relative Score",
                        font=dict(color="#FFCA65")
                    ),
                    tickformat=".0%",
                    tickfont=dict(color="white"),
                    outlinecolor="white",
                    thickness=15,
                    len=0.7
                )
            )
        )
    )

    if not earthquakes.empty:
        fig.add_trace(
            go.Scattergeo(
                lon=earthquakes["longitude"],
                lat=earthquakes["latitude"],
                mode="markers",
                name="Actual USGS earthquakes",
                text=earthquakes["place"],
                customdata=np.column_stack([
                    earthquakes["magnitude"],
                    earthquakes["depth"],
                    earthquakes["time"].astype(str)
                ]),
                hovertemplate=(
                    "<b>🔴 ACTUAL EARTHQUAKE</b><br>"
                    "Place: %{text}<br>"
                    "Magnitude: %{customdata[0]:.1f}<br>"
                    "Depth: %{customdata[1]:.1f} km<br>"
                    "Time: %{customdata[2]}<br>"
                    "Latitude: %{lat:.3f}°<br>"
                    "Longitude: %{lon:.3f}°"
                    "<extra></extra>"
                ),
                marker=dict(
                    size=6,
                    color="#E63950",
                    opacity=0.92,
                    line=dict(color="white", width=0.5)
                )
            )
        )

    fig.update_layout(
        height=750,
        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=20, b=0),
        legend=dict(
            orientation="h",
            y=1.02,
            x=0.02,
            bgcolor="rgba(0,0,0,0)"
        ),
        geo=dict(
            projection=dict(
                type="orthographic",
                rotation=dict(
                    lon=rotation_lon,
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
            bgcolor="#07111f",
            lataxis=dict(
                showgrid=False
            ),
            lonaxis=dict(
                showgrid=False
            )
        )
    )

    return fig


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Dashboard Controls")

rotation_lon = st.sidebar.slider(
    "🌐 Rotate Earth", -180, 180, 78, 5
)
show_globe = st.sidebar.checkbox("Show 3D Earth", True)
show_rankings = st.sidebar.checkbox("Show AI rankings", True)
show_details = st.sidebar.checkbox("Show earthquake details", True)

st.sidebar.markdown("---")

if st.sidebar.button(
    "🔄 Refresh USGS + AI engine",
    use_container_width=True
):
    if not ENGINE_SCRIPT.exists():
        st.sidebar.error(f"Engine script not found: {ENGINE_SCRIPT}")
    else:
        with st.spinner("Running the live USGS + AI screening engine..."):
            try:
                result = subprocess.run(
                    [sys.executable, str(ENGINE_SCRIPT)],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False
                )
                if result.returncode != 0:
                    st.error("The final prediction engine failed.")
                    st.code(result.stderr or result.stdout)
                    st.stop()
                fetch_earthquakes.clear()
                load_engine_results.clear()
                st.rerun()
            except subprocess.TimeoutExpired:
                st.error("The prediction engine exceeded the 5-minute time limit.")
            except Exception as error:
                st.error(f"Could not run the prediction engine: {error}")


# ============================================================
# LOAD DATA
# ============================================================

try:
    with st.spinner("Loading AI model..."):
        model, feature_names, saved_threshold = load_model()

    with st.spinner("Fetching USGS earthquake data..."):
        earthquakes = fetch_earthquakes()

    with st.spinner("Creating global grid..."):
        grid = create_grid_features(earthquakes)

    with st.spinner("Calculating AI activity scores..."):
        predictions = predict_activity(grid, model, feature_names)

    with st.spinner("Loading final prediction engine results..."):
        engine_scores, engine_metadata = load_engine_results()
        predictions, using_engine = apply_engine_scores(
            predictions, engine_scores
        )

except Exception as error:
    st.error(f"Dashboard error: {error}")
    st.exception(error)
    st.stop()


# ============================================================
# MAGNITUDE FILTER
# ============================================================

st.sidebar.markdown("---")
st.sidebar.subheader("🌋 Magnitude Filter")

if earthquakes.empty:
    filtered_earthquakes = earthquakes.copy()
else:
    minimum_magnitude = float(earthquakes["magnitude"].min())
    maximum_magnitude = float(earthquakes["magnitude"].max())

    if minimum_magnitude == maximum_magnitude:
        selected_range = (minimum_magnitude, maximum_magnitude)
        st.sidebar.write(f"Available magnitude: {minimum_magnitude:.1f}")
    else:
        selected_range = st.sidebar.slider(
            "Select magnitude range",
            min_value=float(np.floor(minimum_magnitude * 10) / 10),
            max_value=float(np.ceil(maximum_magnitude * 10) / 10),
            value=(
                float(np.floor(minimum_magnitude * 10) / 10),
                float(np.ceil(maximum_magnitude * 10) / 10)
            ),
            step=0.1
        )

    filtered_earthquakes = earthquakes[
        earthquakes["magnitude"].between(
            selected_range[0], selected_range[1]
        )
    ].copy()


# ============================================================
# METRICS
# ============================================================

st.subheader("📊 Global Seismic Overview")

total_events = len(earthquakes)
strong_events = (
    int((earthquakes["magnitude"] >= 5).sum())
    if not earthquakes.empty else 0
)
largest_magnitude = (
    float(earthquakes["magnitude"].max())
    if not earthquakes.empty else 0
)
active_cells = int((grid["events_30d"] > 0).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("USGS Earthquakes", f"{total_events:,}")
c2.metric("Magnitude 5+", f"{strong_events:,}")
c3.metric("Largest Magnitude", f"{largest_magnitude:.1f}")
c4.metric("Active Grid Cells", f"{active_cells:,}")

if using_engine:
    engine_time = engine_metadata.get("generated_at_utc", "Unknown")
    st.success(
        f"Final prediction engine connected · Last run (UTC): {engine_time}"
    )
else:
    st.warning(
        "Final-engine results are not available yet. Use 'Refresh USGS + AI "
        "engine' in the sidebar to generate and connect the latest rankings. "
        "Until then, local model scores are displayed."
    )


# ============================================================
# GLOBE
# ============================================================

if show_globe:
    st.markdown("---")
    st.subheader("🌍 Interactive 3D Earth")
    st.markdown("""
    🔴 **Red / crimson** = actual USGS earthquake observations

    🟡🟠 **Yellow / orange** = AI-ranked grid-cell activity zones

    **Latitude and longitude grid:** 30-degree graticule lines and degree labels.

    Hover over an AI marker to see its reported USGS place name and exact grid-centre coordinates.
    """)

    fig = create_globe(
        filtered_earthquakes, predictions, rotation_lon
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "responsive": True
        }
    )


# ============================================================
# AI RANKINGS WITH PLACE NAMES
# ============================================================

if show_rankings:
    st.markdown("---")
    st.subheader("🤖 AI Activity Zones")
    st.caption(
        "Place names are the most frequently reported USGS locations "
        "within each grid cell during the fetched 30-day period."
    )

    top_30 = predictions.head(30).copy()
    display = top_30[
        [
            "rank", "place", "cell_id", "latitude", "longitude",
            "ai_score", "events_30d", "average_magnitude_30d",
            "max_magnitude_30d"
        ]
    ].copy()

    display.columns = [
        "Rank", "Place", "Grid Cell", "Latitude", "Longitude",
        "AI Score", "Events (30d)", "Average Magnitude",
        "Maximum Magnitude"
    ]
    display["AI Score"] = display["AI Score"].round(4)

    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download AI activity rankings",
        predictions.to_csv(index=False).encode("utf-8"),
        "ai_activity_rankings.csv",
        "text/csv"
    )


# ============================================================
# EARTHQUAKE RECORDS
# ============================================================

if show_details:
    st.markdown("---")
    st.subheader("📍 Actual Earthquake Records")

    if filtered_earthquakes.empty:
        st.info("No events match the selected magnitude range.")
    else:
        table = filtered_earthquakes.sort_values(
            "time", ascending=False
        ).copy()
        table["time"] = table["time"].dt.strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

        st.dataframe(
            table[
                [
                    "time", "place", "magnitude",
                    "depth", "latitude", "longitude"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "⬇️ Download earthquake records",
            filtered_earthquakes.to_csv(index=False).encode("utf-8"),
            "usgs_earthquake_records.csv",
            "text/csv"
        )


# ============================================================
# GRID CELL EXPLORER
# ============================================================

st.markdown("---")
st.subheader("🔎 Explore AI Activity Zone")

selected_cell = st.selectbox(
    "Select a grid cell",
    predictions["cell_id"].astype(int).tolist(),
    format_func=lambda cell: (
        f"Rank "
        f"{int(predictions.loc[predictions['cell_id'] == cell, 'rank'].iloc[0])}"
        f" | {predictions.loc[predictions['cell_id'] == cell, 'place'].iloc[0]}"
        f" | Cell {cell}"
    )
)

selected = predictions[
    predictions["cell_id"] == selected_cell
].iloc[0]

st.write(f"### 📍 {selected['place']}")

a, b, c, d = st.columns(4)
a.metric("AI Rank", f"#{int(selected['rank'])}")
b.metric("AI Score", f"{selected['ai_score']:.4f}")
c.metric("Historical Events", int(selected["events_30d"]))
d.metric("Maximum Magnitude", f"{selected['max_magnitude_30d']:.1f}")

st.write(
    f"Grid center: {selected['latitude']:.2f}° latitude, "
    f"{selected['longitude']:.2f}° longitude"
)

if not earthquakes.empty:
    events = earthquakes.copy()
    events["lat_bin"] = np.floor(
        (events["latitude"] + 90) / GRID_SIZE
    ).astype(int).clip(0, LAT_BINS - 1)
    events["lon_bin"] = np.floor(
        (events["longitude"] + 180) / GRID_SIZE
    ).astype(int).clip(0, LON_BINS - 1)
    events["cell_id"] = events["lat_bin"] * LON_BINS + events["lon_bin"]

    cell_events = events[
        events["cell_id"] == selected_cell
    ].sort_values("time", ascending=False)

    if cell_events.empty:
        st.info("No recent earthquake observations in this grid cell.")
    else:
        st.dataframe(
            cell_events[["time", "place", "magnitude", "depth"]],
            use_container_width=True,
            hide_index=True
        )
else:
    st.info("No USGS observations available.")


# ============================================================
# MAGNITUDE DISTRIBUTION
# ============================================================

st.markdown("---")
st.subheader("📈 Earthquake Magnitude Distribution")

if not earthquakes.empty:
    histogram = go.Figure()
    histogram.add_trace(
        go.Histogram(
            x=earthquakes["magnitude"],
            nbinsx=25,
            marker=dict(
                color="#ff8c42",
                line=dict(color="white", width=0.5)
            )
        )
    )
    histogram.update_layout(
        height=350,
        paper_bgcolor="#07111f",
        plot_bgcolor="#101f33",
        font=dict(color="white"),
        xaxis_title="Magnitude",
        yaxis_title="Number of earthquakes"
    )
    st.plotly_chart(histogram, use_container_width=True)


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander("ℹ️ Model and data information"):
    st.write("Data source: USGS Earthquake Hazards Program")
    st.write("Observation window: Approximately 30 days")
    st.write("Minimum fetched magnitude: 2.5")
    st.write("Spatial resolution: 5° × 5°")
    st.write("Global grid cells: 2,592")
    st.write("Model: Five-year Random Forest")
    st.write(f"Saved model threshold: {saved_threshold:.4f}")
    st.write(
        "Final engine integration: "
        + ("Connected" if using_engine else "Local model scoring")
    )
    if using_engine:
        st.write(
            "Engine generated at (UTC): "
            + str(engine_metadata.get("generated_at_utc", "Unknown"))
        )
    st.write("Model features:")
    st.write(feature_names)
    st.warning(
        "AI scores are experimental rankings, not calibrated probabilities. "
        "The current dashboard computes features from the recent USGS feed, "
        "not the complete five-year training dataset. A place label is only "
        "a recent USGS-reported event location in the same grid cell; it is "
        "not necessarily the name of the entire geographic region."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.caption(
    "EARTHQUAKE INTELLIGENCE AI | Research and educational project | "
    "Earthquake observations: USGS"
)
