
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ENGINE_FILE = ROOT / "src" / "final_prediction_engine.py"

REPORT_DIR = ROOT / "reports" / "live_prediction"

SCORES_FILE = REPORT_DIR / "current_global_activity_scores.csv"
EVENTS_FILE = REPORT_DIR / "latest_usgs_events.csv"
METADATA_FILE = REPORT_DIR / "current_prediction_metadata.json"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Live AI Screening | Seismic Atlas",
    page_icon="🌍",
    layout="wide",
)


# ============================================================
# DESIGN
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #070d18;
        color: #e8f0fa;
    }

    [data-testid="stSidebar"] {
        background: #0b1422;
    }

    .hero {
        font-size: 38px;
        font-weight: 850;
        color: #f3f7fc;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #91a8c2;
        font-size: 14px;
        margin-bottom: 20px;
    }

    .notice {
        background: rgba(120, 85, 20, .16);
        border: 1px solid #765a28;
        color: #f4d99c;
        border-radius: 10px;
        padding: 13px;
        margin: 12px 0;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        background: #101f32;
        border: 1px solid #20364e;
        padding: 14px;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# ENGINE EXECUTION
# ============================================================

def run_prediction_engine():

    if not ENGINE_FILE.exists():
        return False, "Prediction engine file was not found."

    try:

        result = subprocess.run(
            [
                sys.executable,
                str(ENGINE_FILE)
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=300,
            encoding="utf-8",
            errors="replace",
        )

        output = (
            result.stdout
            + "\n"
            + result.stderr
        )

        if result.returncode != 0:

            return False, output

        return True, output

    except subprocess.TimeoutExpired:

        return False, (
            "The prediction engine exceeded the 5-minute timeout."
        )

    except Exception as error:

        return False, str(error)


# ============================================================
# LOAD LATEST RESULTS
# ============================================================

def load_results():

    required_files = [
        SCORES_FILE,
        EVENTS_FILE,
        METADATA_FILE,
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Required result files are missing:\n"
            + "\n".join(missing)
        )

    scores = pd.read_csv(SCORES_FILE)

    events = pd.read_csv(EVENTS_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return scores, events, metadata


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="hero">LIVE SEISMIC INTELLIGENCE</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Global earthquake activity screening · USGS + Artificial Intelligence'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# CONTROL PANEL
# ============================================================

st.markdown("### LIVE ENGINE CONTROL")

left, right = st.columns([2, 1])

with left:

    st.write(
        "Retrieve fresh USGS observations and calculate new "
        "relative model rankings for all global grid cells."
    )

with right:

    run_engine = st.button(
        "🚀 Run new AI screening",
        type="primary",
        use_container_width=True,
    )


if run_engine:

    with st.spinner(
        "Fetching USGS data and running the global AI model..."
    ):

        success, output = run_prediction_engine()

    st.session_state["last_engine_output"] = output

    st.session_state["last_engine_success"] = success

    if success:

        st.success(
            "New global AI screening completed successfully!"
        )

    else:

        st.error(
            "The prediction engine encountered an error."
        )


# ============================================================
# ENGINE OUTPUT
# ============================================================

if "last_engine_output" in st.session_state:

    with st.expander(
        "View latest engine execution log",
        expanded=not st.session_state.get(
            "last_engine_success",
            False
        )
    ):

        st.code(
            st.session_state["last_engine_output"],
            language="text"
        )


# ============================================================
# LOAD DATA
# ============================================================

try:

    scores, events, metadata = load_results()

except Exception as error:

    st.error(f"Unable to load prediction results: {error}")

    st.info(
        "Click 'Run new AI screening' to generate the results."
    )

    st.stop()


# ============================================================
# VALIDATE DATA
# ============================================================

required_columns = [
    "cell_id",
    "latitude",
    "longitude",
    "place",
    "events_30d",
    "relative_model_score",
    "score_percentile",
    "rank",
]

missing_columns = [
    column
    for column in required_columns
    if column not in scores.columns
]

if missing_columns:

    st.error(
        f"Missing columns in screening results: {missing_columns}"
    )

    st.stop()


scores = scores.copy()

for column in [
    "latitude",
    "longitude",
    "events_30d",
    "relative_model_score",
    "score_percentile",
    "rank",
]:

    scores[column] = pd.to_numeric(
        scores[column],
        errors="coerce"
    )

scores = scores.dropna(
    subset=[
        "latitude",
        "longitude",
        "relative_model_score",
    ]
)

scores["place"] = scores["place"].fillna(
    "No recent named location"
)


# ============================================================
# GENERATION TIME
# ============================================================

generated_at = metadata.get(
    "generated_at_utc",
    "Unknown"
)

try:

    generated_datetime = datetime.fromisoformat(
        generated_at.replace("Z", "+00:00")
    )

    generated_display = generated_datetime.strftime(
        "%d %B %Y · %H:%M UTC"
    )

except (ValueError, TypeError):

    generated_display = str(generated_at)


st.caption(
    f"Latest engine run: {generated_display}"
)


# ============================================================
# SCIENTIFIC DISCLAIMER
# ============================================================

st.markdown(
    """
    <div class="notice">
    <b>Research prototype — not an earthquake warning system.</b><br>
    Model scores are experimental relative ranking values.
    They are not calibrated earthquake probabilities and do not
    establish that an earthquake will occur in a particular location.
    Do not use this display for emergency decisions.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GLOBAL OVERVIEW
# ============================================================

st.markdown("### GLOBAL SITUATION OVERVIEW")

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Grid cells screened",
    f"{len(scores):,}"
)

k2.metric(
    "USGS observations",
    f"{len(events):,}"
)

k3.metric(
    "Highest relative score",
    f"{scores['relative_model_score'].max():.4f}"
)

k4.metric(
    "Cells with recent events",
    f"{int((scores['events_30d'] > 0).sum()):,}"
)


# ============================================================
# FILTERS
# ============================================================

st.sidebar.markdown("## AI SCREENING CONTROLS")

top_n = st.sidebar.slider(
    "Number of ranked cells",
    min_value=10,
    max_value=200,
    value=50,
    step=10,
)

minimum_events = st.sidebar.slider(
    "Minimum recent events",
    min_value=0,
    max_value=20,
    value=0,
)

filtered = scores[
    scores["events_30d"] >= minimum_events
].copy()

filtered = filtered.sort_values(
    "relative_model_score",
    ascending=False
)

top_scores = filtered.head(top_n)


# ============================================================
# GLOBAL MAP
# ============================================================

st.divider()

st.markdown("### 01 / GLOBAL AI SCREENING MAP")

st.caption(
    "Markers represent the centres of 5° × 5° grid cells. "
    "Marker colour indicates the relative model score."
)

if top_scores.empty:

    st.warning("No grid cells match the selected filters.")

else:

    fig = go.Figure()

    fig.add_trace(
        go.Scattergeo(
            lon=top_scores["longitude"],
            lat=top_scores["latitude"],

            text=top_scores["place"],

            customdata=top_scores[
                [
                    "rank",
                    "cell_id",
                    "events_30d",
                    "relative_model_score",
                    "score_percentile",
                ]
            ].to_numpy(),

            mode="markers",

            marker=dict(
                size=(
                    7
                    + top_scores["relative_model_score"] * 10
                ),
                color=top_scores["relative_model_score"],
                colorscale="Turbo",
                cmin=0,
                cmax=1,
                opacity=0.9,
                line=dict(
                    color="white",
                    width=0.5
                ),
                colorbar=dict(
                    title=dict(
                        text="Relative score",
                        font=dict(color="white")
                    ),
                    tickfont=dict(color="white"),
                    outlinecolor="white",
                    thickness=14,
                ),
            ),

            hovertemplate=(
                "<b>%{text}</b><br>"
                "Rank: %{customdata[0]}<br>"
                "Cell ID: %{customdata[1]}<br>"
                "Recent events: %{customdata[2]}<br>"
                "Relative score: %{customdata[3]:.4f}<br>"
                "Percentile: %{customdata[4]:.2f}%"
                "<extra></extra>"
            ),

            name="AI screening cells",
        )
    )

    fig.update_layout(
        height=650,
        paper_bgcolor="#070d18",
        plot_bgcolor="#070d18",
        font=dict(color="white"),
        margin=dict(
            l=0,
            r=0,
            t=20,
            b=0
        ),

        geo=dict(
            projection_type="natural earth",
            showland=True,
            landcolor="#26394d",
            showocean=True,
            oceancolor="#08182a",
            showcoastlines=True,
            coastlinecolor="#829bb2",
            showcountries=True,
            countrycolor="#52677c",
            bgcolor="#070d18",
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# TOP RANKINGS
# ============================================================

st.divider()

st.markdown("### 02 / HIGHEST-RANKED GLOBAL CELLS")

ranking = top_scores[
    [
        "rank",
        "cell_id",
        "latitude",
        "longitude",
        "place",
        "events_30d",
        "relative_model_score",
        "score_percentile",
    ]
].copy()

ranking.columns = [
    "Rank",
    "Cell ID",
    "Latitude",
    "Longitude",
    "Recent USGS place in cell",
    "Events (30 days)",
    "Relative model score",
    "Score percentile",
]

st.dataframe(
    ranking,
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    "Download AI screening results",
    data=ranking.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="earthquake_ai_global_ranking.csv",
    mime="text/csv",
)


# ============================================================
# MODEL SCORE DISTRIBUTION
# ============================================================

st.divider()

st.markdown("### 03 / MODEL SCORE DISTRIBUTION")

fig_hist = px.histogram(
    scores,
    x="relative_model_score",
    nbins=40,
    title="Relative model scores across global grid cells",
)

fig_hist.update_layout(
    height=380,
    paper_bgcolor="#070d18",
    plot_bgcolor="#101f32",
    font=dict(color="white"),
    xaxis_title="Relative model score",
    yaxis_title="Grid cells",
)

st.plotly_chart(
    fig_hist,
    use_container_width=True
)


# ============================================================
# RECENT EARTHQUAKES
# ============================================================

st.divider()

st.markdown("### 04 / LATEST USGS EARTHQUAKE OBSERVATIONS")

if events.empty:

    st.info("No qualifying recent earthquakes were returned.")

else:

    events = events.copy()

    events["time"] = pd.to_datetime(
        events["time"],
        utc=True,
        errors="coerce"
    )

    events = events.dropna(
        subset=["time"]
    )

    event_table = events.sort_values(
        "time",
        ascending=False
    ).head(100)

    st.dataframe(
        event_table,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download USGS earthquake observations",
        data=events.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="latest_usgs_earthquakes.csv",
        mime="text/csv",
    )


# ============================================================
# METHODOLOGY
# ============================================================

with st.expander("Research methodology and model limitations"):

    st.markdown(
        """
        - Data source: USGS earthquake catalogue.
        - Input observations: M2.5+ earthquakes.
        - Historical feature window: previous 30 days.
        - Spatial resolution: 5° × 5°.
        - Global grid: 2,592 cells.
        - Model: five-year Random Forest classifier.
        - Experimental target: at least one M5.0+ event in the
          same cell during a seven-day future window.

        The current score is a model output used for relative ranking.
        It is not a calibrated real-world probability.

        Earthquake prediction remains an open scientific problem.
        This research prototype must not be used for public warnings
        or emergency decisions.
        """
    )


st.caption(
    "SEISMIC ATLAS · LIVE AI SCREENING · RESEARCH PROTOTYPE"
)
