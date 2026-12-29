
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT
    / "reports"
    / "spatial_generalization_2026"
    / "spatial_test_predictions.csv"
)

HELDOUT_FILE = (
    ROOT
    / "reports"
    / "spatial_generalization_2026"
    / "held_out_spatial_blocks.csv"
)

METRICS_FILE = (
    ROOT
    / "reports"
    / "spatial_generalization_2026"
    / "spatial_metrics.csv"
)

METADATA_FILE = (
    ROOT
    / "reports"
    / "spatial_generalization_2026"
    / "spatial_metadata.json"
)

TOTAL_BLOCKS = 288
LAT_BLOCKS = 12
LON_BLOCKS = 24
BLOCK_SIZE = 15

DEFAULT_THRESHOLD = 0.278763

FEATURE_COLUMNS = [
    "cell_id",
    "block_id",
    "latitude",
    "longitude",
    "date",
    "target",
    "raw_probability",
    "calibrated_probability",
    "raw_prediction",
    "calibrated_prediction",
]

st.set_page_config(
    page_title="Earthquake AI - Spatial Generalization",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PAGE STYLE
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #07111f;
    }

    [data-testid="stMetric"] {
        background: #101f33;
        border: 1px solid #243b55;
        padding: 15px;
        border-radius: 12px;
    }

    .section-card {
        background: #101f33;
        border: 1px solid #243b55;
        padding: 16px;
        border-radius: 12px;
    }

    h1, h2, h3 {
        color: #e7f1ff;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading spatial generalization results...")
def load_predictions():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{PREDICTIONS_FILE}"
        )

    df = pd.read_csv(PREDICTIONS_FILE)

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Prediction file is missing columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert(None)

    numeric_columns = [
        "cell_id",
        "block_id",
        "latitude",
        "longitude",
        "target",
        "raw_probability",
        "calibrated_probability",
        "raw_prediction",
        "calibrated_prediction",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "date",
            "cell_id",
            "block_id",
            "latitude",
            "longitude",
            "target",
            "raw_probability",
            "calibrated_probability",
        ]
    ).copy()

    df["cell_id"] = df["cell_id"].astype(int)
    df["block_id"] = df["block_id"].astype(int)
    df["target"] = df["target"].astype(int)

    df["raw_probability"] = df[
        "raw_probability"
    ].clip(0, 1)

    df["calibrated_probability"] = df[
        "calibrated_probability"
    ].clip(0, 1)

    return df

@st.cache_data(show_spinner=False)
def load_heldout_blocks():
    if not HELDOUT_FILE.exists():
        return set()

    try:
        blocks = pd.read_csv(HELDOUT_FILE)

        possible_columns = [
            "block_id",
            "held_out_block",
            "heldout_block",
            "block",
            "id",
        ]

        for col in possible_columns:
            if col in blocks.columns:
                values = pd.to_numeric(
                    blocks[col],
                    errors="coerce",
                ).dropna()

                return set(values.astype(int).tolist())

        # Some versions may store block IDs as the index.
        if len(blocks.columns) == 1:
            values = pd.to_numeric(
                blocks.iloc[:, 0],
                errors="coerce",
            ).dropna()

            if len(values):
                return set(values.astype(int).tolist())

    except Exception:
        pass

    return set()

@st.cache_data(show_spinner=False)
def load_metadata():
    if not METADATA_FILE.exists():
        return {}

    try:
        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)
    except Exception:
        return {}

@st.cache_data(show_spinner=False)
def load_saved_metrics():
    if not METRICS_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(METRICS_FILE)
    except Exception:
        return pd.DataFrame()

# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_ece(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    if len(y_true) == 0:
        return np.nan

    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0

    for i in range(bins):
        if i == bins - 1:
            mask = (
                (probabilities >= edges[i])
                & (probabilities <= edges[i + 1])
            )
        else:
            mask = (
                (probabilities >= edges[i])
                & (probabilities < edges[i + 1])
            )

        if mask.sum() == 0:
            continue

        observed = y_true[mask].mean()
        predicted = probabilities[mask].mean()

        ece += (
            mask.sum() / len(y_true)
        ) * abs(observed - predicted)

    return float(ece)

def calculate_metrics(
    df,
    probability_column,
    threshold,
    baseline_prevalence,
):
    if len(df) == 0:
        return {}

    y_true = df["target"].astype(int).to_numpy()

    probabilities = df[
        probability_column
    ].to_numpy()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = {
        "Samples": len(df),
        "Positive cases": int(y_true.sum()),
        "Prevalence": float(y_true.mean()),
        "Accuracy": accuracy_score(
            y_true,
            predictions,
        ),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "Brier score": brier_score_loss(
            y_true,
            probabilities,
        ),
        "Baseline Brier": brier_score_loss(
            y_true,
            np.full(
                len(y_true),
                baseline_prevalence,
            ),
        ),
        "ECE": calculate_ece(
            y_true,
            probabilities,
        ),
    }

    if len(np.unique(y_true)) == 2:
        result["ROC-AUC"] = roc_auc_score(
            y_true,
            probabilities,
        )

        result["PR-AUC"] = average_precision_score(
            y_true,
            probabilities,
        )
    else:
        result["ROC-AUC"] = np.nan
        result["PR-AUC"] = np.nan

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    result["True negatives"] = int(tn)
    result["False positives"] = int(fp)
    result["False negatives"] = int(fn)
    result["True positives"] = int(tp)

    return result

def create_metric_table(raw_metrics, calibrated_metrics):
    rows = []

    metric_names = [
        "Samples",
        "Positive cases",
        "Prevalence",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Brier score",
        "Baseline Brier",
        "ROC-AUC",
        "PR-AUC",
        "ECE",
    ]

    for metric in metric_names:
        rows.append({
            "Metric": metric,
            "Raw model": raw_metrics.get(metric, np.nan),
            "Calibrated model": calibrated_metrics.get(
                metric,
                np.nan,
            ),
        })

    return pd.DataFrame(rows)

# ============================================================
# SPATIAL BLOCK GEOMETRY
# ============================================================

def block_coordinates(block_id):
    lat_block = block_id // LON_BLOCKS
    lon_block = block_id % LON_BLOCKS

    south = -90 + lat_block * BLOCK_SIZE
    north = south + BLOCK_SIZE

    west = -180 + lon_block * BLOCK_SIZE
    east = west + BLOCK_SIZE

    return south, north, west, east

def create_block_trace(block_ids, name, color, width):
    lats = []
    lons = []

    for block_id in sorted(block_ids):
        south, north, west, east = block_coordinates(
            int(block_id)
        )

        lats.extend([
            south, south,
            north, north,
            south, None,
        ])

        lons.extend([
            west, east,
            east, west,
            west, None,
        ])

    return go.Scattergeo(
        lat=lats,
        lon=lons,
        mode="lines",
        line=dict(
            color=color,
            width=width,
        ),
        name=name,
        hoverinfo="skip",
    )

def create_block_center_trace(
    block_ids,
    name,
    color,
    symbol,
):
    latitudes = []
    longitudes = []
    labels = []

    for block_id in sorted(block_ids):
        south, north, west, east = block_coordinates(
            int(block_id)
        )

        latitudes.append((south + north) / 2)
        longitudes.append((west + east) / 2)

        labels.append(
            f"Block {block_id}<br>"
            f"Latitude: {south}° to {north}°<br>"
            f"Longitude: {west}° to {east}°"
        )

    return go.Scattergeo(
        lat=latitudes,
        lon=longitudes,
        mode="markers",
        marker=dict(
            size=5,
            color=color,
            symbol=symbol,
            opacity=0.8,
            line=dict(
                color="white",
                width=0.5,
            ),
        ),
        text=labels,
        hovertemplate="%{text}<extra></extra>",
        name=name,
    )

# ============================================================
# GLOBE
# ============================================================

def create_globe(
    selected_df,
    heldout_blocks,
    show_training_blocks,
    show_heldout_blocks,
    show_actual_events,
    show_predicted_cells,
    threshold,
    score_column,
    top_n,
):
    fig = go.Figure()

    all_blocks = set(range(TOTAL_BLOCKS))

    training_blocks = (
        all_blocks - heldout_blocks
    )

    if show_training_blocks:
        fig.add_trace(
            create_block_trace(
                training_blocks,
                "Training block boundaries",
                "#3486c7",
                0.45,
            )
        )

        fig.add_trace(
            create_block_center_trace(
                training_blocks,
                "Training blocks",
                "#3486c7",
                "circle",
            )
        )

    if show_heldout_blocks:
        fig.add_trace(
            create_block_trace(
                heldout_blocks,
                "Held-out block boundaries",
                "#ff9f43",
                1.3,
            )
        )

        fig.add_trace(
            create_block_center_trace(
                heldout_blocks,
                "Held-out blocks",
                "#ff9f43",
                "diamond",
            )
        )

    if len(selected_df):
        cell_summary = (
            selected_df
            .groupby(
                [
                    "cell_id",
                    "block_id",
                    "latitude",
                    "longitude",
                ],
                as_index=False,
            )
            .agg(
                mean_score=(
                    score_column,
                    "mean",
                ),
                max_score=(
                    score_column,
                    "max",
                ),
                actual_positive=(
                    "target",
                    "max",
                ),
                observations=(
                    "target",
                    "size",
                ),
            )
        )

        cell_summary["predicted_positive"] = (
            cell_summary["mean_score"] >= threshold
        )

        if show_predicted_cells:
            predicted = (
                cell_summary[
                    cell_summary["predicted_positive"]
                ]
                .sort_values(
                    "mean_score",
                    ascending=False,
                )
                .head(top_n)
            )

            if len(predicted):
                fig.add_trace(
                    go.Scattergeo(
                        lat=predicted["latitude"],
                        lon=predicted["longitude"],
                        mode="markers",
                        marker=dict(
                            size=9,
                            color=predicted["mean_score"],
                            colorscale="YlOrRd",
                            cmin=0,
                            cmax=1,
                            opacity=0.9,
                            line=dict(
                                color="white",
                                width=0.6,
                            ),
                            colorbar=dict(
                                title=dict(
                                    text="AI score",
                                    font=dict(color="white"),
                                ),
                                tickformat=".0%",
                                tickfont=dict(color="white"),
                                outlinecolor="white",
                                thickness=15,
                                len=0.65,
                            ),
                        ),
                        customdata=np.column_stack([
                            predicted["cell_id"],
                            predicted["block_id"],
                            predicted["mean_score"],
                            predicted["max_score"],
                            predicted["observations"],
                        ]),
                        hovertemplate=(
                            "<b>AI-ranked grid cell</b><br>"
                            "Cell: %{customdata[0]}<br>"
                            "Block: %{customdata[1]}<br>"
                            "Mean AI score: %{customdata[2]:.2%}<br>"
                            "Maximum AI score: %{customdata[3]:.2%}<br>"
                            "Cell-day samples: %{customdata[4]}<br>"
                            "Latitude: %{lat:.1f}°<br>"
                            "Longitude: %{lon:.1f}°"
                            "<extra></extra>"
                        ),
                        name="AI-ranked cells",
                    )
                )

        if show_actual_events:
            actual = cell_summary[
                cell_summary["actual_positive"] == 1
            ]

            if len(actual):
                fig.add_trace(
                    go.Scattergeo(
                        lat=actual["latitude"],
                        lon=actual["longitude"],
                        mode="markers",
                        marker=dict(
                            size=7,
                            color="#ff3030",
                            symbol="x",
                            opacity=0.95,
                            line=dict(
                                color="white",
                                width=0.5,
                            ),
                        ),
                        customdata=np.column_stack([
                            actual["cell_id"],
                            actual["block_id"],
                            actual["mean_score"],
                        ]),
                        hovertemplate=(
                            "<b>Actual positive cell</b><br>"
                            "Cell: %{customdata[0]}<br>"
                            "Block: %{customdata[1]}<br>"
                            "Mean AI score: %{customdata[2]:.2%}<br>"
                            "Latitude: %{lat:.1f}°<br>"
                            "Longitude: %{lon:.1f}°"
                            "<extra></extra>"
                        ),
                        name="Actual positive cells",
                    )
                )

    fig.update_layout(
        title=dict(
            text=(
                "EARTHQUAKE AI — SPATIAL GENERALIZATION GLOBE"
            ),
            font=dict(
                color="white",
                size=19,
            ),
            x=0.5,
        ),
        height=720,
        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(
            color="white",
        ),
        legend=dict(
            bgcolor="rgba(5,15,30,0.8)",
            bordercolor="#34495e",
            borderwidth=1,
            orientation="h",
            y=-0.08,
        ),
        margin=dict(
            l=5,
            r=5,
            t=65,
            b=65,
        ),
        geo=dict(
            projection=dict(
                type="orthographic",
                rotation=dict(
                    lon=0,
                    lat=15,
                ),
            ),
            showland=True,
            landcolor="#25394d",
            showocean=True,
            oceancolor="#061a31",
            showlakes=True,
            lakecolor="#061a31",
            showcountries=True,
            countrycolor="#8ba0b8",
            countrywidth=0.5,
            showcoastlines=True,
            coastlinecolor="#b5c6d8",
            coastlinewidth=0.7,
            showframe=True,
            framecolor="#91a7bd",
            bgcolor="#07111f",
            lataxis=dict(
                showgrid=True,
                gridcolor="#263d55",
                dtick=30,
            ),
            lonaxis=dict(
                showgrid=True,
                gridcolor="#263d55",
                dtick=30,
            ),
        ),
    )

    return fig

# ============================================================
# CALIBRATION DIAGNOSTICS
# ============================================================

def create_reliability_chart(df):
    fig = go.Figure()

    y_true = df["target"].to_numpy()

    for column, label, color in [
        (
            "raw_probability",
            "Raw Random Forest",
            "#ff9f43",
        ),
        (
            "calibrated_probability",
            "Isotonic calibrated",
            "#32c5ff",
        ),
    ]:
        probabilities = df[column].to_numpy()

        temp = pd.DataFrame({
            "actual": y_true,
            "probability": probabilities,
        })

        temp["bin"] = pd.cut(
            temp["probability"],
            bins=np.linspace(0, 1, 11),
            include_lowest=True,
            duplicates="drop",
        )

        grouped = (
            temp
            .groupby("bin", observed=False)
            .agg(
                predicted=("probability", "mean"),
                observed=("actual", "mean"),
                count=("actual", "size"),
            )
            .dropna()
        )

        grouped = grouped[
            grouped["count"] > 0
        ]

        fig.add_trace(
            go.Scatter(
                x=grouped["predicted"],
                y=grouped["observed"],
                mode="lines+markers",
                name=label,
                line=dict(
                    color=color,
                    width=2,
                ),
                marker=dict(
                    size=8,
                ),
                customdata=grouped["count"],
                hovertemplate=(
                    "Mean predicted: %{x:.2%}<br>"
                    "Observed frequency: %{y:.2%}<br>"
                    "Samples: %{customdata}<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line=dict(
                color="white",
                dash="dash",
            ),
        )
    )

    fig.update_layout(
        title="Reliability Diagram",
        xaxis_title="Mean predicted score",
        yaxis_title="Observed positive frequency",
        height=430,
        paper_bgcolor="#07111f",
        plot_bgcolor="#101f33",
        font=dict(color="white"),
        xaxis=dict(
            range=[0, 1],
            tickformat=".0%",
            gridcolor="#263d55",
        ),
        yaxis=dict(
            range=[0, 1],
            tickformat=".0%",
            gridcolor="#263d55",
        ),
    )

    return fig

def create_probability_distribution(df):
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=df["raw_probability"],
            name="Raw",
            opacity=0.65,
            nbinsx=50,
        )
    )

    fig.add_trace(
        go.Histogram(
            x=df["calibrated_probability"],
            name="Calibrated",
            opacity=0.65,
            nbinsx=50,
        )
    )

    fig.update_layout(
        title="Model Score Distributions",
        xaxis_title="Model score",
        yaxis_title="Number of samples",
        barmode="overlay",
        height=400,
        paper_bgcolor="#07111f",
        plot_bgcolor="#101f33",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#263d55"),
        yaxis=dict(gridcolor="#263d55"),
    )

    return fig

# ============================================================
# MONTHLY METRICS
# ============================================================

def monthly_brier_table(df):
    temp = df.copy()

    temp["Month"] = (
        temp["date"]
        .dt.to_period("M")
        .astype(str)
    )

    rows = []

    for month, group in temp.groupby("Month"):
        if len(group) == 0:
            continue

        y = group["target"].to_numpy()

        rows.append({
            "Month": month,
            "Samples": len(group),
            "Events": int(y.sum()),
            "Prevalence": y.mean(),
            "Raw Brier": brier_score_loss(
                y,
                group["raw_probability"],
            ),
            "Calibrated Brier": brier_score_loss(
                y,
                group["calibrated_probability"],
            ),
            "Raw ECE": calculate_ece(
                y,
                group["raw_probability"],
            ),
            "Calibrated ECE": calculate_ece(
                y,
                group["calibrated_probability"],
            ),
        })

    return pd.DataFrame(rows)

def create_monthly_chart(monthly):
    fig = go.Figure()

    if len(monthly) == 0:
        return fig

    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["Raw Brier"],
            mode="lines+markers",
            name="Raw Brier",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=monthly["Month"],
            y=monthly["Calibrated Brier"],
            mode="lines+markers",
            name="Calibrated Brier",
        )
    )

    fig.update_layout(
        title="Monthly Brier Score",
        xaxis_title="Month",
        yaxis_title="Brier score (lower is better)",
        height=400,
        paper_bgcolor="#07111f",
        plot_bgcolor="#101f33",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#263d55"),
        yaxis=dict(gridcolor="#263d55"),
    )

    return fig

# ============================================================
# START APPLICATION
# ============================================================

st.title("🌍 Earthquake AI — Spatial Generalization Explorer")

st.markdown(
    """
    Explore how the earthquake activity classification model
    performs on geographic blocks excluded from model training.

    **Red X:** Actual positive grid cells  
    **Orange diamonds:** Held-out spatial blocks  
    **Blue circles:** Training spatial blocks  
    **Coloured circles:** AI-ranked grid cells
    """
)

try:
    data = load_predictions()
    heldout_blocks = load_heldout_blocks()
    metadata = load_metadata()
    saved_metrics = load_saved_metrics()

except Exception as error:
    st.error(f"Could not load dashboard data: {error}")
    st.stop()

# The prediction dataset itself contains only held-out geography.
# If the separate block file cannot be parsed, infer those IDs
# from the prediction records.
if not heldout_blocks:
    heldout_blocks = set(
        data["block_id"].unique().astype(int).tolist()
    )

data = data[
    data["block_id"].isin(heldout_blocks)
].copy()

if data.empty:
    st.error(
        "No prediction records match the held-out block IDs. "
        "Check the held_out_spatial_blocks.csv file."
    )
    st.stop()

# Training prevalence is taken from the experiment metadata
# where available. A fallback uses the training prevalence
# from the reported experiment.
baseline_prevalence = 0.00779004

def find_training_prevalence(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            normalized = str(key).lower().replace("_", " ")

            if (
                "training prevalence" in normalized
                or "train prevalence" in normalized
            ):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass

            found = find_training_prevalence(value)

            if found is not None:
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = find_training_prevalence(item)

            if found is not None:
                return found

    return None

metadata_prevalence = find_training_prevalence(
    metadata
)

if (
    metadata_prevalence is not None
    and 0 < metadata_prevalence < 1
):
    baseline_prevalence = metadata_prevalence

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.subheader("Date range")

minimum_date = data["date"].min().date()
maximum_date = data["date"].max().date()

date_range = st.sidebar.date_input(
    "Select test period",
    value=(
        minimum_date,
        maximum_date,
    ),
    min_value=minimum_date,
    max_value=maximum_date,
)

if isinstance(date_range, (tuple, list)):
    if len(date_range) == 2:
        start_date, end_date = date_range
    elif len(date_range) == 1:
        start_date = date_range[0]
        end_date = date_range[0]
    else:
        start_date = minimum_date
        end_date = maximum_date
else:
    start_date = date_range
    end_date = date_range

if start_date > end_date:
    start_date, end_date = end_date, start_date

selected_data = data[
    (data["date"].dt.date >= start_date)
    & (data["date"].dt.date <= end_date)
].copy()

st.sidebar.divider()

st.sidebar.subheader("AI threshold")

threshold = st.sidebar.slider(
    "Classification threshold",
    min_value=0.0,
    max_value=1.0,
    value=float(DEFAULT_THRESHOLD),
    step=0.001,
    format="%.3f",
    help=(
        "Scores at or above this value are classified "
        "as positive by the dashboard."
    ),
)

st.sidebar.divider()

st.sidebar.subheader("Globe layers")

show_training_blocks = st.sidebar.checkbox(
    "Show training blocks",
    value=True,
)

show_heldout_blocks = st.sidebar.checkbox(
    "Show held-out blocks",
    value=True,
)

show_actual_events = st.sidebar.checkbox(
    "Show actual positive cells",
    value=True,
)

show_predicted_cells = st.sidebar.checkbox(
    "Show AI-ranked cells",
    value=True,
)

top_n = st.sidebar.slider(
    "Maximum AI-ranked cells",
    min_value=100,
    max_value=10000,
    value=3000,
    step=100,
)

score_column = st.sidebar.selectbox(
    "AI score used on globe",
    options=[
        "calibrated_probability",
        "raw_probability",
    ],
    format_func=lambda x: (
        "Calibrated probability"
        if x == "calibrated_probability"
        else "Raw model probability"
    ),
)

# ============================================================
# TOP SUMMARY
# ============================================================

training_blocks = TOTAL_BLOCKS - len(heldout_blocks)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total spatial blocks",
        f"{TOTAL_BLOCKS:,}",
    )

with col2:
    st.metric(
        "Training blocks",
        f"{training_blocks:,}",
    )

with col3:
    st.metric(
        "Held-out blocks",
        f"{len(heldout_blocks):,}",
    )

with col4:
    st.metric(
        "Test samples",
        f"{len(selected_data):,}",
    )

if selected_data.empty:
    st.warning(
        "No samples are available for the selected date range."
    )
    st.stop()

# ============================================================
# CALCULATE METRICS
# ============================================================

raw_metrics = calculate_metrics(
    selected_data,
    "raw_probability",
    threshold,
    baseline_prevalence,
)

calibrated_metrics = calculate_metrics(
    selected_data,
    "calibrated_probability",
    threshold,
    baseline_prevalence,
)

# ============================================================
# MAIN GLOBE
# ============================================================

st.divider()
st.header("1. Interactive spatial generalization globe")

st.caption(
    "The outlined tiles represent 15° × 15° spatial blocks. "
    "The prediction dataset contains held-out blocks only."
)

globe = create_globe(
    selected_data,
    heldout_blocks,
    show_training_blocks,
    show_heldout_blocks,
    show_actual_events,
    show_predicted_cells,
    threshold,
    score_column,
    top_n,
)

st.plotly_chart(
    globe,
    use_container_width=True,
    config={
        "displaylogo": False,
        "scrollZoom": True,
        "responsive": True,
    },
)

st.info(
    "Important: The blue training blocks show the geographic "
    "blocks used for training, not predictions from those blocks. "
    "The prediction file contains test predictions for held-out "
    "blocks only. The red X markers represent positive target "
    "cell-days aggregated by grid cell over the selected period."
)

# ============================================================
# RAW VS CALIBRATED COMPARISON
# ============================================================

st.divider()
st.header("2. Raw versus calibrated model performance")

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "Raw precision",
        f"{raw_metrics['Precision']:.2%}",
    )

with m2:
    st.metric(
        "Calibrated precision",
        f"{calibrated_metrics['Precision']:.2%}",
    )

with m3:
    st.metric(
        "Raw recall",
        f"{raw_metrics['Recall']:.2%}",
    )

with m4:
    st.metric(
        "Calibrated recall",
        f"{calibrated_metrics['Recall']:.2%}",
    )

m5, m6, m7, m8 = st.columns(4)

with m5:
    st.metric(
        "Raw F1",
        f"{raw_metrics['F1']:.4f}",
    )

with m6:
    st.metric(
        "Calibrated F1",
        f"{calibrated_metrics['F1']:.4f}",
    )

with m7:
    st.metric(
        "Raw Brier",
        f"{raw_metrics['Brier score']:.5f}",
    )

with m8:
    st.metric(
        "Calibrated Brier",
        f"{calibrated_metrics['Brier score']:.5f}",
    )

comparison = create_metric_table(
    raw_metrics,
    calibrated_metrics,
)

st.subheader("Complete performance comparison")

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Metrics are calculated over the selected test period. "
    "Precision, recall and F1 use the adjustable threshold. "
    "Brier score evaluates probability quality and does not "
    "depend on the classification threshold."
)

# ============================================================
# CONFUSION MATRICES
# ============================================================

st.divider()
st.header("3. Confusion matrices")

left, right = st.columns(2)

for column, title, container in [
    (
        "raw_probability",
        "Raw Random Forest",
        left,
    ),
    (
        "calibrated_probability",
        "Isotonic calibrated model",
        right,
    ),
]:
    y = selected_data["target"].to_numpy()

    pred = (
        selected_data[column].to_numpy()
        >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[
                "Predicted negative",
                "Predicted positive",
            ],
            y=[
                "Actual negative",
                "Actual positive",
            ],
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(
                size=18,
                color="white",
            ),
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Samples: %{z}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        height=380,
        paper_bgcolor="#07111f",
        plot_bgcolor="#101f33",
        font=dict(color="white"),
    )

    with container:
        st.plotly_chart(
            fig,
            use_container_width=True,
        )

# ============================================================
# CALIBRATION ANALYSIS
# ============================================================

st.divider()
st.header("4. Probability calibration diagnostics")

left, right = st.columns(2)

with left:
    st.plotly_chart(
        create_reliability_chart(selected_data),
        use_container_width=True,
    )

with right:
    st.plotly_chart(
        create_probability_distribution(selected_data),
        use_container_width=True,
    )

ece1 = raw_metrics["ECE"]
ece2 = calibrated_metrics["ECE"]

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Raw ECE",
        f"{ece1:.5f}",
    )

with c2:
    st.metric(
        "Calibrated ECE",
        f"{ece2:.5f}",
    )

with c3:
    if ece1 > 0:
        improvement = (
            (ece1 - ece2) / ece1
        ) * 100

        st.metric(
            "ECE reduction",
            f"{improvement:.2f}%",
        )
    else:
        st.metric(
            "ECE reduction",
            "N/A",
        )

# ============================================================
# MONTHLY STABILITY
# ============================================================

st.divider()
st.header("5. Month-by-month calibration stability")

monthly = monthly_brier_table(
    selected_data
)

if not monthly.empty:
    st.plotly_chart(
        create_monthly_chart(monthly),
        use_container_width=True,
    )

    st.dataframe(
        monthly,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download monthly diagnostics CSV",
        data=monthly.to_csv(index=False).encode("utf-8"),
        file_name="spatial_monthly_diagnostics.csv",
        mime="text/csv",
    )
else:
    st.warning(
        "Monthly metrics could not be calculated."
    )

# ============================================================
# CELL-LEVEL ANALYSIS
# ============================================================

st.divider()
st.header("6. Held-out grid-cell analysis")

cell_analysis = (
    selected_data
    .groupby(
        [
            "cell_id",
            "block_id",
            "latitude",
            "longitude",
        ],
        as_index=False,
    )
    .agg(
        samples=("target", "size"),
        actual_positive_days=("target", "sum"),
        mean_raw_score=("raw_probability", "mean"),
        mean_calibrated_score=(
            "calibrated_probability",
            "mean",
        ),
        maximum_calibrated_score=(
            "calibrated_probability",
            "max",
        ),
    )
)

cell_analysis["predicted_positive"] = (
    cell_analysis["mean_calibrated_score"]
    >= threshold
)

cell_analysis = cell_analysis.sort_values(
    "mean_calibrated_score",
    ascending=False,
)

st.subheader("Highest-ranked held-out grid cells")

st.dataframe(
    cell_analysis.head(100),
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    "Download grid-cell analysis CSV",
    data=cell_analysis.to_csv(index=False).encode("utf-8"),
    file_name="spatial_grid_cell_analysis.csv",
    mime="text/csv",
)

# ============================================================
# BLOCK-LEVEL TEST SUMMARY
# ============================================================

st.divider()
st.header("7. Performance by held-out spatial block")

block_rows = []

for block_id, group in selected_data.groupby("block_id"):
    raw = calculate_metrics(
        group,
        "raw_probability",
        threshold,
        baseline_prevalence,
    )

    calibrated = calculate_metrics(
        group,
        "calibrated_probability",
        threshold,
        baseline_prevalence,
    )

    block_rows.append({
        "Block ID": int(block_id),
        "Samples": len(group),
        "Positive cases": int(group["target"].sum()),
        "Prevalence": group["target"].mean(),
        "Raw Brier": raw["Brier score"],
        "Calibrated Brier": calibrated["Brier score"],
        "Raw precision": raw["Precision"],
        "Calibrated precision": calibrated["Precision"],
        "Raw recall": raw["Recall"],
        "Calibrated recall": calibrated["Recall"],
        "Raw PR-AUC": raw["PR-AUC"],
        "Calibrated PR-AUC": calibrated["PR-AUC"],
    })

block_metrics = pd.DataFrame(block_rows)

if not block_metrics.empty:
    block_metrics = block_metrics.sort_values(
        "Calibrated Brier",
        ascending=True,
    )

    st.dataframe(
        block_metrics,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download block performance CSV",
        data=block_metrics.to_csv(index=False).encode("utf-8"),
        file_name="spatial_block_performance.csv",
        mime="text/csv",
    )

# ============================================================
# SAVED EXPERIMENT RESULTS
# ============================================================

st.divider()
st.header("8. Original spatial experiment results")

if not saved_metrics.empty:
    st.caption(
        "These are the saved results from the original experiment. "
        "They may differ from the metrics above if you changed "
        "the date range or classification threshold."
    )

    st.dataframe(
        saved_metrics,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info(
        "The original spatial_metrics.csv file was not found."
    )

# ============================================================
# DOWNLOAD COMPLETE FILTERED TEST DATA
# ============================================================

st.divider()
st.header("9. Export")

st.download_button(
    "Download filtered spatial test predictions",
    data=selected_data.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="filtered_spatial_test_predictions.csv",
    mime="text/csv",
)

# ============================================================
# SCIENTIFIC INTERPRETATION
# ============================================================

st.divider()
st.header("10. Research interpretation")

st.markdown(
    """
    ### What this experiment evaluates

    - The model was trained using one set of geographic blocks.
    - A separate set of geographic blocks was excluded from training.
    - The held-out blocks were evaluated using a later test period.
    - Isotonic calibration was fitted using calibration data from
      the training geography, not the held-out test geography.
    - The selected classification threshold came from validation
      data in the training geography.

    ### Important limitations

    1. This is a retrospective grid-cell classification experiment.
    2. Each sample represents a grid cell on a date, not a unique
       earthquake event.
    3. The target represents at least one M5.0+ event in the
       relevant grid cell during the seven-day target window.
    4. Adjacent target windows overlap.
    5. The held-out blocks are randomly selected spatial tiles.
       They may be adjacent to training blocks.
    6. A 15° × 15° block is not necessarily a distinct tectonic
       region.
    7. Calibration can change when the earthquake distribution
       changes between training and test geography.
    8. A model score is not a validated real-world earthquake
       probability or public warning.

    **This dashboard is a research and monitoring tool. It must
    not be used to issue earthquake warnings or claim that an
    earthquake will occur at a particular place or time.**
    """
)

st.success(
    "Spatial Generalization Explorer loaded. "
    "Use the sidebar to explore the held-out test results."
)

st.caption(
    "Earthquake Prediction with AI | Spatial Generalization Experiment"
)