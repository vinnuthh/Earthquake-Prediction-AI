
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT
    / "reports"
    / "calibration_experiment_2026"
    / "calibrated_test_predictions.csv"
)

st.set_page_config(
    page_title="Earthquake AI | Calibration Diagnostics",
    page_icon="🌍",
    layout="wide"
)

# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>
.main {
    background-color: #080d18;
}
.block-container {
    padding-top: 1.5rem;
}
h1, h2, h3 {
    color: #e8f0ff;
}
.metric-card {
    background: #111b2d;
    border: 1px solid #263852;
    padding: 18px;
    border-radius: 12px;
}
.small-note {
    color: #9eacc2;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_predictions(path, modified_time):
    df = pd.read_csv(path)

    required = [
        "cell_id",
        "date",
        "target",
        "raw_probability",
        "calibrated_probability",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in predictions file: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True
    ).dt.tz_convert(None)

    numeric_columns = [
        "cell_id",
        "target",
        "raw_probability",
        "calibrated_probability",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    ).copy()

    df["target"] = df["target"].astype(int)
    df["cell_id"] = df["cell_id"].astype(int)

    df = df[
        df["target"].isin([0, 1])
        & df["cell_id"].between(0, 2591)
        & df["raw_probability"].between(0, 1)
        & df["calibrated_probability"].between(0, 1)
    ].copy()

    df["latitude"] = (
        -90
        + (df["cell_id"] // 72) * 5
        + 2.5
    )

    df["longitude"] = (
        -180
        + (df["cell_id"] % 72) * 5
        + 2.5
    )

    df["month"] = (
        df["date"].dt.to_period("M").astype(str)
    )

    return df

# ============================================================
# GEOGRAPHIC REGION CLASSIFICATION
# ============================================================

def classify_region(row):
    lat = row["latitude"]
    lon = row["longitude"]

    if 5 <= lat <= 85 and -170 <= lon <= -50:
        return "North America"

    if -60 <= lat < 15 and -85 <= lon <= -30:
        return "South America"

    if 35 <= lat <= 75 and -25 <= lon <= 60:
        return "Europe"

    if -40 <= lat < 37 and -20 <= lon <= 55:
        return "Africa"

    if 5 <= lat <= 80 and 40 < lon <= 180:
        return "Asia"

    if -50 <= lat < 5 and 110 <= lon <= 180:
        return "Oceania"

    if lat > 75 or lat < -50:
        return "Polar regions"

    return "Other regions"

def add_regions(df):
    df = df.copy()

    df["region"] = df.apply(
        classify_region,
        axis=1
    )

    return df

# ============================================================
# METRICS
# ============================================================

def expected_calibration_error(
    y_true,
    probabilities,
    n_bins=10
):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    rows = []

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(
            probabilities[mask].mean()
        )

        observed_frequency = float(
            y_true[mask].mean()
        )

        weight = count / len(y_true)

        ece += weight * abs(
            mean_probability - observed_frequency
        )

        rows.append({
            "bin": f"{lower:.1f}–{upper:.1f}",
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "absolute_gap": abs(
                mean_probability - observed_frequency
            )
        })

    return float(ece), pd.DataFrame(rows)

def calculate_summary(df, probability_column):
    y = df["target"].to_numpy()

    p = df[probability_column].to_numpy()

    ece, _ = expected_calibration_error(y, p)

    return {
        "Brier score": brier_score_loss(y, p),
        "ECE (10 bins)": ece,
        "Mean predicted probability": p.mean(),
        "Actual event frequency": y.mean(),
        "Samples": len(df),
        "Positive samples": int(y.sum())
    }

def monthly_metrics(df, probability_column):
    rows = []

    for month, group in df.groupby("month"):
        y = group["target"].to_numpy()
        p = group[probability_column].to_numpy()

        ece, _ = expected_calibration_error(y, p)

        rows.append({
            "Month": month,
            "Samples": len(group),
            "Events": int(y.sum()),
            "Actual frequency": y.mean(),
            "Mean predicted": p.mean(),
            "Brier score": brier_score_loss(y, p),
            "ECE": ece,
        })

    return pd.DataFrame(rows)

def region_metrics(df, probability_column):
    rows = []

    for region, group in df.groupby("region"):
        y = group["target"].to_numpy()
        p = group[probability_column].to_numpy()

        ece, _ = expected_calibration_error(y, p)

        rows.append({
            "Region": region,
            "Samples": len(group),
            "Events": int(y.sum()),
            "Actual frequency": y.mean(),
            "Mean predicted": p.mean(),
            "Brier score": brier_score_loss(y, p),
            "ECE": ece,
        })

    return pd.DataFrame(rows).sort_values(
        "Samples",
        ascending=False
    )

# ============================================================
# RELIABILITY DIAGRAM
# ============================================================

def reliability_figure(df):
    y = df["target"].to_numpy()

    raw = df["raw_probability"].to_numpy()

    calibrated = df[
        "calibrated_probability"
    ].to_numpy()

    raw_fraction, raw_mean = calibration_curve(
        y,
        raw,
        n_bins=10,
        strategy="quantile"
    )

    cal_fraction, cal_mean = calibration_curve(
        y,
        calibrated,
        n_bins=10,
        strategy="quantile"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line=dict(
                color="white",
                dash="dash"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=raw_mean,
            y=raw_fraction,
            mode="lines+markers",
            name="Raw model",
            line=dict(width=3),
            marker=dict(size=9)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=cal_mean,
            y=cal_fraction,
            mode="lines+markers",
            name="Calibrated model",
            line=dict(width=3),
            marker=dict(size=9)
        )
    )

    fig.update_layout(
        title="Reliability Diagram",
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed event frequency",
        xaxis=dict(
            range=[0, 1],
            tickformat=".0%"
        ),
        yaxis=dict(
            range=[0, 1],
            tickformat=".0%"
        ),
        template="plotly_dark",
        height=500,
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    return fig

# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

def probability_distribution(df):
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=df["raw_probability"],
            name="Raw model",
            opacity=0.65,
            nbinsx=50
        )
    )

    fig.add_trace(
        go.Histogram(
            x=df["calibrated_probability"],
            name="Calibrated model",
            opacity=0.65,
            nbinsx=50
        )
    )

    fig.update_layout(
        title="Raw vs Calibrated Probability Distribution",
        xaxis_title="Predicted probability",
        yaxis_title="Number of cell-day samples",
        barmode="overlay",
        template="plotly_dark",
        height=450
    )

    return fig

# ============================================================
# GEOGRAPHIC MAP
# ============================================================

def geographic_figure(region_data):
    fig = px.bar(
        region_data,
        x="Region",
        y="Brier score",
        color="Brier score",
        hover_data=[
            "Samples",
            "Events",
            "Actual frequency",
            "Mean predicted",
            "ECE"
        ],
        title="Calibrated Model Brier Score by Region",
        template="plotly_dark",
        color_continuous_scale="RdYlGn_r"
    )

    fig.update_layout(
        height=450,
        xaxis_title="Geographic region",
        yaxis_title="Brier score"
    )

    return fig

# ============================================================
# MAIN APPLICATION
# ============================================================

st.title("🌍 Earthquake AI — Calibration Diagnostics")

st.markdown(
    "### Testing whether AI probability estimates match observed seismic activity"
)

st.caption(
    "Research dashboard | Chronological unseen test period | 2026"
)

if not PREDICTIONS_FILE.exists():
    st.error(
        f"Predictions file not found: {PREDICTIONS_FILE}"
    )

    st.info(
        "Run python src/calibrate_backtest_model.py first."
    )

    st.stop()

try:
    df = load_predictions(
        str(PREDICTIONS_FILE),
        PREDICTIONS_FILE.stat().st_mtime
    )

except Exception as error:
    st.error(f"Could not load predictions: {error}")
    st.stop()

if df.empty:
    st.error("The predictions dataset is empty.")
    st.stop()

df = add_regions(df)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Diagnostics Controls")

min_date = df["date"].min().date()
max_date = df["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Test period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(selected_dates, (tuple, list)):
    if len(selected_dates) == 2:
        start_date, end_date = selected_dates
    elif len(selected_dates) == 1:
        start_date = selected_dates[0]
        end_date = selected_dates[0]
    else:
        start_date = min_date
        end_date = max_date
else:
    start_date = selected_dates
    end_date = selected_dates

region_options = [
    "All regions"
] + sorted(df["region"].unique().tolist())

selected_region = st.sidebar.selectbox(
    "Geographic region",
    region_options
)

filtered = df[
    (df["date"].dt.date >= start_date)
    & (df["date"].dt.date <= end_date)
].copy()

if selected_region != "All regions":
    filtered = filtered[
        filtered["region"] == selected_region
    ].copy()

if filtered.empty:
    st.warning("No records available for this selection.")
    st.stop()

# ============================================================
# TOP METRICS
# ============================================================

raw_summary = calculate_summary(
    filtered,
    "raw_probability"
)

cal_summary = calculate_summary(
    filtered,
    "calibrated_probability"
)

brier_improvement = (
    raw_summary["Brier score"]
    - cal_summary["Brier score"]
)

improvement_percent = (
    brier_improvement
    / raw_summary["Brier score"]
    * 100
    if raw_summary["Brier score"] > 0
    else 0
)

st.markdown("## Overall Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Test samples",
    f"{len(filtered):,}"
)

col2.metric(
    "Observed event frequency",
    f"{filtered['target'].mean():.3%}"
)

col3.metric(
    "Calibrated Brier score",
    f"{cal_summary['Brier score']:.6f}",
    delta=f"{-brier_improvement:.6f} vs raw",
    delta_color="inverse"
)

col4.metric(
    "Brier improvement",
    f"{improvement_percent:.2f}%"
)

st.caption(
    "Brier score and ECE measure probability quality. "
    "Lower values are better."
)

# ============================================================
# RELIABILITY
# ============================================================

st.markdown("---")
st.header("1. Probability Reliability")

st.plotly_chart(
    reliability_figure(filtered),
    use_container_width=True
)

st.info(
    "A well-calibrated model should have observed event "
    "frequencies close to its predicted probabilities. "
    "The diagonal represents perfect calibration."
)

# ============================================================
# ECE COMPARISON
# ============================================================

raw_ece, raw_bins = expected_calibration_error(
    filtered["target"],
    filtered["raw_probability"]
)

cal_ece, cal_bins = expected_calibration_error(
    filtered["target"],
    filtered["calibrated_probability"]
)

ece_col1, ece_col2 = st.columns(2)

ece_col1.metric(
    "Raw model ECE",
    f"{raw_ece:.6f}"
)

ece_col2.metric(
    "Calibrated model ECE",
    f"{cal_ece:.6f}",
    delta=f"{cal_ece - raw_ece:.6f}",
    delta_color="inverse"
)

st.subheader("Calibration bin details")

st.write("Calibrated model")

st.dataframe(
    cal_bins,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

st.markdown("---")
st.header("2. Probability Distribution")

st.plotly_chart(
    probability_distribution(filtered),
    use_container_width=True
)

# ============================================================
# MONTHLY PERFORMANCE
# ============================================================

st.markdown("---")
st.header("3. Monthly Calibration Stability")

monthly_raw = monthly_metrics(
    filtered,
    "raw_probability"
)

monthly_cal = monthly_metrics(
    filtered,
    "calibrated_probability"
)

monthly = monthly_raw[
    [
        "Month",
        "Samples",
        "Events",
        "Brier score",
        "ECE"
    ]
].merge(
    monthly_cal[
        [
            "Month",
            "Brier score",
            "ECE"
        ]
    ],
    on="Month",
    suffixes=("_raw", "_calibrated")
)

fig_monthly = go.Figure()

fig_monthly.add_trace(
    go.Scatter(
        x=monthly["Month"],
        y=monthly["Brier score_raw"],
        mode="lines+markers",
        name="Raw Brier"
    )
)

fig_monthly.add_trace(
    go.Scatter(
        x=monthly["Month"],
        y=monthly["Brier score_calibrated"],
        mode="lines+markers",
        name="Calibrated Brier"
    )
)

fig_monthly.update_layout(
    title="Monthly Brier Score",
    xaxis_title="Month",
    yaxis_title="Brier score",
    template="plotly_dark",
    height=420
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True
)

st.dataframe(
    monthly,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# GEOGRAPHIC PERFORMANCE
# ============================================================

st.markdown("---")
st.header("4. Geographic Calibration Analysis")

region_data = region_metrics(
    filtered,
    "calibrated_probability"
)

st.plotly_chart(
    geographic_figure(region_data),
    use_container_width=True
)

st.dataframe(
    region_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Regions are approximate geographic groupings derived "
    "from the centers of the 5° grid cells. They are not "
    "official tectonic or seismic regions."
)

# ============================================================
# SUMMARY COMPARISON
# ============================================================

st.markdown("---")
st.header("5. Model Comparison")

comparison = pd.DataFrame([
    {
        "Metric": "Brier score",
        "Raw model": raw_summary["Brier score"],
        "Calibrated model": cal_summary["Brier score"]
    },
    {
        "Metric": "ECE (10 bins)",
        "Raw model": raw_ece,
        "Calibrated model": cal_ece
    },
    {
        "Metric": "Mean predicted probability",
        "Raw model": raw_summary["Mean predicted probability"],
        "Calibrated model": cal_summary["Mean predicted probability"]
    },
    {
        "Metric": "Actual event frequency",
        "Raw model": raw_summary["Actual event frequency"],
        "Calibrated model": cal_summary["Actual event frequency"]
    }
])

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# DOWNLOADS
# ============================================================

st.markdown("---")
st.header("6. Download Research Results")

col1, col2, col3 = st.columns(3)

with col1:
    st.download_button(
        "Download filtered predictions",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_calibration_predictions.csv",
        mime="text/csv"
    )

with col2:
    st.download_button(
        "Download monthly metrics",
        data=monthly.to_csv(index=False).encode("utf-8"),
        file_name="monthly_calibration_metrics.csv",
        mime="text/csv"
    )

with col3:
    st.download_button(
        "Download regional metrics",
        data=region_data.to_csv(index=False).encode("utf-8"),
        file_name="regional_calibration_metrics.csv",
        mime="text/csv"
    )

# ============================================================
# SCIENTIFIC NOTES
# ============================================================

st.markdown("---")

with st.expander("Research methodology and limitations"):
    st.markdown("""
    **Dataset**

    - USGS earthquake-derived historical features.
    - 5° × 5° global spatial grid.
    - Each record represents one grid-cell/day.
    - Test period begins January 1, 2026.

    **Prediction target**

    The target is whether at least one magnitude 5.0 or greater
    earthquake occurs in the same grid cell during the
    seven-day future target window.

    **Calibration**

    Isotonic regression was fitted using a separate historical
    calibration period. The threshold was selected using a
    later validation period.

    **Metrics**

    - Brier score: mean squared probability error.
    - ECE: weighted absolute difference between predicted
      probability and observed frequency across ten bins.
    - Reliability diagram: compares predicted and observed
      event frequencies.

    **Important limitations**

    - This is retrospective cell-day classification.
    - Seven-day target windows overlap across successive dates.
    - A 5° grid is geographically large.
    - Regional groupings are approximate.
    - Calibration can drift as seismic activity changes.
    - Results do not establish reliable earthquake prediction.

    This application is a research and monitoring tool,
    not an earthquake early-warning system.
    """)

st.success(
    "Calibration diagnostics loaded successfully."
)