
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)
from sklearn.calibration import calibration_curve

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"
MODEL_FILE = ROOT / "models" / "random_forest_model_5years.pkl"

LAT_BINS = 36
LON_BINS = 72
GRID_SIZE = 5

FEATURES = [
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

REQUIRED_COLUMNS = [
    "cell_id",
    "date",
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "target"
]

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Model Performance Lab",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Model Performance & Accuracy Lab")

st.markdown(
    """
    Evaluate the five-year Random Forest model against the historical
    earthquake dataset.

    This page measures retrospective classification performance.
    It does not establish reliable real-world earthquake prediction.
    """
)

# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data(show_spinner=False)
def load_dataset(file_path, modified_time):

    df = pd.read_csv(
        file_path,
        usecols=REQUIRED_COLUMNS
    )

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    df["cell_id"] = pd.to_numeric(
        df["cell_id"],
        errors="coerce"
    )

    df["target"] = pd.to_numeric(
        df["target"],
        errors="coerce"
    )

    numeric_columns = [
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "cell_id", "target"]
    )

    df = df[
        df["target"].isin([0, 1])
    ].copy()

    df["cell_id"] = df["cell_id"].astype(int)
    df["target"] = df["target"].astype(int)

    df = df[
        df["cell_id"].between(0, LAT_BINS * LON_BINS - 1)
    ].copy()

    return df

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model(file_path, modified_time):

    package = joblib.load(file_path)

    if isinstance(package, dict):

        model = package["model"]

        saved_threshold = package.get(
            "threshold",
            0.5
        )

        saved_features = package.get(
            "features",
            FEATURES
        )

    else:

        model = package
        saved_threshold = 0.5
        saved_features = FEATURES

    return model, float(saved_threshold), list(saved_features)

# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(df, model_features):

    data = df.copy()

    data["lat_bin"] = data["cell_id"] // LON_BINS
    data["lon_bin"] = data["cell_id"] % LON_BINS

    data["latitude"] = (
        -90 + data["lat_bin"] * GRID_SIZE + GRID_SIZE / 2
    )

    data["longitude"] = (
        -180 + data["lon_bin"] * GRID_SIZE + GRID_SIZE / 2
    )

    latitude_radians = np.radians(data["latitude"])
    longitude_radians = np.radians(data["longitude"])

    data["latitude_sin"] = np.sin(latitude_radians)
    data["latitude_cos"] = np.cos(latitude_radians)

    data["longitude_sin"] = np.sin(longitude_radians)
    data["longitude_cos"] = np.cos(longitude_radians)

    for feature in model_features:

        if feature not in data.columns:
            raise ValueError(
                f"Required model feature missing: {feature}"
            )

    X = data[model_features].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(0)

    return X

# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(df, model, model_features, threshold):

    X = prepare_features(
        df,
        model_features
    )

    y_true = df["target"].to_numpy()

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model does not contain positive class 1."
        )

    positive_index = classes.index(1)

    y_score = probabilities[:, positive_index]

    y_pred = (
        y_score >= threshold
    ).astype(int)

    metrics = {
        "samples": len(y_true),
        "actual_positive": int(y_true.sum()),
        "actual_negative": int((y_true == 0).sum()),
        "prevalence": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "brier": brier_score_loss(
            y_true, y_score
        )
    }

    if len(np.unique(y_true)) == 2:

        metrics["roc_auc"] = roc_auc_score(
            y_true,
            y_score
        )

        metrics["pr_auc"] = average_precision_score(
            y_true,
            y_score
        )

    else:

        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    return metrics, matrix, y_true, y_score, y_pred

# ============================================================
# HEADER AND FILE CHECKS
# ============================================================

if not DATA_FILE.exists():

    st.error(
        f"Dataset not found: {DATA_FILE}"
    )
    st.stop()

if not MODEL_FILE.exists():

    st.error(
        f"Model not found: {MODEL_FILE}"
    )
    st.stop()

try:

    with st.spinner("Loading five-year dataset..."):

        df = load_dataset(
            str(DATA_FILE),
            DATA_FILE.stat().st_mtime
        )

    with st.spinner("Loading trained Random Forest model..."):

        model, saved_threshold, model_features = load_model(
            str(MODEL_FILE),
            MODEL_FILE.stat().st_mtime
        )

except Exception as error:

    st.error(f"Loading failed: {error}")
    st.stop()

missing_features = [
    feature
    for feature in model_features
    if feature not in FEATURES
]

if missing_features:

    st.error(
        "The model contains unexpected features: "
        + ", ".join(missing_features)
    )
    st.stop()

if df.empty:

    st.error("The dataset contains no valid evaluation records.")
    st.stop()

# ============================================================
# DATASET OVERVIEW
# ============================================================

st.success("Dataset and model loaded successfully.")

minimum_date = df["date"].min().date()
maximum_date = df["date"].max().date()

total_samples = len(df)
total_positive = int(df["target"].sum())

overview1, overview2, overview3, overview4 = st.columns(4)

overview1.metric(
    "Total cell-day samples",
    f"{total_samples:,}"
)

overview2.metric(
    "Positive samples",
    f"{total_positive:,}"
)

overview3.metric(
    "Negative samples",
    f"{total_samples - total_positive:,}"
)

overview4.metric(
    "Overall positive rate",
    f"{100 * total_positive / total_samples:.3f}%"
)

st.caption(
    f"Dataset coverage: {minimum_date} to {maximum_date}"
)

# ============================================================
# EVALUATION CONTROLS
# ============================================================

st.divider()

st.subheader("⚙️ Evaluation Settings")

default_start = max(
    minimum_date,
    maximum_date - pd.Timedelta(days=89)
)

default_end = maximum_date

col1, col2 = st.columns(2)

with col1:

    selected_dates = st.date_input(
        "Evaluation date range",
        value=(default_start, default_end),
        min_value=minimum_date,
        max_value=maximum_date
    )

with col2:

    threshold = st.slider(
        "Classification threshold",
        min_value=0.01,
        max_value=0.99,
        value=float(
            np.clip(saved_threshold, 0.01, 0.99)
        ),
        step=0.01
    )

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:

    st.warning("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = selected_dates

if start_date > end_date:

    st.error("Start date must be before end date.")
    st.stop()

# ============================================================
# FILTER DATA
# ============================================================

start_timestamp = pd.Timestamp(
    start_date,
    tz="UTC"
)

end_timestamp = (
    pd.Timestamp(end_date, tz="UTC")
    + pd.Timedelta(days=1)
)

evaluation_df = df[
    (df["date"] >= start_timestamp) &
    (df["date"] < end_timestamp)
].copy()

if evaluation_df.empty:

    st.warning("No samples found in the selected date range.")
    st.stop()

st.write(
    f"Evaluation samples: **{len(evaluation_df):,}**"
)

# ============================================================
# EVALUATION BUTTON
# ============================================================

if st.button(
    "🚀 RUN MODEL EVALUATION",
    type="primary",
    use_container_width=True
):

    try:

        with st.spinner(
            "Running model predictions and calculating metrics..."
        ):

            metrics, matrix, y_true, y_score, y_pred = evaluate_model(
                evaluation_df,
                model,
                model_features,
                threshold
            )

        st.session_state["evaluation_result"] = {
            "metrics": metrics,
            "matrix": matrix,
            "y_true": y_true,
            "y_score": y_score,
            "y_pred": y_pred,
            "threshold": threshold,
            "start_date": str(start_date),
            "end_date": str(end_date)
        }

    except Exception as error:

        st.error(f"Evaluation failed: {error}")

# ============================================================
# DISPLAY RESULTS
# ============================================================

if "evaluation_result" not in st.session_state:

    st.info(
        "Choose a date range and click RUN MODEL EVALUATION."
    )
    st.stop()

result = st.session_state["evaluation_result"]

metrics = result["metrics"]
matrix = result["matrix"]

y_true = result["y_true"]
y_score = result["y_score"]
y_pred = result["y_pred"]

if result["threshold"] != threshold:

    st.warning(
        "The slider threshold has changed. Run the evaluation again "
        "to update the displayed results."
    )
    st.stop()

if (
    result["start_date"] != str(start_date)
    or result["end_date"] != str(end_date)
):

    st.warning(
        "The date range has changed. Run the evaluation again "
        "to update the displayed results."
    )
    st.stop()

st.divider()

st.header("📈 Model Performance Results")

st.caption(
    f"Evaluated period: {result['start_date']} to {result['end_date']} | "
    f"Threshold: {threshold:.2f}"
)

# ============================================================
# MAIN METRICS
# ============================================================

metric_cols = st.columns(4)

metric_items = [
    ("Precision", metrics["precision"]),
    ("Recall", metrics["recall"]),
    ("F1 Score", metrics["f1"]),
    ("Accuracy", metrics["accuracy"])
]

for column, (label, value) in zip(metric_cols, metric_items):

    column.metric(
        label,
        f"{value:.4f}",
        f"{value * 100:.2f}%"
    )

metric_cols2 = st.columns(4)

metric_items2 = [
    ("ROC-AUC", metrics["roc_auc"]),
    ("PR-AUC", metrics["pr_auc"]),
    ("Brier Score", metrics["brier"]),
    ("Positive Rate", metrics["prevalence"])
]

for column, (label, value) in zip(metric_cols2, metric_items2):

    if np.isnan(value):

        column.metric(label, "N/A")

    else:

        column.metric(
            label,
            f"{value:.4f}"
        )

# ============================================================
# CONFUSION MATRIX
# ============================================================

st.divider()

st.subheader("🎯 Confusion Matrix")

tn, fp, fn, tp = matrix.ravel()

cm_fig = go.Figure(
    data=go.Heatmap(
        z=matrix,
        x=[
            "Predicted Negative",
            "Predicted Positive"
        ],
        y=[
            "Actual Negative",
            "Actual Positive"
        ],
        text=[
            [f"TN: {tn:,}", f"FP: {fp:,}"],
            [f"FN: {fn:,}", f"TP: {tp:,}"]
        ],
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True
    )
)

cm_fig.update_layout(
    height=420,
    xaxis_title="Model Prediction",
    yaxis_title="Actual Target",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(
    cm_fig,
    use_container_width=True
)

# ============================================================
# CLASSIFICATION COUNTS
# ============================================================

count_cols = st.columns(4)

count_cols[0].metric(
    "True Positives",
    f"{tp:,}"
)

count_cols[1].metric(
    "False Positives",
    f"{fp:,}"
)

count_cols[2].metric(
    "True Negatives",
    f"{tn:,}"
)

count_cols[3].metric(
    "False Negatives",
    f"{fn:,}"
)

# ============================================================
# BASELINE COMPARISON
# ============================================================

st.divider()

st.subheader("⚖️ Model vs Prevalence Baseline")

prevalence = metrics["prevalence"]

baseline_brier = prevalence * (1 - prevalence)

comparison = pd.DataFrame({
    "Method": [
        "AI Random Forest",
        "Constant prevalence baseline"
    ],
    "Brier Score": [
        metrics["brier"],
        baseline_brier
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

if metrics["brier"] < baseline_brier:

    st.success(
        "The model has a lower Brier score than the constant "
        "prevalence baseline on this selected dataset."
    )

else:

    st.warning(
        "The model has a higher Brier score than the constant "
        "prevalence baseline. Its probability estimates do not "
        "outperform this simple reference."
    )

# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

st.divider()

st.subheader("📉 Precision-Recall Curve")

if len(np.unique(y_true)) == 2:

    precision_values, recall_values, _ = precision_recall_curve(
        y_true,
        y_score
    )

    pr_fig = go.Figure()

    pr_fig.add_trace(
        go.Scatter(
            x=recall_values,
            y=precision_values,
            mode="lines",
            name="Random Forest"
        )
    )

    pr_fig.add_hline(
        y=metrics["prevalence"],
        line_dash="dash",
        annotation_text="Prevalence baseline"
    )

    pr_fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=450
    )

    st.plotly_chart(
        pr_fig,
        use_container_width=True
    )

else:

    st.info(
        "A Precision-Recall curve requires both positive and negative samples."
    )

# ============================================================
# ROC CURVE
# ============================================================

st.subheader("📈 ROC Curve")

if len(np.unique(y_true)) == 2:

    fpr, tpr, _ = roc_curve(
        y_true,
        y_score
    )

    roc_fig = go.Figure()

    roc_fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name="Random Forest"
        )
    )

    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash"),
            name="Random baseline"
        )
    )

    roc_fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=450
    )

    st.plotly_chart(
        roc_fig,
        use_container_width=True
    )

# ============================================================
# CALIBRATION CURVE
# ============================================================

st.divider()

st.subheader("🧪 Probability Calibration Check")

st.markdown(
    """
    A calibrated model should produce approximately 10% positive outcomes
    among samples assigned a score near 0.10, 20% near 0.20, and so on.

    This chart checks that relationship. It does not calibrate or modify
    the model.
    """
)

if len(np.unique(y_true)) == 2:

    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        y_score,
        n_bins=10,
        strategy="quantile"
    )

    calibration_fig = go.Figure()

    calibration_fig.add_trace(
        go.Scatter(
            x=mean_predicted,
            y=fraction_positive,
            mode="lines+markers",
            name="Random Forest"
        )
    )

    calibration_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash"),
            name="Perfect calibration"
        )
    )

    calibration_fig.update_layout(
        xaxis_title="Mean predicted score",
        yaxis_title="Observed positive frequency",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=450
    )

    st.plotly_chart(
        calibration_fig,
        use_container_width=True
    )

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

st.divider()

st.subheader("🧠 Random Forest Feature Importance")

if hasattr(model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": model_features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=True
    )

    importance_fig = go.Figure(
        go.Bar(
            x=importance["Importance"],
            y=importance["Feature"],
            orientation="h"
        )
    )

    importance_fig.update_layout(
        xaxis_title="Feature importance",
        yaxis_title="Input feature",
        height=500
    )

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

else:

    st.info(
        "This model does not expose built-in feature importance."
    )

# ============================================================
# EXPORT RESULTS
# ============================================================

st.divider()

st.subheader("⬇️ Download Evaluation Results")

metrics_df = pd.DataFrame({
    "Metric": list(metrics.keys()),
    "Value": list(metrics.values())
})

metrics_csv = metrics_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download evaluation metrics CSV",
    data=metrics_csv,
    file_name="earthquake_model_evaluation.csv",
    mime="text/csv"
)

# ============================================================
# SCIENTIFIC INTERPRETATION
# ============================================================

st.divider()

with st.expander("🔬 How to interpret these results"):

    st.markdown(
        """
        **Precision:** Among cell-days classified positive, how many
        actually had a positive target?

        **Recall:** Among positive cell-days, how many did the model
        classify as positive?

        **F1 score:** Harmonic mean of precision and recall.

        **ROC-AUC:** Measures ranking discrimination across thresholds.

        **PR-AUC:** Measures precision-recall performance and is useful
        for imbalanced datasets.

        **Brier score:** Mean squared difference between model scores
        and binary outcomes. Lower is better.

        **Confusion matrix:** Counts correct and incorrect positive
        and negative classifications.

        **Feature importance:** Shows how much the Random Forest used
        each input feature when making its splits. It does not establish
        causation.
        """
    )

with st.expander("⚠️ Important evaluation limitations"):

    st.markdown(
        """
        - Each sample is a 5° grid-cell/day, not an individual earthquake.
        - The target represents at least one M5.0+ event in the future
          seven-day window for that cell.
        - Seven-day target windows overlap.
        - Nearby grid cells and dates are not statistically independent.
        - A selected evaluation period may overlap the model's training
          data. This dashboard cannot establish an independent test
          unless the training period is verified.
        - The prevalence baseline is a reference, not a complete
          operational forecasting benchmark.
        - The Brier score comparison does not prove that model scores
          are calibrated.
        - These metrics must not be interpreted as public earthquake
          warning performance.
        """
    )

st.caption(
    "Earthquake Prediction with AI | Experimental retrospective model evaluation"
)