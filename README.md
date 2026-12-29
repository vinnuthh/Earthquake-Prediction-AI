@'
# Earthquake Prediction AI

An AI-based global seismic activity monitoring and screening research platform using historical earthquake data, machine learning, and live USGS observations.

## Overview

This project combines historical earthquake analysis, machine learning, spatial generalization experiments, and real-time earthquake monitoring.

A Random Forest model trained using five years of earthquake data scores 2,592 global geographical grid cells using recent seismic activity features.

The system is intended for research and relative seismic activity screening. It is not a scientifically validated earthquake prediction or early-warning system. It cannot reliably predict the exact time, location, or magnitude of future earthquakes.

## Features

- Historical earthquake data collection and cleaning.
- Exploratory data analysis and visualization.
- Five-year dataset and feature engineering.
- Random Forest model training and evaluation.
- Chronological backtesting.
- Model calibration experiments.
- Spatial and regional generalization testing.
- Live earthquake data retrieval from USGS.
- Global screening across 2,592 geographical cells.
- Interactive Streamlit dashboards.
- Continuous monitoring and run archiving.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Folium
- Joblib
- USGS Earthquake API

## Project Structure

```text
Earthquake-Prediction-AI/
|
|-- dashboard/
|   |-- app.py
|   |-- portal.py
|   |-- live_prediction.py
|   |-- history_animation.py
|   |-- ai_history_explorer.py
|   |-- model_performance.py
|   |-- calibration_diagnostics.py
|   |-- spatial_generalization_map.py
|
|-- models/
|   |-- random_forest_model_5years.pkl
|
|-- src/
|   |-- data_collection.py
|   |-- data_cleaning.py
|   |-- data_cleaning_5years.py
|   |-- data_analysis.py
|   |-- data_coverage.py
|   |-- eda.py
|   |-- feature_engineering.py
|   |-- feature_engineering_5years.py
|   |-- train_model.py
|   |-- train_model_5years.py
|   |-- model_evaluation.py
|   |-- compare_models.py
|   |-- calibrate_model_5years.py
|   |-- calibrate_backtest_model.py
|   |-- chronological_backtest.py
|   |-- spatial_generalization_test.py
|   |-- strict_spatial_generalization_test.py
|   |-- multi_region_generalization_test.py
|   |-- final_prediction_engine.py
|   |-- continuous_monitor.py
|
|-- dataset/       Local datasets (not included)
|-- reports/       Generated reports (not included)
|-- requirements.txt
|-- README.md
|-- .gitignore