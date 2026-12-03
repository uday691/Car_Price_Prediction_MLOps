from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ROOT, MODEL_PATH, DATA_RAW, TRAIN_PATH, REPORTS_DIR, TARGET
from src.feature_engineering import engineer_features

LOG_DIR = ROOT / "logs"
PREDICTION_LOG = LOG_DIR / "predictions.csv"

st.set_page_config(
    page_title="Car Price Prediction | MLOps",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 14px; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_reference_data():
    source = TRAIN_PATH if TRAIN_PATH.exists() else DATA_RAW
    if not source.exists():
        raise FileNotFoundError(f"Reference dataset not found: {source}")
    data = pd.read_csv(source)
    return data.drop_duplicates()


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run the training pipeline first."
        )
    return joblib.load(MODEL_PATH)


def read_json(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def append_prediction(input_row, predicted_price):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = input_row.copy()
    record["predicted_msrp"] = float(predicted_price)
    record["prediction_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame([record])
    if PREDICTION_LOG.exists():
        old_data = pd.read_csv(PREDICTION_LOG)
        new_data = pd.concat([old_data, new_data], ignore_index=True)
    new_data.to_csv(PREDICTION_LOG, index=False)


def calculate_drift(reference, current):
    """Compare incoming feature distributions with the training reference data."""
    from scipy.stats import chi2_contingency, ks_2samp

    results = []
    ignored = {TARGET, "predicted_msrp", "prediction_time"}
    common_columns = [c for c in reference.columns if c in current.columns and c not in ignored]

    for column in common_columns:
        ref_series = reference[column]
        cur_series = current[column]
        if pd.api.types.is_numeric_dtype(ref_series):
            ref_values = pd.to_numeric(ref_series, errors="coerce").dropna()
            cur_values = pd.to_numeric(cur_series, errors="coerce").dropna()
            if len(ref_values) < 2 or len(cur_values) < 2:
                continue
            statistic, p_value = ks_2samp(ref_values, cur_values)
            results.append({
                "feature": column,
                "feature_type": "Numerical",
                "test": "Kolmogorov-Smirnov",
                "statistic": float(statistic),
                "p_value": float(p_value),
                "drift_detected": bool(p_value < 0.05),
            })
        else:
            ref_values = ref_series.fillna("Missing").astype(str)
            cur_values = cur_series.fillna("Missing").astype(str)
            categories = sorted(set(ref_values.unique()) | set(cur_values.unique()))
            if len(categories) < 2:
                continue
            ref_counts = ref_values.value_counts().reindex(categories, fill_value=0)
            cur_counts = cur_values.value_counts().reindex(categories, fill_value=0)
            contingency = np.vstack([ref_counts.values, cur_counts.values])
            # Drop categories absent from both groups (defensive; normally none).
            contingency = contingency[:, contingency.sum(axis=0) > 0]
            if contingency.shape[1] < 2:
                continue
            try:
                statistic, p_value, _, _ = chi2_contingency(contingency)
            except ValueError:
                continue
            results.append({
                "feature": column,
                "feature_type": "Categorical",
                "test": "Chi-square",
                "statistic": float(statistic),
                "p_value": float(p_value),
                "drift_detected": bool(p_value < 0.05),
            })
    return pd.DataFrame(results)


def show_live_inference(reference, artifact):
    st.subheader("Estimate a car's market price")
    st.write("Enter the vehicle details below. The saved preprocessing and model pipeline will generate the estimate.")

    makes = sorted(reference["Make"].dropna().astype(str).unique())
    make = st.selectbox("Car Make", makes, key="car_make")
    model_options = sorted(
        reference.loc[reference["Make"].astype(str) == make, "Model"].dropna().astype(str).unique()
    )
    model_name = st.selectbox("Car Model", model_options, key="car_model")

    col1, col2, col3 = st.columns(3)
    with col1:
        min_year = int(pd.to_numeric(reference["Year"], errors="coerce").min())
        year = st.number_input("Manufacturing Year", min_value=min_year, max_value=int(artifact["reference_year"]) + 2, value=min(2020, int(artifact["reference_year"])), step=1)
        fuel_options = sorted(reference["Engine Fuel Type"].dropna().astype(str).unique())
        fuel = st.selectbox("Engine Fuel Type", fuel_options)
        transmission_options = sorted(reference["Transmission Type"].dropna().astype(str).unique())
        transmission = st.selectbox("Transmission Type", transmission_options)
        driven_options = sorted(reference["Driven_Wheels"].dropna().astype(str).unique())
        driven = st.selectbox("Driven Wheels", driven_options)
    with col2:
        hp_default = float(pd.to_numeric(reference["Engine HP"], errors="coerce").median())
        hp = st.number_input("Engine HP", min_value=1.0, max_value=2000.0, value=hp_default)
        cylinders_default = float(pd.to_numeric(reference["Engine Cylinders"], errors="coerce").median())
        cylinders = st.number_input("Engine Cylinders", min_value=0.0, max_value=20.0, value=cylinders_default, step=1.0)
        doors = st.selectbox("Number of Doors", [2.0, 3.0, 4.0])
        popularity = st.number_input("Popularity", min_value=0, max_value=100000, value=int(reference["Popularity"].median()))
    with col3:
        size_options = sorted(reference["Vehicle Size"].dropna().astype(str).unique())
        size = st.selectbox("Vehicle Size", size_options)
        style_options = sorted(reference["Vehicle Style"].dropna().astype(str).unique())
        style = st.selectbox("Vehicle Style", style_options)
        category_options = ["Not specified"] + sorted(reference["Market Category"].dropna().astype(str).unique())
        category = st.selectbox("Market Category", category_options)
        city_default = float(pd.to_numeric(reference["city mpg"], errors="coerce").median())
        city_mpg = st.number_input("City MPG", min_value=1.0, max_value=250.0, value=city_default)
        highway_default = float(pd.to_numeric(reference["highway MPG"], errors="coerce").median())
        highway_mpg = st.number_input("Highway MPG", min_value=1.0, max_value=300.0, value=highway_default)

    if st.button("Predict Car Price", type="primary", use_container_width=True):
        raw_input = {
            "Make": make,
            "Model": model_name,
            "Year": int(year),
            "Engine Fuel Type": fuel,
            "Engine HP": float(hp),
            "Engine Cylinders": float(cylinders),
            "Transmission Type": transmission,
            "Driven_Wheels": driven,
            "Number of Doors": float(doors),
            "Market Category": np.nan if category == "Not specified" else category,
            "Vehicle Size": size,
            "Vehicle Style": style,
            "highway MPG": float(highway_mpg),
            "city mpg": float(city_mpg),
            "Popularity": int(popularity),
        }
        input_df = pd.DataFrame([raw_input])
        engineered, _ = engineer_features(input_df, artifact["reference_year"])
        expected_columns = artifact["input_columns"]
        missing = [c for c in expected_columns if c not in engineered.columns]
        if missing:
            st.error("The model expects features that are missing from the input: " + ", ".join(missing))
        else:
            prediction = float(artifact["model"].predict(engineered[expected_columns])[0])
            append_prediction(raw_input, prediction)
            st.success("Prediction completed successfully")
            st.metric("Estimated Car MSRP", f"${prediction:,.2f}")
            st.caption("This is a model estimate, not a guaranteed selling price.")


def show_lineage_and_metrics(artifact):
    st.subheader("Model lineage")
    model_file_time = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%d %b %Y, %I:%M %p")
    comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv") if (REPORTS_DIR / "model_comparison.csv").exists() else pd.DataFrame()
    selection = read_json(REPORTS_DIR / "model_selection.json")

    a, b, c = st.columns(3)
    a.metric("Champion Model", str(artifact.get("model_name", selection.get("champion", "Unknown"))))
    b.metric("Model Artifact", MODEL_PATH.name)
    c.metric("Artifact Last Modified", model_file_time)

    st.markdown("#### Training details")
    train_rows = len(pd.read_csv(TRAIN_PATH)) if TRAIN_PATH.exists() else 0
    test_rows = len(pd.read_csv(ROOT / "data" / "processed" / "test.csv")) if (ROOT / "data" / "processed" / "test.csv").exists() else 0
    d1, d2, d3 = st.columns(3)
    d1.metric("Training Rows", f"{train_rows:,}")
    d2.metric("Testing Rows", f"{test_rows:,}")
    d3.metric("Input Features", len(artifact.get("input_columns", [])))
    st.write("**Reference year:**", artifact.get("reference_year", "Not recorded"))
    st.write("**Selected algorithm:**", artifact.get("model_name", "Not recorded"))
    st.write("**Best hyperparameters:**")
    st.json(artifact.get("best_params", {}))

    st.markdown("#### Champion model metrics")
    metrics = artifact.get("metrics", {})
    metric_cols = st.columns(4)
    for col, metric_name, label in zip(metric_cols, ["mae", "mse", "rmse", "r2"], ["MAE", "MSE", "RMSE", "R²"]):
        value = metrics.get(metric_name)
        col.metric(label, f"{value:,.4f}" if value is not None else "N/A")

    st.markdown("#### Model comparison")
    if not comparison.empty:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        if "rmse" in comparison.columns and "model" in comparison.columns:
            chart_data = comparison.set_index("model")[["rmse", "mae"]]
            st.bar_chart(chart_data)
    else:
        st.info("No model_comparison.csv report was found. Run the training stage to generate it.")

    st.markdown("#### MLflow experiment tracking")
    try:
        import mlflow
        tracking_db = ROOT / "mlflow.db"
        if tracking_db.exists():
            mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
        else:
            mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        experiments = mlflow.search_experiments()
        experiment_rows = []
        for experiment in experiments:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=100)
            if not runs.empty:
                runs.insert(0, "experiment", experiment.name)
                experiment_rows.append(runs)
        if experiment_rows:
            all_runs = pd.concat(experiment_rows, ignore_index=True)
            preferred = [c for c in ["experiment", "tags.mlflow.runName", "status", "start_time", "metrics.rmse", "metrics.mae", "metrics.r2"] if c in all_runs.columns]
            st.dataframe(all_runs[preferred], use_container_width=True, hide_index=True)
        else:
            st.info("No MLflow runs were found in the configured tracking store.")
    except Exception as exc:
        st.info(f"MLflow run details are not available: {exc}")


def show_drift_and_monitoring(reference):
    st.subheader("Data drift and prediction monitoring")
    if PREDICTION_LOG.exists():
        history = pd.read_csv(PREDICTION_LOG)
    else:
        history = pd.DataFrame()

    total_predictions = len(history)
    left, middle, right = st.columns(3)
    left.metric("Total Predictions", f"{total_predictions:,}")
    if total_predictions and "predicted_msrp" in history:
        middle.metric("Average Predicted MSRP", f"${history['predicted_msrp'].mean():,.2f}")
        right.metric("Latest Prediction", f"${history['predicted_msrp'].iloc[-1]:,.2f}")
    else:
        middle.metric("Average Predicted MSRP", "N/A")
        right.metric("Latest Prediction", "N/A")

    st.markdown("#### Feature drift check")
    st.caption("The app compares saved live-inference inputs with the training data. A p-value below 0.05 is flagged as a possible distribution shift.")
    if history.empty:
        st.info("No live predictions have been recorded yet. Make a prediction in the Live Inference tab to populate monitoring data.")
        return

    feature_columns = [c for c in reference.columns if c in history.columns and c != TARGET]
    current_features = history[feature_columns].copy()
    drift_table = calculate_drift(reference[feature_columns], current_features)
    if drift_table.empty:
        st.warning("Not enough matching feature data to calculate drift yet.")
    else:
        drift_count = int(drift_table["drift_detected"].sum())
        drift_total = len(drift_table)
        x, y = st.columns(2)
        x.metric("Features Checked", drift_total)
        y.metric("Features With Possible Drift", drift_count)
        if drift_count:
            st.warning("Possible data drift detected. Review the affected features below.")
        else:
            st.success("No statistically significant drift was detected in the available inputs.")
        st.dataframe(drift_table.sort_values(["drift_detected", "p_value"], ascending=[False, True]), use_container_width=True, hide_index=True)
        st.bar_chart(drift_table.set_index("feature")[["p_value"]])

    st.markdown("#### Prediction history")
    st.dataframe(history.tail(100).iloc[::-1], use_container_width=True, hide_index=True)
    if "prediction_time" in history.columns and "predicted_msrp" in history.columns:
        chart = history.copy()
        chart["prediction_time"] = pd.to_datetime(chart["prediction_time"], errors="coerce")
        chart = chart.dropna(subset=["prediction_time"]).set_index("prediction_time")
        if not chart.empty:
            st.line_chart(chart["predicted_msrp"])
    csv = history.to_csv(index=False).encode("utf-8")
    st.download_button("Download prediction history CSV", csv, "predictions.csv", "text/csv")


# ------------------------------- APP -------------------------------
st.title("🚗 Car Price Prediction MLOps Dashboard")
st.caption("Live price estimation • Model lineage • Data drift and monitoring")

if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.code("python -m src.model_building\nstreamlit run app.py", language="bash")
    st.stop()

try:
    artifact = load_model_artifact()
    reference_data = load_reference_data()
except Exception as error:
    st.error(f"Unable to load the model or reference data: {error}")
    st.stop()

with st.sidebar:
    st.header("Project status")
    st.success("Model loaded")
    st.write("**Champion:**", artifact.get("model_name", "Unknown"))
    st.write("**Reference year:**", artifact.get("reference_year", "N/A"))
    st.write("**Reference rows:**", f"{len(reference_data):,}")
    st.divider()
    st.caption("Choose a tab to use the prediction app or inspect its MLOps monitoring information.")

tab_live, tab_lineage, tab_monitor = st.tabs([
    "🚘 Live Inference",
    "🧬 Model Lineage and Metrics",
    "📊 Data Drift and Monitoring",
])

with tab_live:
    show_live_inference(reference_data, artifact)

with tab_lineage:
    show_lineage_and_metrics(artifact)

with tab_monitor:
    show_drift_and_monitoring(reference_data)
