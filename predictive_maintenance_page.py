
from pathlib import Path
import json

import streamlit as st
import requests
import plotly.graph_objects as go

from api_client import post_data


BASE_DIR = Path(__file__).resolve().parent

METADATA_PATH = (
    BASE_DIR
    / "ml"
    / "models"
    / "model_metadata.json"
)


def display_model_metrics():

    if not METADATA_PATH.exists():
        st.info("Model evaluation metadata unavailable.")
        return

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    metrics = metadata["test_metrics"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Test Recall",
        f"{metrics['recall']:.2%}"
    )

    col3.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.2%}"
    )

    col4.metric(
        "F1-score",
        f"{metrics['f1_score']:.2%}"
    )


def display_prediction(result):

    probability = result["maintenance_probability_pct"]

    threshold = (
        result["classification_threshold"] * 100
    )

    required = (
        result["maintenance_required_30d"] == 1
    )

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Maintenance Probability",
        f"{probability:.2f}%"
    )

    col2.metric(
        "Classification",
        result["prediction_label"]
    )

    col3.metric(
        "Decision Threshold",
        f"{threshold:.0f}%"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={
                "text": "Predicted Maintenance Probability"
            },
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {
                    "color": (
                        "#EF4444"
                        if required
                        else "#22C55E"
                    )
                },
                "steps": [
                    {
                        "range": [0, threshold],
                        "color": "#164E3B"
                    },
                    {
                        "range": [threshold, 100],
                        "color": "#552525"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "#FBBF24",
                        "width": 4
                    },
                    "thickness": 0.8,
                    "value": threshold
                }
            }
        )
    )

    fig.update_layout(
        height=320,
        margin=dict(
            l=30, r=30, t=60, b=20
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if required:

        st.warning(
            "The model predicts a maintenance-positive "
            "classification within 30 days."
        )

    else:

        st.info(
            "The model predicts a maintenance-negative "
            "classification. This does not establish "
            "that the vehicle is safe to operate."
        )

    st.caption(
        f"Model: {result['model_name']}"
    )

    st.warning(result["disclaimer"])


def show_predictive_maintenance():

    st.title("Predictive Maintenance")

    st.markdown(
        "Estimate maintenance requirements within "
        "the next 30 days using a trained "
        "machine learning model."
    )

    st.info(
        "Educational demonstration using synthetic "
        "training data and fictional sensor readings."
    )

    st.subheader("Model Performance")

    display_model_metrics()

    st.caption(
        "Metrics calculated on 1,500 held-out "
        "synthetic test observations."
    )

    st.divider()

    st.subheader("Vehicle and Sensor Readings")

    with st.form("maintenance_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            vehicle_age_years = st.number_input(
                "Vehicle Age (years)",
                min_value=0,
                value=12,
                step=1
            )

            odometer_km = st.number_input(
                "Odometer (km)",
                min_value=0,
                value=850000,
                step=1000
            )

            engine_temperature_c = st.number_input(
                "Engine Temperature (°C)",
                value=108.0,
                step=1.0
            )

            oil_pressure_kpa = st.number_input(
                "Oil Pressure (kPa)",
                min_value=0.0,
                value=240.0
            )

            coolant_temperature_c = st.number_input(
                "Coolant Temperature (°C)",
                value=102.0
            )

            battery_voltage_v = st.number_input(
                "Battery Voltage (V)",
                min_value=0.0,
                value=22.5,
                step=0.1
            )

        with col2:

            engine_vibration_mm_s = st.number_input(
                "Engine Vibration (mm/s)",
                min_value=0.0,
                value=8.2,
                step=0.1
            )

            dpf_pressure_kpa = st.number_input(
                "DPF Pressure (kPa)",
                min_value=0.0,
                value=16.0,
                step=0.1
            )

            fuel_efficiency_kmpl = st.number_input(
                "Fuel Efficiency (km/L)",
                min_value=0.01,
                value=2.8,
                step=0.1
            )

            days_since_service = st.number_input(
                "Days Since Last Service",
                min_value=0,
                value=300,
                step=1
            )

            recent_fault_count = st.number_input(
                "Recent Fault Count",
                min_value=0,
                value=5,
                step=1
            )

        submitted = st.form_submit_button(
            "Predict Maintenance",
            type="primary",
            use_container_width=True
        )

    if submitted:

        sensor_data = {
            "vehicle_age_years": vehicle_age_years,
            "odometer_km": odometer_km,
            "engine_temperature_c": engine_temperature_c,
            "oil_pressure_kpa": oil_pressure_kpa,
            "coolant_temperature_c": coolant_temperature_c,
            "battery_voltage_v": battery_voltage_v,
            "engine_vibration_mm_s": engine_vibration_mm_s,
            "dpf_pressure_kpa": dpf_pressure_kpa,
            "fuel_efficiency_kmpl": fuel_efficiency_kmpl,
            "days_since_service": days_since_service,
            "recent_fault_count": recent_fault_count
        }

        st.session_state.pop(
            "maintenance_prediction_result",
            None
        )

        try:

            with st.spinner("Running prediction..."):

                result = post_data(
                    "/predict/maintenance",
                    sensor_data
                )

            st.session_state[
                "maintenance_prediction_result"
            ] = result

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Ensure the backend is running."
            )

        except requests.exceptions.Timeout:

            st.error("Prediction request timed out.")

        except requests.exceptions.HTTPError as exc:

            st.error(
                f"Prediction request failed: {exc}"
            )

        except Exception as exc:

            st.error(
                f"Prediction unavailable: {exc}"
            )

    if "maintenance_prediction_result" in st.session_state:

        st.divider()

        st.caption("Result of the last submitted readings.")

        display_prediction(
            st.session_state[
                "maintenance_prediction_result"
            ]
        )
