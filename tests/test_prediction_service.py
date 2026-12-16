
import numpy as np
import pytest

import prediction_service


@pytest.fixture
def sensor_data():

    return {
        "vehicle_age_years": 12,
        "odometer_km": 850000,
        "engine_temperature_c": 108,
        "oil_pressure_kpa": 240,
        "coolant_temperature_c": 102,
        "battery_voltage_v": 22.5,
        "engine_vibration_mm_s": 8.2,
        "dpf_pressure_kpa": 16,
        "fuel_efficiency_kmpl": 2.8,
        "days_since_service": 300,
        "recent_fault_count": 5
    }


class MockModel:

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, input_data):

        return np.array([
            [
                1 - self.probability,
                self.probability
            ]
        ])


@pytest.fixture
def mock_model_bundle(monkeypatch, sensor_data):

    def configure_model(probability):

        bundle = {
            "model": MockModel(probability),
            "threshold": 0.32,
            "features": list(sensor_data.keys())
        }

        monkeypatch.setattr(
            prediction_service,
            "load_model",
            lambda: bundle
        )

    return configure_model


def test_high_risk_prediction(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.90)

    result = prediction_service.predict_maintenance(
        sensor_data
    )

    assert result["maintenance_required_30d"] == 1
    assert result["prediction_label"] == "Required"
    assert result["maintenance_probability"] == 0.90
    assert result["maintenance_probability_pct"] == 90.0


def test_low_risk_prediction(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.10)

    result = prediction_service.predict_maintenance(
        sensor_data
    )

    assert result["maintenance_required_30d"] == 0
    assert result["prediction_label"] == "Not Required"


def test_probability_equal_to_threshold(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.32)

    result = prediction_service.predict_maintenance(
        sensor_data
    )

    assert result["maintenance_required_30d"] == 1
    assert result["classification_threshold"] == 0.32


def test_probability_below_threshold(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.3199)

    result = prediction_service.predict_maintenance(
        sensor_data
    )

    assert result["maintenance_required_30d"] == 0


def test_missing_feature(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.90)

    del sensor_data["battery_voltage_v"]

    with pytest.raises(
        ValueError,
        match="Missing features"
    ):

        prediction_service.predict_maintenance(
            sensor_data
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_sensor_reading(
    sensor_data,
    mock_model_bundle,
    invalid_value
):

    mock_model_bundle(0.90)

    sensor_data["engine_temperature_c"] = invalid_value

    with pytest.raises(
        ValueError,
        match="finite numbers"
    ):

        prediction_service.predict_maintenance(
            sensor_data
        )


def test_prediction_disclaimer(
    sensor_data,
    mock_model_bundle
):

    mock_model_bundle(0.90)

    result = prediction_service.predict_maintenance(
        sensor_data
    )

    assert result["synthetic_model"] is True
    assert "synthetic" in result["disclaimer"].lower()


def test_missing_model_file(monkeypatch, tmp_path):

    prediction_service.load_model.cache_clear()

    monkeypatch.setattr(
        prediction_service,
        "MODEL_PATH",
        tmp_path / "missing_model.joblib"
    )

    try:

        with pytest.raises(FileNotFoundError):

            prediction_service.load_model()

    finally:

        prediction_service.load_model.cache_clear()
