
import pytest

from unittest.mock import Mock
from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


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


@pytest.fixture
def mock_prediction(monkeypatch):

    result = {
        "maintenance_required_30d": 1,
        "maintenance_probability": 0.90,
        "maintenance_probability_pct": 90.0,
        "classification_threshold": 0.32,
        "prediction_label": "Required",
        "model_name": "Logistic Regression",
        "synthetic_model": True,
        "disclaimer": "Educational synthetic model."
    }

    mock = Mock(return_value=result)

    monkeypatch.setattr(
        api,
        "predict_maintenance",
        mock
    )

    return mock


def test_successful_prediction(
    sensor_data,
    mock_prediction
):

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 200

    result = response.json()

    assert result["maintenance_required_30d"] == 1
    assert result["prediction_label"] == "Required"
    assert result["maintenance_probability"] == 0.90
    assert result["classification_threshold"] == 0.32

    mock_prediction.assert_called_once_with(
        sensor_data
    )


def test_missing_required_feature(
    sensor_data,
    mock_prediction
):

    del sensor_data["battery_voltage_v"]

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 422

    mock_prediction.assert_not_called()


@pytest.mark.parametrize(
    "feature, invalid_value",
    [
        ("vehicle_age_years", -1),
        ("odometer_km", -100),
        ("oil_pressure_kpa", -10),
        ("battery_voltage_v", -5),
        ("engine_vibration_mm_s", -1),
        ("dpf_pressure_kpa", -2),
        ("fuel_efficiency_kmpl", 0),
        ("fuel_efficiency_kmpl", -1),
        ("days_since_service", -10),
        ("recent_fault_count", -1)
    ]
)
def test_invalid_sensor_values(
    sensor_data,
    mock_prediction,
    feature,
    invalid_value
):

    sensor_data[feature] = invalid_value

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 422

    mock_prediction.assert_not_called()


def test_invalid_data_type(
    sensor_data,
    mock_prediction
):

    sensor_data["engine_temperature_c"] = "invalid"

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 422

    mock_prediction.assert_not_called()


def test_unexpected_feature(
    sensor_data,
    mock_prediction
):

    sensor_data["unknown_sensor"] = 100

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 422

    mock_prediction.assert_not_called()


def test_empty_request(mock_prediction):

    response = client.post(
        "/predict/maintenance",
        json={}
    )

    assert response.status_code == 422

    mock_prediction.assert_not_called()


def test_missing_model(
    sensor_data,
    mock_prediction
):

    mock_prediction.side_effect = FileNotFoundError(
        "Model file missing"
    )

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Maintenance model unavailable."
    )


def test_prediction_value_error(
    sensor_data,
    mock_prediction
):

    mock_prediction.side_effect = ValueError(
        "Invalid sensor readings"
    )

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 422


def test_unexpected_prediction_error(
    sensor_data,
    mock_prediction
):

    mock_prediction.side_effect = RuntimeError(
        "Internal model failure"
    )

    response = client.post(
        "/predict/maintenance",
        json=sensor_data
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Maintenance prediction failed."
    )

    assert "Internal model failure" not in response.text
