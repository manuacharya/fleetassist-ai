
import json

import pytest

from unittest.mock import Mock
from pydantic import ValidationError

import langgraph_app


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
        langgraph_app,
        "predict_maintenance",
        mock
    )

    return mock


def test_successful_tool_invocation(
    sensor_data,
    mock_prediction
):

    result = (
        langgraph_app
        .predict_truck_maintenance
        .invoke(sensor_data)
    )

    result = json.loads(result)

    assert result["maintenance_required_30d"] == 1
    assert result["prediction_label"] == "Required"
    assert result["maintenance_probability"] == 0.90

    mock_prediction.assert_called_once_with(
        sensor_data
    )


def test_low_risk_tool_prediction(
    sensor_data,
    mock_prediction
):

    mock_prediction.return_value.update({
        "maintenance_required_30d": 0,
        "maintenance_probability": 0.10,
        "maintenance_probability_pct": 10.0,
        "prediction_label": "Not Required"
    })

    result = (
        langgraph_app
        .predict_truck_maintenance
        .invoke(sensor_data)
    )

    result = json.loads(result)

    assert result["maintenance_required_30d"] == 0
    assert result["prediction_label"] == "Not Required"


def test_missing_sensor_reading(
    sensor_data,
    mock_prediction
):

    del sensor_data["battery_voltage_v"]

    with pytest.raises(ValidationError):

        langgraph_app.predict_truck_maintenance.invoke(
            sensor_data
        )

    mock_prediction.assert_not_called()


@pytest.mark.parametrize(
    "feature, invalid_value",
    [
        ("vehicle_age_years", -1),
        ("odometer_km", -100),
        ("fuel_efficiency_kmpl", 0),
        ("days_since_service", -10),
        ("recent_fault_count", -1)
    ]
)
def test_invalid_sensor_readings(
    sensor_data,
    mock_prediction,
    feature,
    invalid_value
):

    sensor_data[feature] = invalid_value

    with pytest.raises(ValidationError):

        langgraph_app.predict_truck_maintenance.invoke(
            sensor_data
        )

    mock_prediction.assert_not_called()


def test_tool_prediction_disclaimer(
    sensor_data,
    mock_prediction
):

    result = (
        langgraph_app
        .predict_truck_maintenance
        .invoke(sensor_data)
    )

    result = json.loads(result)

    assert result["synthetic_model"] is True
    assert "synthetic" in result["disclaimer"].lower()


def test_prediction_tool_registered():

    tool_names = [
        tool.name
        for tool in langgraph_app.tools
    ]

    assert "predict_truck_maintenance" in tool_names

    assert (
        "predict_truck_maintenance"
        in langgraph_app.tool_map
    )


def test_prediction_tool_schema(sensor_data):

    schema = (
        langgraph_app
        .predict_truck_maintenance
        .args_schema
        .model_json_schema()
    )

    assert set(schema["required"]) == set(
        sensor_data.keys()
    )


def test_prediction_service_failure(
    sensor_data,
    mock_prediction
):

    mock_prediction.side_effect = FileNotFoundError(
        "Maintenance model unavailable"
    )

    with pytest.raises(FileNotFoundError):

        langgraph_app.predict_truck_maintenance.invoke(
            sensor_data
        )
