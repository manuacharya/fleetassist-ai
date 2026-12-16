import pytest

from langgraph_app import (
    calculate_fuel_efficiency,
    get_service_record,
    get_maintenance_history,
    find_trucks_by_status,
    get_fuel_rankings
)


def test_calculate_fuel_efficiency():

    result = calculate_fuel_efficiency.invoke({
        "distance_km": 850,
        "fuel_litres": 200
    })

    assert result == pytest.approx(4.25)


def test_zero_fuel():

    with pytest.raises(ValueError):

        calculate_fuel_efficiency.invoke({
            "distance_km": 850,
            "fuel_litres": 0
        })


def test_negative_fuel():

    with pytest.raises(ValueError):

        calculate_fuel_efficiency.invoke({
            "distance_km": 850,
            "fuel_litres": -100
        })


def test_negative_distance():

    with pytest.raises(ValueError):

        calculate_fuel_efficiency.invoke({
            "distance_km": -850,
            "fuel_litres": 200
        })


def test_zero_distance():

    result = calculate_fuel_efficiency.invoke({
        "distance_km": 0,
        "fuel_litres": 200
    })

    assert result == pytest.approx(0.0)


def test_service_record_tool(test_db):

    result = get_service_record.invoke({
        "truck_id": "T-315"
    })

    assert "T-315" in result
    assert "DPF regeneration interruptions" in result
    assert "Awaiting inspection" in result


def test_maintenance_history_tool(test_db):

    result = get_maintenance_history.invoke({
        "truck_id": "T-315"
    })

    assert "DPF warning light" in result
    assert "DPF regeneration interruptions" in result


def test_find_trucks_by_status_tool(test_db):

    result = find_trucks_by_status.invoke({
        "status": "Active"
    })

    assert "T-101" in result
    assert "T-315" not in result


def test_fuel_rankings_tool(test_db):

    result = get_fuel_rankings.invoke({})

    assert "T-101" in result
    assert "T-315" in result

    assert result.index("T-101") < result.index("T-315")