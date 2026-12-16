import pytest

from database import (
    get_latest_service,
    get_service_history,
    get_trucks_by_status,
    get_fleet_fuel_efficiency,
    get_fleet_summary
)


def test_latest_service(test_db):

    result = get_latest_service("T-315")

    assert result["truck_id"] == "T-315"
    assert result["service_date"] == "2026-12-05"
    assert result["status"] == "Awaiting inspection"


def test_unknown_truck(test_db):

    result = get_latest_service("T-999")

    assert result is None


def test_service_history(test_db):

    result = get_service_history("T-315")

    assert len(result) == 2
    assert result[0]["service_date"] == "2026-12-05"
    assert result[1]["service_date"] == "2026-10-15"


def test_empty_service_history(test_db):

    result = get_service_history("T-999")

    assert result == []


def test_trucks_by_status(test_db):

    result = get_trucks_by_status("Active")

    assert len(result) == 1
    assert result[0]["truck_id"] == "T-101"


def test_status_case_insensitive(test_db):

    result = get_trucks_by_status("active")

    assert len(result) == 1
    assert result[0]["truck_id"] == "T-101"


def test_fuel_efficiency_rankings(test_db):

    result = get_fleet_fuel_efficiency()

    assert len(result) == 2

    assert result[0]["truck_id"] == "T-101"
    assert result[0]["efficiency_kmpl"] == pytest.approx(4.0)

    assert result[1]["truck_id"] == "T-315"
    assert result[1]["efficiency_kmpl"] == pytest.approx(3.0)


def test_fleet_summary(test_db):

    result = get_fleet_summary()

    assert result["total_trucks"] == 2
    assert result["active_trucks"] == 1
    assert result["under_maintenance"] == 0
    assert result["awaiting_inspection"] == 1

    assert result["availability_pct"] == pytest.approx(50.0)
    assert result["total_distance_km"] == 1400
    assert result["total_fuel_litres"] == 400
    assert result["fleet_efficiency_kmpl"] == pytest.approx(3.5)