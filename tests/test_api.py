import pytest

from fastapi.testclient import TestClient
from api import app


@pytest.fixture
def client(test_db):

    return TestClient(app)


def test_home(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["message"] == (
        "Truck Maintenance AI Assistant API"
    )


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_fleet_summary(client):

    response = client.get("/fleet/summary")

    assert response.status_code == 200

    data = response.json()

    assert data["total_trucks"] == 2
    assert data["active_trucks"] == 1
    assert data["availability_pct"] == 50.0
    assert data["fleet_efficiency_kmpl"] == 3.5


def test_fuel_efficiency(client):

    response = client.get("/fleet/fuel-efficiency")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["truck_id"] == "T-101"
    assert data[0]["efficiency_kmpl"] == 4.0


def test_filter_trucks(client):

    response = client.get(
        "/fleet/trucks",
        params={"status": "Active"}
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["truck_id"] == "T-101"


def test_missing_status_parameter(client):

    response = client.get("/fleet/trucks")

    assert response.status_code == 422


def test_latest_service(client):

    response = client.get(
        "/fleet/trucks/T-315/latest-service"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["truck_id"] == "T-315"
    assert data["service_date"] == "2026-12-05"
    assert data["status"] == "Awaiting inspection"


def test_unknown_truck(client):

    response = client.get(
        "/fleet/trucks/T-999/latest-service"
    )

    assert response.status_code == 404


def test_maintenance_history(client):

    response = client.get(
        "/fleet/trucks/T-315/maintenance-history"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["service_date"] == "2026-12-05"


def test_empty_maintenance_history(client):

    response = client.get(
        "/fleet/trucks/T-999/maintenance-history"
    )

    assert response.status_code == 200
    assert response.json() == []


def test_empty_chat_question(client):

    response = client.post(
        "/chat",
        json={"question": ""}
    )

    assert response.status_code == 422


def test_whitespace_chat_question(client):

    response = client.post(
        "/chat",
        json={"question": "   "}
    )

    assert response.status_code == 422


def test_missing_chat_question(client):

    response = client.post(
        "/chat",
        json={}
    )

    assert response.status_code == 422


def test_invalid_session_id(client):

    response = client.post(
        "/chat",
        json={
            "question": "What is a DPF?",
            "session_id": "invalid-session"
        }
    )

    assert response.status_code == 422