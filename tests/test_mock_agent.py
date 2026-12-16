import pytest
from uuid import UUID, uuid4
from unittest.mock import Mock

from fastapi.testclient import TestClient
from langgraph.errors import GraphRecursionError

import api


@pytest.fixture
def client(test_db):

    return TestClient(api.app)


# 1. Successful AI response

def test_successful_chat(client, monkeypatch):

    mock_agent = Mock(
        return_value="A DPF captures particulate matter."
    )

    monkeypatch.setattr(api, "ask_agent", mock_agent)

    response = client.post(
        "/chat",
        json={"question": "What is a DPF?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "A DPF captures particulate matter."
    )

    assert data["question"] == "What is a DPF?"

    mock_agent.assert_called_once_with(
        question="What is a DPF?",
        session_id=data["session_id"]
    )


# 2. New session generation

def test_new_session(client, monkeypatch):

    monkeypatch.setattr(
        api,
        "ask_agent",
        Mock(return_value="Test response")
    )

    response = client.post(
        "/chat",
        json={"question": "Show fleet records"}
    )

    assert response.status_code == 200

    session_id = response.json()["session_id"]

    assert UUID(session_id).version == 4


# 3. Existing session preservation

def test_existing_session(client, monkeypatch):

    mock_agent = Mock(return_value="Session restored")

    monkeypatch.setattr(api, "ask_agent", mock_agent)

    session_id = str(uuid4())

    response = client.post(
        "/chat",
        json={
            "question": "What is its maintenance history?",
            "session_id": session_id
        }
    )

    assert response.status_code == 200

    assert response.json()["session_id"] == session_id

    mock_agent.assert_called_once_with(
        question="What is its maintenance history?",
        session_id=session_id
    )


# 4. Agent execution failure

def test_agent_failure(client, monkeypatch):

    mock_agent = Mock(
        side_effect=RuntimeError("Simulated API failure")
    )

    monkeypatch.setattr(api, "ask_agent", mock_agent)

    response = client.post(
        "/chat",
        json={"question": "What is a DPF?"}
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "An error occurred while processing your question."
    )


# 5. LangGraph recursion limit

def test_recursion_error(client, monkeypatch):

    mock_agent = Mock(
        side_effect=GraphRecursionError(
            "Simulated recursion limit"
        )
    )

    monkeypatch.setattr(api, "ask_agent", mock_agent)

    response = client.post(
        "/chat",
        json={"question": "Analyze fleet performance"}
    )

    assert response.status_code == 500

    assert "execution limit" in response.json()["detail"]


# 6. Independent session IDs

def test_independent_sessions(client, monkeypatch):

    monkeypatch.setattr(
        api,
        "ask_agent",
        Mock(return_value="Test response")
    )

    response1 = client.post(
        "/chat",
        json={"question": "First conversation"}
    )

    response2 = client.post(
        "/chat",
        json={"question": "Second conversation"}
    )

    assert response1.status_code == 200
    assert response2.status_code == 200

    assert (
        response1.json()["session_id"]
        != response2.json()["session_id"]
    )