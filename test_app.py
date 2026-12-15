
from fastapi.testclient import TestClient
from app import app

import pytest


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


# Test 1: Health endpoint
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


# Test 2: Prediction endpoint
def test_predict(client):
    response = client.post(
        "/predict",
        json={"text": "I was charged twice"}
    )

    assert response.status_code == 200

    result = response.json()

    assert "category" in result
    assert "priority" in result
    assert "confidence" in result


# Test 3: Empty text validation
def test_empty_text(client):
    response = client.post(
        "/predict",
        json={"text": ""}
    )

    assert response.status_code == 422


# Test 4: Missing text validation
def test_missing_text(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


# Test 5: Batch prediction
def test_batch_prediction(client):
    response = client.post(
        "/predict-batch",
        json={
            "tickets": [
                {"text": "I was charged twice"},
                {"text": "My application keeps crashing"}
            ]
        }
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


# Test 6: Empty batch validation
def test_empty_batch(client):
    response = client.post(
        "/predict-batch",
        json={"tickets": []}
    )

    assert response.status_code == 422
