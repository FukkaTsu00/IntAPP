import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.contract import (
    ContractRequest,
    build_order_feature_frame,
    load_model_artifact,
    score_order,
)

API_KEY = "test-api-key-" + "x" * 32
AUTH_HEADERS = {"Authorization": f"Bearer {API_KEY}"}
MODEL_DIR = "models/dataco"

VALID_PAYLOAD = {
    "order_date": "2017-01-15T14:30:00",
    "shipping_mode": "Standard Class",
    "payment_type": "DEBIT",
    "market": "LATAM",
    "destination_region": "Caribbean",
    "destination_country": "Dominican Republic",
    "destination_state": "Santo Domingo",
    "destination_city": "Santo Domingo",
    "customer_segment": "Consumer",
    "customer_state": "Santo Domingo",
    "items": [
        {
            "category": "Electronics",
            "department": "Fan Shop",
            "quantity": 1,
            "total": 159.99,
            "discount_rate": 0.10,
        }
    ],
}


def make_app(monkeypatch, **env):
    monkeypatch.setenv("CONTRACT_API_KEY", API_KEY)
    monkeypatch.setenv("MODEL_DIR", MODEL_DIR)
    monkeypatch.setenv("MAX_REQUEST_BYTES", "16384")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    return create_app()


@pytest.fixture
def client(monkeypatch):
    with TestClient(make_app(monkeypatch)) as test_client:
        yield test_client


def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_request_returns_prediction_contract(client):
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=VALID_PAYLOAD)
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "late_probability",
        "predicted_late",
        "threshold",
        "model_version",
    }
    assert isinstance(body["late_probability"], float)
    assert 0.0 <= body["late_probability"] <= 1.0
    assert isinstance(body["predicted_late"], bool)
    assert body["predicted_late"] is (body["late_probability"] >= body["threshold"])
    assert body["threshold"] == pytest.approx(0.45)
    assert body["model_version"] == "dataco-lightgbm-v1"


def test_feature_derivation_and_item_probability_average():
    payload = ContractRequest.model_validate(
        {
            **VALID_PAYLOAD,
            "items": [
                {
                    "category": "Electronics",
                    "department": "Fan Shop",
                    "quantity": 1,
                    "total": 159.99,
                    "discount_rate": 0.10,
                },
                {
                    "category": "Golf Balls",
                    "department": "Golf",
                    "quantity": 2,
                    "total": 50.00,
                    "discount_rate": 0.0,
                },
            ],
        }
    )
    artifact = load_model_artifact(Path(MODEL_DIR))
    frame = build_order_feature_frame(
        payload,
        artifact.features,
        artifact.categorical_columns,
        artifact.numeric_columns,
    )
    assert list(frame.columns) == artifact.features
    assert len(frame) == 2
    assert frame["order_month"].tolist() == [1, 1]
    assert frame["order_day_of_week"].tolist() == [6, 6]  # 2017-01-15 is Sunday
    assert frame["order_hour"].tolist() == [14, 14]
    assert frame["is_weekend"].tolist() == [1, 1]
    assert frame["n_items"].tolist() == [2, 2]
    assert frame["total_quantity"].tolist() == [3, 3]
    assert frame["total_order_value"].tolist() == pytest.approx([209.99, 209.99])
    assert frame["Order Item Quantity"].tolist() == [1, 2]
    assert frame["Order Item Total"].tolist() == pytest.approx([159.99, 50.0])

    item_probabilities = artifact.pipeline.predict_proba(frame)[:, 1]
    response = score_order(payload, artifact)
    assert response.late_probability == pytest.approx(float(np.mean(item_probabilities)))
    assert response.predicted_late is (
        response.late_probability >= artifact.threshold
    )


def test_missing_field_returns_422_without_echo(client):
    payload = copy.deepcopy(VALID_PAYLOAD)
    del payload["shipping_mode"]
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 422
    errors = response.json()["detail"]
    assert isinstance(errors, list) and errors
    assert any(error["field"] == "shipping_mode" for error in errors)
    assert all(set(error) == {"field", "message", "type"} for error in errors)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update({"order_date": "not-a-date"}),
        lambda payload: payload.update({"shipping_mode": "Teleport"}),
        lambda payload: payload["items"][0].update({"quantity": "2"}),
        lambda payload: payload["items"][0].update({"quantity": 0}),
        lambda payload: payload["items"][0].update({"total": 0}),
        lambda payload: payload["items"][0].update({"discount_rate": 1.1}),
        lambda payload: payload.update({"items": []}),
    ],
)
def test_wrong_types_and_invalid_values_are_rejected(client, mutate):
    payload = copy.deepcopy(VALID_PAYLOAD)
    mutate(payload)
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 422, response.text
    assert isinstance(response.json()["detail"], list)


def test_extra_fields_are_rejected_and_not_echoed(client):
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["is_late"] = 1
    payload["secret_note"] = "DO-NOT-ECHO-THIS"
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 422
    assert "DO-NOT-ECHO-THIS" not in response.text
    errors = response.json()["detail"]
    assert all(set(error) == {"field", "message", "type"} for error in errors)
    assert any("secret_note" in error["field"] for error in errors)


def test_unseen_city_state_category_and_department_are_accepted(client):
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload.update(
        {
            "destination_region": "New Region",
            "destination_country": "New Country",
            "destination_state": "Unseen State",
            "destination_city": "Unseen City",
            "customer_state": "Unseen Customer State",
        }
    )
    payload["items"][0].update(
        {"category": "Brand New Category", "department": "Brand New Department"}
    )
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 200, response.text


def test_generous_upper_bounds_are_accepted(client):
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["items"][0].update(
        {"quantity": 1000, "total": 1_000_000, "discount_rate": 1.0}
    )
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-key"}, {"Authorization": "Basic abc"}])
def test_missing_or_wrong_credentials_rejected(client, headers):
    response = client.post("/api/predictions", headers=headers, json=VALID_PAYLOAD)
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key."}


def test_oversized_request_rejected(client):
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["destination_city"] = "x" * 20_000
    response = client.post("/api/predictions", headers=AUTH_HEADERS, json=payload)
    assert response.status_code == 413
    assert response.json() == {"detail": "Request body is too large."}


def test_rate_limit_rejects_after_limit(monkeypatch):
    app = make_app(monkeypatch, RATE_LIMIT_PER_MINUTE=2)
    with TestClient(app) as limited_client:
        for _ in range(2):
            response = limited_client.post(
                "/api/predictions", headers=AUTH_HEADERS, json=VALID_PAYLOAD
            )
            assert response.status_code == 200
        response = limited_client.post(
            "/api/predictions", headers=AUTH_HEADERS, json=VALID_PAYLOAD
        )
        assert response.status_code == 429
        assert "Retry-After" in response.headers


def test_startup_fails_without_api_key(monkeypatch):
    monkeypatch.delenv("CONTRACT_API_KEY", raising=False)
    monkeypatch.setenv("MODEL_DIR", MODEL_DIR)
    with pytest.raises(RuntimeError, match="CONTRACT_API_KEY"):
        create_app()


def test_startup_fails_with_missing_model_artifact(monkeypatch):
    monkeypatch.setenv("CONTRACT_API_KEY", API_KEY)
    monkeypatch.setenv("MODEL_DIR", "models/does-not-exist")
    with pytest.raises(RuntimeError, match="incomplete"):
        create_app()


def test_exported_artifact_metadata_matches_contract_and_notebook():
    artifact = load_model_artifact(Path(MODEL_DIR))
    features_doc = json.loads(
        (Path(MODEL_DIR) / "features.json").read_text(encoding="utf-8")
    )
    assert artifact.features == features_doc["FEATURES"]
    assert artifact.target == features_doc["TARGET"] == "is_late"
    assert artifact.threshold == pytest.approx(0.45)
    validation = artifact.metadata["validation"]
    assert abs(validation["item_roc_auc"] - 0.7834) <= 0.001
    assert validation["threshold"] == pytest.approx(0.45)
    assert 0.0 <= validation["precision"] <= 1.0
    assert 0.0 <= validation["recall"] <= 1.0
    assert 0.0 <= validation["flagged_share"] <= 1.0
