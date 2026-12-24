import math

import pytest
from fastapi.testclient import TestClient

from retard.api.main import create_app

API_KEY = "test-key"
HEADERS = {"X-API-Key": API_KEY}


class FakePredictor:
    model_name = "fake"

    def predict(self, order):
        return float(min(max(order["distance_km"] / 1000.0, 0.0), 1.0))

    def predict_batch(self, orders):
        n = len(orders)
        k = max(1, math.ceil(n * 0.1))
        ordered = sorted(
            range(n), key=lambda i: (-orders[i]["distance_km"], i)
        )
        return [
            {
                "index": int(index),
                "rank": rank,
                "probability": float(
                    min(max(orders[index]["distance_km"] / 1000.0, 0.0), 1.0)
                ),
                "alert": rank <= k,
            }
            for rank, index in enumerate(ordered, start=1)
        ]


def _order(**overrides):
    order = {
        "promised_days": 12.0,
        "purchase_weekday": 2,
        "purchase_month": 5,
        "distance_km": 50.0,
        "weight_g": 800.0,
        "volume_cm3": 3000.0,
        "price": 120.0,
        "freight_value": 25.0,
        "category": "toys",
        "seller_past_orders": 10,
        "seller_past_late_rate": 0.1,
    }
    order.update(overrides)
    return order


def _client(
    predictor=None,
    load_model=False,
    assistant=None,
    load_assistant=True,
):
    app = create_app(
        predictor=predictor if predictor is not None else FakePredictor(),
        api_key=API_KEY,
        load_model=load_model,
        assistant=assistant,
        load_assistant=load_assistant,
    )
    return TestClient(app)


def test_health_is_public():
    response = _client().get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": "fake",
    }


def test_predict_nominal():
    response = _client().post(
        "/v1/predict", json=_order(distance_km=50.0), headers=HEADERS
    )
    assert response.status_code == 200
    assert response.json()["probability"] == pytest.approx(0.05)


def test_predict_missing_key_401():
    response = _client().post("/v1/predict", json=_order())
    assert response.status_code == 401


def test_predict_wrong_key_401():
    response = _client().post(
        "/v1/predict",
        json=_order(),
        headers={"X-API-Key": "wrong"},
    )
    assert response.status_code == 401


def test_predict_invalid_payload_422():
    client = _client()
    for bad in (
        _order(purchase_month=13),
        _order(purchase_weekday=7),
        _order(distance_km=-1),
        _order(volume_cm3=-5),
        _order(seller_past_late_rate=1.5),
        _order(extra_field="not_allowed"),
    ):
        response = client.post("/v1/predict", json=bad, headers=HEADERS)
        assert response.status_code == 422


def test_unknown_route_404():
    response = _client().get("/does-not-exist")
    assert response.status_code == 404
    response = _client().get("/v1/unknown")
    assert response.status_code == 404


def test_predict_no_key_before_body_validation():
    response = _client().post("/v1/predict", json={"bad": "body"})
    assert response.status_code == 401


def test_model_missing_returns_503():
    app = create_app(predictor=None, api_key=API_KEY, load_model=False)
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    response = client.post("/v1/predict", json=_order(), headers=HEADERS)
    assert response.status_code == 503


def test_predict_batch_ranks_and_alerts():
    client = _client()
    orders = [_order(distance_km=float(10 * i)) for i in range(1, 12)]
    response = client.post(
        "/v1/predict/batch",
        json={"orders": orders},
        headers=HEADERS,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["alerts"] == 2  # ceil(10 % de 11)
    results = body["results"]
    assert len(results) == 11
    assert results[0]["rank"] == 1
    assert results[0]["index"] == 10
    assert results[0]["alert"] is True
    assert results[-1]["alert"] is False
    probabilities = [item["probability"] for item in results]
    assert probabilities == sorted(probabilities, reverse=True)


def test_predict_batch_empty_orders_422():
    response = _client().post(
        "/v1/predict/batch",
        json={"orders": []},
        headers=HEADERS,
    )
    assert response.status_code == 422


class FakeAssistant:
    def answer(self, question):
        return {
            "answer": f"Réponse sur les procédures : {question}",
            "sources": [
                {
                    "source": "docs/procedures/priorisation_alertes.md",
                    "title": "Seuil d'alerte de 10 %",
                    "excerpt": "Les 10 % les plus risquées reçoivent une alerte.",
                    "score": 0.9,
                }
            ],
            "mode": "extractive",
            "retrieval": "tfidf",
        }


def test_assistant_nominal():
    client = _client(assistant=FakeAssistant())
    response = client.post(
        "/v1/assistant",
        json={"question": "Comment prioriser les commandes ?"},
        headers=HEADERS,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Réponse sur les procédures")
    assert body["sources"][0]["source"].endswith("priorisation_alertes.md")
    assert body["mode"] == "extractive"
    assert body["retrieval"] == "tfidf"


def test_assistant_requires_api_key():
    response = _client(assistant=FakeAssistant()).post(
        "/v1/assistant",
        json={"question": "Comment prioriser les commandes ?"},
    )
    assert response.status_code == 401


def test_assistant_invalid_payload_422():
    client = _client(assistant=FakeAssistant())
    for bad in (
        {"question": ""},
        {"question": "ab"},
        {"question": "x" * 501},
        {"question": "Question valide", "extra": "no"},
    ):
        response = client.post("/v1/assistant", json=bad, headers=HEADERS)
        assert response.status_code == 422


def test_assistant_disabled_returns_503():
    client = _client(assistant=None, load_assistant=False)
    response = client.post(
        "/v1/assistant",
        json={"question": "Comment prioriser les commandes ?"},
        headers=HEADERS,
    )
    assert response.status_code == 503


def test_assistant_value_error_returns_422():
    class BadAssistant:
        def answer(self, question):
            raise ValueError("question invalide")

    client = _client(assistant=BadAssistant())
    response = client.post(
        "/v1/assistant",
        json={"question": "Comment prioriser les commandes ?"},
        headers=HEADERS,
    )
    assert response.status_code == 422
