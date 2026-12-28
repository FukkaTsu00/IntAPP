import json
from pathlib import Path

import httpx
import pytest

from app.security import (
    ConfigurationError,
    LoginThrottle,
    UiSettings,
    hash_password,
    load_ui_settings,
    verify_credentials,
    verify_password,
)
from app.ui_services import (
    PredictionClientError,
    load_contract_schema,
    request_prediction,
)

API_KEY = "ui-test-key-" + "y" * 32


def make_ui_settings(password_hash: str = "$2b$04$" + "a" * 53) -> UiSettings:
    return UiSettings(
        api_base_url="http://api.test",
        api_key=API_KEY,
        username="reviewer",
        password_hash=password_hash,
        model_dir=Path("models/dataco"),
    )


def test_password_hash_and_credentials_roundtrip():
    password_hash = hash_password("correct horse battery staple", rounds=4)
    settings = make_ui_settings(password_hash)
    assert verify_password("correct horse battery staple", password_hash)
    assert not verify_password("wrong password", password_hash)
    assert verify_credentials(settings, "reviewer", "correct horse battery staple")
    assert not verify_credentials(settings, "reviewer", "wrong")
    assert not verify_credentials(settings, "other", "correct horse battery staple")


def test_login_throttle_locks_and_recovers():
    now = [100.0]
    throttle = LoginThrottle(
        max_failures=3, lockout_seconds=60, clock=lambda: now[0]
    )
    assert not throttle.status("ui")[0]
    for _ in range(2):
        locked, _ = throttle.record_failure("ui")
        assert not locked
    locked, retry = throttle.record_failure("ui")
    assert locked
    assert retry == pytest.approx(60)
    assert throttle.status("ui")[0]
    now[0] += 61
    assert not throttle.status("ui")[0]
    assert not throttle.record_failure("ui")[0]


def test_load_ui_settings_requires_env_and_valid_hash(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.setenv("CONTRACT_API_KEY", API_KEY)
    monkeypatch.setenv("UI_USERNAME", "reviewer")
    monkeypatch.setenv("UI_PASSWORD_HASH", "$2b$04$" + "a" * 53)
    with pytest.raises(ConfigurationError, match="API_BASE_URL"):
        load_ui_settings()

    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    monkeypatch.setenv("UI_PASSWORD_HASH", "not-a-bcrypt-hash")
    with pytest.raises(ConfigurationError, match="UI_PASSWORD_HASH"):
        load_ui_settings()

    monkeypatch.setenv("UI_PASSWORD_HASH", "$2b$04$" + "a" * 53)
    settings = load_ui_settings()
    assert settings.username == "reviewer"
    assert settings.api_base_url == "http://api.test"


def test_request_prediction_sends_auth_and_returns_result():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "late_probability": 0.62,
                "predicted_late": True,
                "threshold": 0.45,
                "model_version": "dataco-lightgbm-v1",
            },
        )

    settings = make_ui_settings()
    result = request_prediction(
        {"items": []}, settings, transport=httpx.MockTransport(handler)
    )
    assert captured == {
        "url": "http://api.test/api/predictions",
        "authorization": f"Bearer {API_KEY}",
    }
    assert result["late_probability"] == 0.62


def test_request_prediction_sanitizes_api_errors_and_network_errors():
    settings = make_ui_settings()

    def detail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "field": "items.0.quantity",
                        "message": "Input should be greater than or equal to 1",
                        "type": "greater_than_equal",
                    }
                ]
            },
        )

    with pytest.raises(PredictionClientError) as excinfo:
        request_prediction(
            {}, settings, transport=httpx.MockTransport(detail_handler)
        )
    message = str(excinfo.value)
    assert "items.0.quantity" in message
    assert "greater than or equal to 1" in message
    assert API_KEY not in message

    def unauthorized_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Invalid or missing API key."})

    with pytest.raises(PredictionClientError, match="Authentication"):
        request_prediction(
            {}, settings, transport=httpx.MockTransport(unauthorized_handler)
        )

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(PredictionClientError, match="Could not reach"):
        request_prediction(
            {}, settings, transport=httpx.MockTransport(failing_handler)
        )


def test_contract_schema_has_fixed_enums():
    schema = load_contract_schema(Path("models/dataco"))
    assert sorted(schema["fixed_enums"]) == [
        "customer_segment",
        "market",
        "payment_type",
        "shipping_mode",
    ]
    assert "Standard Class" in schema["fixed_enums"]["shipping_mode"]["values"]
    assert "Electronics" not in schema["fixed_enums"]["shipping_mode"]["values"]
    assert "Category" not in json.dumps(schema["fixed_enums"])
