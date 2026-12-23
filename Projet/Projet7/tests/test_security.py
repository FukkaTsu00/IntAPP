import pytest
from fastapi import HTTPException

from retard.api.security import (
    api_key_matches,
    get_expected_api_key,
    make_api_key_dependency,
)


def test_api_key_matches():
    assert api_key_matches("secret", "secret") is True
    assert api_key_matches("secret", "other") is False
    assert api_key_matches(None, "secret") is False
    assert api_key_matches("", "secret") is False
    assert api_key_matches("secret", "") is False


def test_get_expected_api_key_uses_env(monkeypatch):
    monkeypatch.setenv("RETARD_API_KEY", "env-secret")
    assert get_expected_api_key() == "env-secret"
    monkeypatch.delenv("RETARD_API_KEY", raising=False)
    assert get_expected_api_key() == "dev-secret-key"


def test_dependency_accepts_and_rejects():
    dependency = make_api_key_dependency("secret")
    assert dependency(x_api_key="secret") is None
    with pytest.raises(HTTPException) as exc_info:
        dependency(x_api_key="wrong")
    assert exc_info.value.status_code == 401
    with pytest.raises(HTTPException) as exc_info:
        dependency(x_api_key=None)
    assert exc_info.value.status_code == 401
