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


def test_get_expected_api_key_requires_env(monkeypatch):
    monkeypatch.delenv("RETARD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RETARD_API_KEY"):
        get_expected_api_key()
    monkeypatch.setenv("RETARD_API_KEY", "")
    with pytest.raises(RuntimeError, match="RETARD_API_KEY"):
        get_expected_api_key()
    monkeypatch.setenv("RETARD_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="RETARD_API_KEY"):
        get_expected_api_key()


def test_get_expected_api_key_uses_env(monkeypatch):
    monkeypatch.setenv("RETARD_API_KEY", "env-secret")
    assert get_expected_api_key() == "env-secret"


def test_env_example_leaves_api_key_empty():
    from pathlib import Path

    content = (
        Path(__file__).resolve().parents[1] / ".env.example"
    ).read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert "RETARD_API_KEY=" in lines


def test_create_app_without_key_or_env_fails(monkeypatch):
    from retard.api.main import create_app

    monkeypatch.delenv("RETARD_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RETARD_API_KEY"):
        create_app(load_model=False, load_assistant=False)


def test_dependency_accepts_and_rejects():
    dependency = make_api_key_dependency("secret")
    assert dependency(x_api_key="secret") is None
    with pytest.raises(HTTPException) as exc_info:
        dependency(x_api_key="wrong")
    assert exc_info.value.status_code == 401
    with pytest.raises(HTTPException) as exc_info:
        dependency(x_api_key=None)
    assert exc_info.value.status_code == 401
