"""Vérification de la clé d'API X-API-Key."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable

from fastapi import Header, HTTPException, status

API_KEY_ENV = "RETARD_API_KEY"


def get_expected_api_key() -> str:
    """Clé attendue : RETARD_API_KEY obligatoire, aucune valeur par défaut."""
    value = os.getenv(API_KEY_ENV)
    if not value or not value.strip():
        raise RuntimeError(
            f"{API_KEY_ENV} doit être définie (clé secrète non vide) ; "
            "aucune clé par défaut n'est acceptée."
        )
    return value


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Comparaison à temps constant, refuse les clés vides."""
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided, expected)


def make_api_key_dependency(expected_key: str) -> Callable:
    """Construit la dépendance FastAPI pour une clé donnée (utile aux tests)."""

    def verify_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if not api_key_matches(x_api_key, expected_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Clé API invalide ou manquante.",
            )

    return verify_api_key
