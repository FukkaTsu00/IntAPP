"""Contrat d'entrée partagé entre le modèle (binôme) et l'application (API/UI)."""

from __future__ import annotations

from typing import Any

# Les 11 variables connues à la validation de la commande, dans l'ordre du modèle.
FEATURE_COLUMNS = [
    "promised_days",
    "purchase_weekday",
    "purchase_month",
    "distance_km",
    "weight_g",
    "volume_cm3",
    "price",
    "freight_value",
    "category",
    "seller_past_orders",
    "seller_past_late_rate",
]

INTEGER_COLUMNS = (
    "purchase_weekday",
    "purchase_month",
    "seller_past_orders",
)

NUMERIC_COLUMNS = tuple(col for col in FEATURE_COLUMNS if col != "category")

# Bornes de validation (alignées avec les schémas Pydantic de l'API).
# `None` comme borne haute signifie « pas de maximum ».
BOUNDS: dict[str, tuple[float, float | None]] = {
    "promised_days": (0.0, 365.0),
    "purchase_weekday": (0.0, 6.0),
    "purchase_month": (1.0, 12.0),
    "distance_km": (0.0, 20_000.0),
    "weight_g": (0.0, 500_000.0),
    "volume_cm3": (0.0, 10_000_000.0),
    "price": (0.0, 10_000_000.0),
    "freight_value": (0.0, 1_000_000.0),
    "seller_past_orders": (0.0, None),
    "seller_past_late_rate": (0.0, 1.0),
}

MAX_CATEGORY_LENGTH = 100


def normalize_category_value(value: Any) -> str:
    """Normalise une catégorie (minuscules, espaces retirés, vide -> 'autre')."""
    if value is None:
        return "autre"
    # NaN / pd.NA
    try:
        if value != value:  # NaN
            return "autre"
    except Exception:
        pass
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "<na>"}:
        return "autre"
    return text
