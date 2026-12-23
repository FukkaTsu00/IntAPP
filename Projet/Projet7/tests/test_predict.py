from pathlib import Path

import joblib
import numpy as np
import pytest

from retard.contract import FEATURE_COLUMNS
from retard.predict import Predictor


class FakeModel:
    """Modèle minimal : probabilité = distance / 1000, bornée à 1."""

    def predict_proba(self, frame):
        distances = np.asarray(frame["distance_km"], dtype=float)
        positive = np.clip(distances / 1000.0, 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])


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
        "category": "Toys",
        "seller_past_orders": 10,
        "seller_past_late_rate": 0.1,
    }
    order.update(overrides)
    return order


def _bundle(**overrides):
    bundle = {
        "model": FakeModel(),
        "model_name": "fake-model",
        "feature_columns": list(FEATURE_COLUMNS),
        "top_fraction": 0.1,
    }
    bundle.update(overrides)
    return bundle


def test_predict_returns_probability():
    predictor = Predictor(_bundle())
    assert predictor.predict(_order(distance_km=50.0)) == pytest.approx(0.05)


def test_predict_batch_ranks_and_alerts():
    predictor = Predictor(_bundle())
    orders = [_order(distance_km=float(10 * i)) for i in range(1, 12)]
    results = predictor.predict_batch(orders)
    assert len(results) == 11
    assert results[0]["index"] == 10
    assert results[0]["rank"] == 1
    assert results[0]["alert"] is True
    assert sum(1 for item in results if item["alert"]) == 2
    assert results[0]["probability"] == pytest.approx(0.11)


def test_predict_batch_empty():
    predictor = Predictor(_bundle())
    assert predictor.predict_batch([]) == []


def test_predict_rejects_missing_field():
    predictor = Predictor(_bundle())
    order = _order()
    del order["distance_km"]
    with pytest.raises(ValueError, match="Champs manquants"):
        predictor.predict(order)


def test_predict_rejects_invalid_numeric():
    predictor = Predictor(_bundle())
    with pytest.raises(ValueError, match="numérique invalide"):
        predictor.predict(_order(distance_km="abc"))


def test_load_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path / "missing.joblib")


def test_load_roundtrip(tmp_path: Path):
    path = tmp_path / "model.joblib"
    joblib.dump(_bundle(), path)
    predictor = Predictor.load(path)
    assert predictor.model_name == "fake-model"
    assert predictor.predict(_order()) == pytest.approx(0.05)


def test_invalid_bundle():
    with pytest.raises(ValueError):
        Predictor({"model_name": "no-model"})
    with pytest.raises(ValueError):
        Predictor(_bundle(feature_columns=["distance_km"]))
    with pytest.raises(ValueError):
        Predictor(_bundle(top_fraction=0.0))
