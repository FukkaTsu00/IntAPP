"""Tests d'intégration de l'entraînement sur un petit jeu synthétique."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import pytest

from retard import config, train
from retard.features import FEATURE_COLUMNS
from retard.predict import Predictor


def _make_dataset(data_dir: Path, n_orders: int = 120) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2020, 1, 1, 10, 0, 0)
    orders, items, products, customers, sellers, geo = [], [], [], [], [], []

    centroids = {
        1001: (-23.5, -46.6, "SP"),
        1002: (-22.9, -43.2, "RJ"),
        1003: (-19.9, -43.9, "MG"),
    }
    for zip_code, (lat, lng, state) in centroids.items():
        geo.append(
            {
                "geolocation_zip_code_prefix": zip_code,
                "geolocation_lat": lat,
                "geolocation_lng": lng,
                "geolocation_state": state,
            }
        )

    for i in range(n_orders):
        purchase = start + timedelta(days=i)
        estimated = purchase + timedelta(days=12)
        late = i % 3 == 0
        delivered = estimated + (timedelta(days=2) if late else -timedelta(days=1))
        customer_id = f"c{i}"
        product_id = f"p{i}"
        seller_id = f"s{i % 4}"
        zip_code = 1001 + (i % 3)
        customer_state = centroids[zip_code][2]
        seller_zip = 1001 + ((i + 1) % 3)
        seller_state = centroids[seller_zip][2]

        orders.append(
            {
                "order_id": f"o{i}",
                "customer_id": customer_id,
                "order_status": "delivered",
                "order_purchase_timestamp": purchase.strftime("%Y-%m-%d %H:%M:%S"),
                "order_approved_at": (purchase + timedelta(minutes=5)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "order_delivered_carrier_date": (
                    purchase + timedelta(days=1)
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "order_delivered_customer_date": delivered.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "order_estimated_delivery_date": estimated.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )
        items.append(
            {
                "order_id": f"o{i}",
                "order_item_id": 1,
                "product_id": product_id,
                "seller_id": seller_id,
                "shipping_limit_date": (purchase + timedelta(days=2)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "price": float(20 + i % 100),
                "freight_value": float(5 + i % 15),
            }
        )
        products.append(
            {
                "product_id": product_id,
                "product_category_name": ["toys", "books", "rare_cat"][
                    i % 3
                ],
                "product_weight_g": float(200 + (i % 10) * 100),
                "product_length_cm": 20.0,
                "product_height_cm": 10.0,
                "product_width_cm": 15.0,
            }
        )
        customers.append(
            {
                "customer_id": customer_id,
                "customer_zip_code_prefix": zip_code,
                "customer_state": customer_state,
            }
        )
        sellers.append(
            {
                "seller_id": seller_id,
                "seller_zip_code_prefix": seller_zip,
                "seller_state": seller_state,
            }
        )

    pd.DataFrame(orders).to_csv(data_dir / config.ORDERS_FILE, index=False)
    pd.DataFrame(items).to_csv(data_dir / config.ITEMS_FILE, index=False)
    pd.DataFrame(products).to_csv(data_dir / config.PRODUCTS_FILE, index=False)
    pd.DataFrame(customers).to_csv(data_dir / config.CUSTOMERS_FILE, index=False)
    pd.DataFrame(sellers).drop_duplicates("seller_id").to_csv(
        data_dir / config.SELLERS_FILE, index=False
    )
    pd.DataFrame(geo).to_csv(data_dir / config.GEOLOCATION_FILE, index=False)


def test_training_pipeline_produces_valid_bundle(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    _make_dataset(data_dir)
    monkeypatch.setattr(train, "_log_to_mlflow", lambda *args, **kwargs: None)

    payload = train.run(
        data_dir=data_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        n_boot=5,
    )

    assert payload["selected_model"] in train.SELECTABLE_MODELS
    assert payload["dataset"]["orders"] == 120
    assert payload["split"]["type"] == "temporal"
    assert "acceptance" in payload
    assert isinstance(payload["acceptance"]["passed"], bool)
    assert payload["acceptance"]["criterion"].startswith(
        "daily_precision_at_10pct"
    )

    # Tous les modèles ont une évaluation de validation mature ; le test n'est
    # utilisé que pour le modèle retenu et les baselines non entraînées.
    assert set(payload["models"]) == set(train.ALL_MODELS)
    assert payload["models"]["a_always_on_time"]["test"][
        "precision_at_10pct"
    ] == 0.0
    assert "test" in payload["models"][payload["selected_model"]]
    assert "test" in payload["models"]["e_rule_promised_days"]
    for name in train.SELECTABLE_MODELS:
        assert "daily_precision_at_10pct" in payload["models"][name]["validation"]
        if name != payload["selected_model"]:
            assert "test" not in payload["models"][name]
    expected_features = (
        train.SMALL_FEATURES
        if payload["selected_model"] == "b_small_logistic"
        else FEATURE_COLUMNS
    )
    assert payload["selected_model_features"] == expected_features
    assert "purge_rule" in payload["split"]
    assert "estimée" in payload["split"]["purge_rule"]
    assert "order_estimated_delivery_date" in payload["split"]["purge_criterion"]
    assert payload["evaluation_caveats"]["test_reused"] is True

    metrics_path = results_dir / "metrics.json"
    sample_path = results_dir / "sample_orders.json"
    model_path = models_dir / "model.joblib"
    assert metrics_path.exists() and sample_path.exists() and model_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["selected_model"] == (
        payload["selected_model"]
    )

    bundle = joblib.load(model_path)
    assert bundle["model_name"] == payload["selected_model"]
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert 0.0 < bundle["top_fraction"] <= 1.0

    predictor = Predictor(bundle)
    sample_orders = json.loads(sample_path.read_text(encoding="utf-8"))
    assert len(sample_orders) == 5
    sample_probability = predictor.predict(sample_orders[0])
    assert 0.0 <= sample_probability <= 1.0
    ranked = predictor.predict_batch(sample_orders)
    assert [item["rank"] for item in ranked] == [1, 2, 3, 4, 5]
    assert sum(item["alert"] for item in ranked) == 1
