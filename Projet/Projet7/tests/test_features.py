import pandas as pd
import pytest

from retard import config
from retard.data import temporal_split
from retard.features import (
    FEATURE_COLUMNS,
    add_seller_history,
    apply_category_vocab,
    build_category_vocab,
    build_features,
    haversine_km,
)


def test_temporal_split_is_chronological():
    df = pd.DataFrame(
        {
            "purchase_ts": pd.date_range("2020-01-01", periods=10, freq="D"),
            "order_id": [f"o{i}" for i in range(10)],
        }
    )
    train, test = temporal_split(df, 0.8)
    assert len(train) == 8
    assert len(test) == 2
    assert train["purchase_ts"].max() < test["purchase_ts"].min()


def test_seller_history_uses_only_outcomes_already_known():
    df = pd.DataFrame(
        {
            "seller_id": ["s1"] * 5,
            "purchase_ts": pd.to_datetime(
                [
                    "2020-01-01 10:00",
                    "2020-01-02 08:00",
                    "2020-01-02 10:00",
                    "2020-01-03 10:00",
                    "2020-01-06 10:00",
                ]
            ),
            "retard": [0, 1, 0, 1, 0],
            "outcome_available_ts": pd.to_datetime(
                [
                    "2020-01-01 12:00",
                    "2020-01-05 12:00",
                    "2020-01-02 12:00",
                    "2020-01-10 12:00",
                    "2020-01-10 12:00",
                ]
            ),
        }
    )
    out = add_seller_history(df)
    assert out["seller_past_orders"].tolist() == [0, 1, 2, 3, 4]
    # La commande 1 (achetée le 2 à 08h) est livrée le 5 : son retard, bien
    # que connu dans le dataset, n'est pas encore observable le 2 à 10h ni le 3.
    expected_rate = [0.0, 0.0, 0.0, 0.0, 1 / 3]
    assert out["seller_past_late_rate"].tolist() == pytest.approx(expected_rate)


def test_seller_history_counts_late_known_day_after_estimate():
    df = pd.DataFrame(
        {
            "seller_id": ["s1", "s1"],
            "purchase_ts": pd.to_datetime(
                ["2020-01-01 10:00", "2020-01-06 12:00"]
            ),
            "retard": [1, 0],
            # Issue du retard connue le 6 à 00h (lendemain de la date estimée
            # du 5), bien avant la livraison réelle du 20.
            "outcome_available_ts": pd.to_datetime(
                ["2020-01-06 00:00", "2020-01-20 10:00"]
            ),
        }
    )
    out = add_seller_history(df)
    assert out["seller_past_orders"].tolist() == [0, 1]
    assert out["seller_past_late_rate"].tolist() == pytest.approx([0.0, 1.0])


def test_seller_history_requires_outcome_timestamp():
    df = pd.DataFrame(
        {
            "seller_id": ["s1"],
            "purchase_ts": pd.to_datetime(["2020-01-01"]),
            "retard": [1],
        }
    )
    with pytest.raises(ValueError, match="outcome_available_ts"):
        add_seller_history(df)


def test_haversine_distance():
    assert float(haversine_km(0, 0, 0, 0)) == 0.0
    one_degree = float(haversine_km(0, 0, 1, 0))
    assert abs(one_degree - 111.19) < 0.5


def _tiny_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "seller_id": ["s1", "s1"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2020-01-01 10:00", "2020-01-02 09:00"]
            ),
            "order_estimated_delivery_date": pd.to_datetime(
                ["2020-01-10", "2020-01-09"]
            ),
            "retard": [0, 1],
            "outcome_available_ts": pd.to_datetime(
                ["2020-01-02 10:00", "2020-01-10 10:00"]
            ),
            "customer_zip_code_prefix": [1001, 1002],
            "customer_state": ["SP", "SP"],
            "seller_zip_code_prefix": [1001, 1001],
            "seller_state": ["SP", "SP"],
            "weight_g": [500.0, 600.0],
            "volume_cm3": [1000.0, 2000.0],
            "price": [50.0, 60.0],
            "freight_value": [10.0, 20.0],
            "category": ["toys", "Electronics"],
        }
    )


def _tiny_centroids():
    zip_centroids = pd.DataFrame(
        {"lat": [-23.5, -23.6], "lng": [-46.6, -46.7]},
        index=pd.Index([1001, 1002], name="zip"),
    )
    state_centroids = pd.DataFrame(
        {"lat": [-23.5], "lng": [-46.6]},
        index=pd.Index(["SP"], name="geolocation_state"),
    )
    return zip_centroids, state_centroids


def test_build_features_contract_and_no_leakage():
    out = build_features(_tiny_dataset(), geo_centroids=_tiny_centroids())
    assert list(out.columns) == [
        "order_id",
        "purchase_ts",
        "seller_id",
        "retard",
        *FEATURE_COLUMNS,
    ]
    for forbidden in config.LEAKAGE_COLUMNS:
        assert forbidden not in out.columns
    assert out["promised_days"].tolist() == [9.0, 7.0]
    assert out["purchase_weekday"].tolist() == [2, 3]
    assert out["purchase_month"].tolist() == [1, 1]
    assert out["distance_km"].iloc[0] == 0.0
    assert out["distance_km"].iloc[1] > 10.0
    assert out["seller_past_orders"].tolist() == [0, 1]
    assert out["seller_past_late_rate"].tolist() == [0.0, 0.0]


def test_category_vocab_maps_rare_to_autre():
    categories = pd.Series(["toys", "toys", "books", "rare", None])
    vocab = build_category_vocab(categories, top_n=2)
    assert vocab == ["toys", "books"]
    mapped = apply_category_vocab(categories, vocab)
    assert mapped.tolist() == ["toys", "toys", "books", "autre", "autre"]


def test_temporal_split_rejects_invalid_fraction():
    df = pd.DataFrame({"purchase_ts": pd.date_range("2020-01-01", periods=4)})
    with pytest.raises(ValueError):
        temporal_split(df, train_fraction=0.0)
