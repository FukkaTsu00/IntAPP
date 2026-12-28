import io

import numpy as np
import pandas as pd
import pytest

from app import data as app_data
from app import model


def test_real_demo_uses_validation_without_outcomes():
    demo = app_data.load_demo_data()
    assert not demo.synthetic, demo.fallback_reason
    assert demo.source_label.startswith("Validation set")
    assert "validation.parquet" in demo.source_label
    assert len(demo.feature_columns) == 148
    assert len(demo.orders) == 14460
    assert demo.orders["order_id"].is_unique
    assert demo.orders["order_approved_at"].max() < pd.Timestamp("2018-06-21 09:43:03")

    columns = set(demo.orders.columns)
    assert "is_late" not in columns
    assert "order_status" not in columns
    assert not any(app_data.is_leakage_column(column) for column in columns)
    assert not any(column.startswith("review_") for column in columns)
    assert {"customer_state", "seller_state", "primary_category", "payment_type"} <= columns


def test_missing_files_fall_back_to_labelled_deterministic_synthetic_data(tmp_path):
    first = app_data.load_demo_data(tmp_path)
    second = app_data.load_demo_data(tmp_path)

    assert first.synthetic
    assert first.source_label.startswith("SYNTHETIC DEMO DATA")
    assert len(first.feature_columns) == 148
    assert len(first.orders) == 240
    assert first.orders["order_id"].is_unique
    assert not any(app_data.is_leakage_column(c) for c in first.orders.columns)
    assert set(first.feature_columns) <= set(first.orders.columns)
    pd.testing.assert_frame_equal(first.orders, second.orders)


@pytest.mark.parametrize(
    "forbidden",
    [
        "is_late",
        "order_status",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "review_score",
        "order_approved_at",
        "order_id",
    ],
)
def test_feature_schema_rejects_leakage_and_non_features(forbidden):
    features = [*app_data.FALLBACK_FEATURE_COLUMNS[:-1], forbidden]
    with pytest.raises(ValueError):
        app_data.validate_feature_schema(features)


def test_decode_onehot_handles_known_and_all_zero_rows():
    frame = pd.DataFrame(
        {
            "customer_state_SP": [1.0, 0.0, 0.0],
            "customer_state_RJ": [0.0, 1.0, 0.0],
        }
    )
    assert app_data.decode_onehot(frame, "customer_state_").tolist() == [
        "SP",
        "RJ",
        "unknown",
    ]


def test_risk_queue_filters_threshold_sorts_and_csv_has_safe_columns():
    scored = pd.DataFrame(
        {
            "order_id": ["b", "a", "c", "d", "e", "f"],
            "order_approved_at": pd.to_datetime(
                [
                    "2018-05-02",
                    "2018-05-03",
                    "2018-05-04",
                    "2018-05-10",
                    "2018-06-01",
                    "2018-05-11",
                ]
            ),
            "customer_state": ["SP", "SP", "RJ", "SP", "SP", "SP"],
            "risk_score": [0.90, 0.90, 0.80, 0.69, 0.95, 0.70],
        }
    )

    flagged, matching = app_data.build_risk_queue(
        scored, "2018-05-01", "2018-05-31", ["SP"], 0.70
    )
    assert matching == 4
    assert flagged["order_id"].tolist() == ["a", "b", "f"]
    assert flagged["risk_score"].tolist() == [0.90, 0.90, 0.70]

    csv_frame = pd.read_csv(io.BytesIO(app_data.risk_queue_csv(flagged)))
    assert csv_frame.columns.tolist() == app_data.RISK_QUEUE_COLUMNS
    assert not any(app_data.is_leakage_column(c) for c in csv_frame.columns)


def test_score_orders_never_passes_outcomes_to_model(tmp_path, monkeypatch):
    demo = app_data.load_demo_data(tmp_path)
    frame = demo.orders.copy()
    frame["is_late"] = 1
    frame["order_status"] = "delivered"
    frame["order_delivered_customer_date"] = "2018-05-20"
    frame["review_score"] = 1
    captured = {}

    def fake_predict(model_input):
        captured["columns"] = model_input.columns.tolist()
        captured["frame"] = model_input.copy()
        return pd.Series(0.5, index=model_input.index, name="risk_score")

    monkeypatch.setattr(model, "predict_late_risk", fake_predict)
    scores = app_data.score_orders(frame, demo.feature_columns)

    assert captured["columns"] == ["order_id", *demo.feature_columns]
    for column in (
        "is_late",
        "order_status",
        "order_delivered_customer_date",
        "review_score",
    ):
        assert column not in captured["columns"]
    assert scores.index.equals(frame.index)
    assert scores.eq(0.5).all()


def test_score_orders_rejects_bad_model_output(tmp_path, monkeypatch):
    demo = app_data.load_demo_data(tmp_path)
    frame = demo.orders.iloc[:3]

    bad_outputs = [
        pd.Series([1.2, 0.2, 0.3], index=frame.index),
        pd.Series([np.nan, 0.2, 0.3], index=frame.index),
        pd.Series([0.2, 0.3, 0.4], index=frame.index[::-1]),
        [0.2, 0.3, 0.4],
    ]
    for bad in bad_outputs:
        monkeypatch.setattr(model, "predict_late_risk", lambda _df, value=bad: value)
        with pytest.raises(ValueError):
            app_data.score_orders(frame, demo.feature_columns)


def test_main_feature_table_has_numeric_and_decoded_inputs_only(tmp_path):
    demo = app_data.load_demo_data(tmp_path)
    row = demo.orders.iloc[0]
    table = app_data.main_feature_table(row, demo.feature_columns)

    expected = set(app_data.NUMERIC_FEATURE_COLUMNS) | set(
        app_data.DECODED_CATEGORY_COLUMNS
    )
    assert set(table["feature"]) == expected
    assert not any(app_data.is_leakage_column(name) for name in table["feature"])
