import io

import numpy as np
import pandas as pd
import pytest

from app import data as app_data
from app import model


def test_real_demo_uses_dataco_validation_without_outcomes():
    demo = app_data.load_demo_data()
    assert not demo.synthetic, demo.fallback_reason
    assert demo.source_label.startswith("Validation set")
    assert "val.parquet" in demo.source_label
    assert len(demo.feature_columns) == 21
    assert demo.items["order_id"].nunique() == 9435
    assert len(demo.items) == 28211
    assert demo.items["order_date"].max() < pd.Timestamp("2017-09-06")
    assert demo.threshold == pytest.approx(0.45)

    columns = set(demo.items.columns)
    assert "is_late" not in columns
    assert "Late_delivery_risk" not in columns
    assert not any(app_data.is_leakage_column(column) for column in columns)
    assert {"order_id", "order_date", "Shipping Mode", "Customer State"} <= columns


def test_missing_files_fall_back_to_labelled_deterministic_synthetic_data(tmp_path):
    first = app_data.load_demo_data(tmp_path)
    second = app_data.load_demo_data(tmp_path)

    assert first.synthetic
    assert first.source_label.startswith("SYNTHETIC DEMO DATA")
    assert len(first.feature_columns) == 21
    assert first.items["order_id"].nunique() == 240
    assert not any(app_data.is_leakage_column(c) for c in first.items.columns)
    assert set(first.feature_columns) <= set(first.items.columns)
    pd.testing.assert_frame_equal(first.items, second.items)


@pytest.mark.parametrize(
    "forbidden",
    [
        "is_late",
        "Late_delivery_risk",
        "Delivery Status",
        "Days for shipping (real)",
        "review_score",
        "order_id",
        "order_date",
    ],
)
def test_feature_schema_rejects_leakage_and_non_features(forbidden):
    features = [*model.get_artifact().features[:-1], forbidden]
    with pytest.raises(ValueError):
        app_data.validate_feature_schema(features)


def test_risk_queue_filters_threshold_sorts_and_csv_has_safe_columns():
    scored = pd.DataFrame(
        {
            "order_id": ["b", "a", "c", "d", "e", "f"],
            "order_date": pd.to_datetime(
                [
                    "2017-05-02",
                    "2017-05-03",
                    "2017-05-04",
                    "2017-05-10",
                    "2017-06-01",
                    "2017-05-11",
                ]
            ),
            "customer_state": ["CA", "CA", "TX", "CA", "CA", "CA"],
            "risk_score": [0.90, 0.90, 0.80, 0.69, 0.95, 0.70],
        }
    )

    flagged, matching = app_data.build_risk_queue(
        scored, "2017-05-01", "2017-05-31", ["CA"], 0.70
    )
    assert matching == 4
    assert flagged["order_id"].tolist() == ["a", "b", "f"]
    assert flagged["risk_score"].tolist() == [0.90, 0.90, 0.70]

    csv_frame = pd.read_csv(io.BytesIO(app_data.risk_queue_csv(flagged)))
    assert csv_frame.columns.tolist() == app_data.RISK_QUEUE_COLUMNS
    assert not any(app_data.is_leakage_column(c) for c in csv_frame.columns)


def test_score_items_never_passes_outcomes_to_model(tmp_path, monkeypatch):
    demo = app_data.load_demo_data(tmp_path)
    frame = demo.items.copy()
    frame["is_late"] = 1
    frame["Delivery Status"] = "Late delivery"
    frame["Late_delivery_risk"] = 1
    captured = {}

    def fake_predict(model_input):
        captured["columns"] = model_input.columns.tolist()
        captured["frame"] = model_input.copy()
        return pd.Series(0.5, index=model_input.index, name="risk_score")

    monkeypatch.setattr(model, "predict_item_probabilities", fake_predict)
    scores = app_data.score_items(frame, demo.feature_columns)

    assert captured["columns"] == demo.feature_columns
    for column in ("is_late", "Delivery Status", "Late_delivery_risk"):
        assert column not in captured["columns"]
    assert scores.index.equals(frame.index)
    assert scores.eq(0.5).all()


def test_score_orders_averages_item_probabilities_per_order(monkeypatch):
    frame = pd.DataFrame(
        {"order_id": ["A", "A", "B"], "feature_a": [1.0, 2.0, 3.0]}
    )
    monkeypatch.setattr(
        model,
        "predict_item_probabilities",
        lambda df: pd.Series([0.2, 0.6, 0.9], index=df.index),
    )

    result = app_data.score_orders(frame, ["feature_a"])

    assert result["order_id"].tolist() == ["A", "B"]
    assert result["risk_score"].tolist() == pytest.approx([0.4, 0.9])


def test_score_items_rejects_bad_model_output(tmp_path, monkeypatch):
    demo = app_data.load_demo_data(tmp_path)
    frame = demo.items.iloc[:3]

    bad_outputs = [
        pd.Series([1.2, 0.2, 0.3], index=frame.index),
        pd.Series([np.nan, 0.2, 0.3], index=frame.index),
        pd.Series([0.2, 0.3, 0.4], index=frame.index[::-1]),
        [0.2, 0.3, 0.4],
    ]
    for bad in bad_outputs:
        monkeypatch.setattr(model, "predict_item_probabilities", lambda _df, value=bad: value)
        with pytest.raises(ValueError):
            app_data.score_items(frame, demo.feature_columns)


def test_main_feature_table_has_model_inputs_only(tmp_path):
    demo = app_data.load_demo_data(tmp_path)
    row = demo.items.iloc[0]
    table = app_data.main_feature_table(row, demo.feature_columns)

    assert set(table["feature"]) == set(demo.feature_columns)
    assert not any(app_data.is_leakage_column(name) for name in table["feature"])


def test_order_detail_features_prefixes_multi_item_rows(tmp_path):
    demo = app_data.load_demo_data(tmp_path)
    order_item_rows = pd.concat(
        [demo.items.iloc[[0]], demo.items.iloc[[1]]], ignore_index=True
    )
    order_item_rows["order_id"] = "MULTI"
    column = demo.feature_columns[0]
    table = app_data.order_detail_features(order_item_rows, [column])

    assert table["feature"].tolist() == [
        f"Item 1 - {column}",
        f"Item 2 - {column}",
    ]
