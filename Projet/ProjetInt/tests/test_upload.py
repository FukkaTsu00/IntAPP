import io

import pandas as pd
import pytest

from app import data as app_data
from app import model
from app.data import MissingColumnsError
from app.upload import UploadError, score_uploaded_table


@pytest.fixture
def prepared_upload(tmp_path):
    demo = app_data.load_demo_data(tmp_path)
    frame = demo.items[["order_id", *demo.feature_columns]].iloc[:12].copy()
    return frame, demo.feature_columns, demo.numeric_columns


def _to_csv(frame):
    return io.BytesIO(frame.to_csv(index=False).encode("utf-8"))


def _to_parquet(frame):
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    buffer.seek(0)
    return buffer


def test_csv_and_parquet_uploads_return_order_id_and_averaged_score(
    prepared_upload,
):
    frame, features, numeric = prepared_upload
    expected = app_data.score_orders(frame, features)

    for buffer, name in (
        (_to_csv(frame), "orders.csv"),
        (_to_parquet(frame), "orders.parquet"),
    ):
        result = score_uploaded_table(buffer, name, features, numeric)
        assert result.columns.tolist() == ["order_id", "risk_score"]
        assert len(result) == frame["order_id"].nunique()
        assert result["risk_score"].is_monotonic_decreasing
        assert result["risk_score"].between(0, 1).all()
        assert set(result["order_id"]) == set(expected["order_id"])
        expected_scores = expected.set_index("order_id")["risk_score"]
        for row in result.itertuples(index=False):
            assert row.risk_score == pytest.approx(
                expected_scores.loc[str(row.order_id)]
            )


def test_upload_accepts_dataco_order_id_column(prepared_upload):
    frame, features, numeric = prepared_upload
    renamed = frame.rename(columns={"order_id": "Order Id"})

    result = score_uploaded_table(
        _to_csv(renamed), "orders.csv", features, numeric
    )
    assert set(result["order_id"]) == set(frame["order_id"])


def test_upload_averages_multiple_items_per_order(monkeypatch):
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", "B"],
            "n_items": [2, 2, 1],
        }
    )
    monkeypatch.setattr(
        model,
        "predict_item_probabilities",
        lambda df: pd.Series([0.2, 0.6, 0.9], index=df.index),
    )

    result = score_uploaded_table(
        _to_csv(frame), "orders.csv", ["n_items"], ["n_items"]
    )
    assert result["order_id"].tolist() == ["B", "A"]
    assert result["risk_score"].tolist() == pytest.approx([0.9, 0.4])


def test_upload_reports_all_missing_columns(prepared_upload):
    frame, features, numeric = prepared_upload
    missing = ["Customer State", "n_items", "order_id"]
    reduced = frame.drop(columns=missing)

    with pytest.raises(MissingColumnsError) as excinfo:
        score_uploaded_table(_to_csv(reduced), "orders.csv", features, numeric)

    expected = [column for column in ["order_id", *features] if column in missing]
    assert excinfo.value.missing == expected
    assert "Missing required columns (3)" in str(excinfo.value)
    for column in missing:
        assert column in str(excinfo.value)


def test_upload_extra_outcome_columns_are_not_passed_to_model(
    prepared_upload, monkeypatch
):
    frame, features, numeric = prepared_upload
    frame = frame.copy()
    frame["is_late"] = 1
    frame["Delivery Status"] = "Late delivery"
    frame["Late_delivery_risk"] = 1
    captured = {}

    def fake_predict(model_input):
        captured["columns"] = model_input.columns.tolist()
        return pd.Series(0.4, index=model_input.index, name="risk_score")

    monkeypatch.setattr(model, "predict_item_probabilities", fake_predict)
    result = score_uploaded_table(_to_csv(frame), "orders.csv", features, numeric)

    assert captured["columns"] == features
    assert result.columns.tolist() == ["order_id", "risk_score"]
    assert not any(app_data.is_leakage_column(c) for c in result.columns)


def test_upload_rejects_empty_unsupported_and_bad_order_ids(prepared_upload):
    frame, features, numeric = prepared_upload

    with pytest.raises(UploadError, match="Unsupported file type"):
        score_uploaded_table(io.BytesIO(b"data"), "orders.xlsx", features, numeric)

    with pytest.raises(UploadError, match="empty"):
        score_uploaded_table(io.BytesIO(b""), "orders.csv", features, numeric)

    with pytest.raises(UploadError, match="no rows"):
        score_uploaded_table(
            io.BytesIO(frame.iloc[0:0].to_csv(index=False).encode()),
            "orders.csv",
            features,
            numeric,
        )

    blank_id = frame.copy()
    blank_id.loc[blank_id.index[0], "order_id"] = " "
    with pytest.raises(UploadError, match="order_id"):
        score_uploaded_table(_to_csv(blank_id), "orders.csv", features, numeric)


def test_upload_rejects_invalid_numeric_and_categorical_values(prepared_upload):
    frame, features, numeric = prepared_upload
    bad = frame.copy()
    bad["n_items"] = bad["n_items"].astype(object)
    bad.loc[bad.index[0], "n_items"] = "not-a-number"
    bad.loc[bad.index[1], "Order Item Total"] = None

    with pytest.raises(UploadError) as excinfo:
        score_uploaded_table(_to_csv(bad), "orders.csv", features, numeric)

    message = str(excinfo.value)
    assert "finite numeric" in message
    assert "n_items" in message
    assert "Order Item Total" in message

    bad_category = frame.copy()
    bad_category.loc[bad_category.index[0], "Customer State"] = " "
    with pytest.raises(UploadError, match="Customer State"):
        score_uploaded_table(
            _to_csv(bad_category), "orders.csv", features, numeric
        )
