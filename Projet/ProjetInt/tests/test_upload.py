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
    frame = demo.orders[["order_id", *demo.feature_columns]].iloc[:12].copy()
    return frame, demo.feature_columns


def _to_csv(frame):
    return io.BytesIO(frame.to_csv(index=False).encode("utf-8"))


def _to_parquet(frame):
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    buffer.seek(0)
    return buffer


def test_csv_and_parquet_uploads_return_only_id_and_score(prepared_upload):
    frame, features = prepared_upload
    expected_scores = pd.Series(
        model.predict_late_risk(frame).to_numpy(), index=frame["order_id"]
    )

    for buffer, name in ((_to_csv(frame), "orders.csv"), (_to_parquet(frame), "orders.parquet")):
        result = score_uploaded_table(buffer, name, features)
        assert result.columns.tolist() == ["order_id", "risk_score"]
        assert len(result) == len(frame)
        assert result["risk_score"].is_monotonic_decreasing
        assert result["risk_score"].between(0, 1).all()
        assert set(result["order_id"]) == set(frame["order_id"])
        for row in result.itertuples(index=False):
            assert row.risk_score == pytest.approx(expected_scores.loc[row.order_id])


def test_upload_reports_all_missing_columns(prepared_upload):
    frame, features = prepared_upload
    missing = ["seller_customer_distance_km", "route_past_late_rate", "order_id"]
    reduced = frame.drop(columns=missing)

    with pytest.raises(MissingColumnsError) as excinfo:
        score_uploaded_table(_to_csv(reduced), "orders.csv", features)

    assert excinfo.value.missing == [
        "order_id",
        "seller_customer_distance_km",
        "route_past_late_rate",
    ]
    assert "Missing required columns (3)" in str(excinfo.value)
    for column in missing:
        assert column in str(excinfo.value)


def test_upload_extra_outcome_columns_are_not_passed_to_model(
    prepared_upload, monkeypatch
):
    frame, features = prepared_upload
    frame = frame.copy()
    frame["is_late"] = 1
    frame["order_status"] = "delivered"
    frame["order_delivered_customer_date"] = "2018-05-20"
    frame["review_score"] = 1
    captured = {}

    def fake_predict(model_input):
        captured["columns"] = model_input.columns.tolist()
        return pd.Series(0.4, index=model_input.index, name="risk_score")

    monkeypatch.setattr(model, "predict_late_risk", fake_predict)
    result = score_uploaded_table(_to_csv(frame), "orders.csv", features)

    assert captured["columns"] == ["order_id", *features]
    assert result.columns.tolist() == ["order_id", "risk_score"]
    assert not any(app_data.is_leakage_column(c) for c in result.columns)


def test_upload_rejects_empty_unsupported_and_bad_order_ids(prepared_upload):
    frame, features = prepared_upload

    with pytest.raises(UploadError, match="Unsupported file type"):
        score_uploaded_table(io.BytesIO(b"data"), "orders.xlsx", features)

    with pytest.raises(UploadError, match="empty"):
        score_uploaded_table(io.BytesIO(b""), "orders.csv", features)

    with pytest.raises(UploadError, match="no rows"):
        score_uploaded_table(io.BytesIO(frame.iloc[0:0].to_csv(index=False).encode()), "orders.csv", features)

    blank_id = frame.copy()
    blank_id.loc[blank_id.index[0], "order_id"] = " "
    with pytest.raises(UploadError, match="order_id"):
        score_uploaded_table(_to_csv(blank_id), "orders.csv", features)


def test_upload_rejects_non_numeric_or_missing_feature_values(prepared_upload):
    frame, features = prepared_upload
    bad = frame.copy()
    bad["n_items"] = bad["n_items"].astype(object)
    bad.loc[bad.index[0], "n_items"] = "not-a-number"
    bad.loc[bad.index[1], "total_price"] = None

    with pytest.raises(UploadError) as excinfo:
        score_uploaded_table(_to_csv(bad), "orders.csv", features)

    message = str(excinfo.value)
    assert "finite numeric" in message
    assert "n_items" in message
    assert "total_price" in message
