import hashlib

import numpy as np
import pandas as pd
import pytest

from app import model
from app.data import FALLBACK_FEATURE_COLUMNS
from app.model import predict_late_risk


def _feature_frame(order_ids, index=None):
    data = {"order_id": list(order_ids)}
    for offset, column in enumerate(FALLBACK_FEATURE_COLUMNS):
        data[column] = np.zeros(len(order_ids)) + offset * 0.01
    return pd.DataFrame(data, index=index)


def _sha256_score(order_id: str) -> float:
    digest = hashlib.sha256(order_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def test_interface_preserves_index_and_returns_scores_in_range():
    frame = _feature_frame(["order-a", "order-b", "order-c"], index=[10, 20, 30])
    scores = predict_late_risk(frame)

    assert isinstance(scores, pd.Series)
    assert scores.index.equals(frame.index)
    assert len(scores) == len(frame)
    assert scores.notna().all()
    assert np.isfinite(scores.to_numpy()).all()
    assert scores.between(0, 1).all()


def test_scores_are_deterministic_and_row_order_independent():
    frame = _feature_frame(["order-a", "order-b", "order-c"])
    first = predict_late_risk(frame)
    second = predict_late_risk(frame)
    reversed_scores = predict_late_risk(frame.iloc[::-1])

    assert first.equals(second)
    assert reversed_scores.loc[2] == first.loc[2]
    assert reversed_scores.loc[0] == first.loc[0]


def test_empty_input_returns_empty_series():
    frame = _feature_frame([])
    scores = predict_late_risk(frame)

    assert isinstance(scores, pd.Series)
    assert scores.empty


def test_placeholder_is_sha256_of_order_id_not_python_hash():
    if not model.IS_PLACEHOLDER:
        pytest.skip("real model installed")
    frame = _feature_frame(["order-a", "order-b", "order-a"])
    scores = predict_late_risk(frame)

    assert scores.tolist() == [
        _sha256_score("order-a"),
        _sha256_score("order-b"),
        _sha256_score("order-a"),
    ]

    changed = _feature_frame(["order-a", "order-b", "order-a"])
    changed.loc[:, FALLBACK_FEATURE_COLUMNS] = 99.0
    assert predict_late_risk(changed).equals(scores)


@pytest.mark.parametrize(
    "bad_ids",
    [
        pd.Series([None, "order-b"], dtype="object"),
        pd.Series(["order-a", "   "], dtype="object"),
    ],
)
def test_missing_or_blank_order_id_is_rejected(bad_ids):
    frame = _feature_frame(["x", "y"])
    frame["order_id"] = bad_ids
    with pytest.raises(ValueError, match="order_id"):
        predict_late_risk(frame)


def test_missing_order_id_column_is_rejected():
    frame = _feature_frame(["order-a"]).drop(columns="order_id")
    with pytest.raises(ValueError, match="order_id"):
        predict_late_risk(frame)


def test_real_model_scores_depend_on_features_not_order_id():
    assert not model.IS_PLACEHOLDER
    first = _feature_frame(["order-a", "order-b"])
    scores = predict_late_risk(first)

    changed = first.copy()
    changed.loc[0, FALLBACK_FEATURE_COLUMNS[0]] = 1.0
    changed.loc[1, FALLBACK_FEATURE_COLUMNS[0]] = 100.0
    assert not predict_late_risk(changed).equals(scores)

    renamed = first.copy()
    renamed["order_id"] = ["order-b", "order-a"]
    assert predict_late_risk(renamed).equals(scores)
