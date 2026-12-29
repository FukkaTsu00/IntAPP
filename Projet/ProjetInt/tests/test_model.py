import numpy as np
import pandas as pd
import pytest

from app import model
from app.data import load_demo_data


def _feature_frame(count: int = 3) -> pd.DataFrame:
    demo = load_demo_data()
    frame = demo.items.loc[:, demo.feature_columns].iloc[:count].copy()
    frame.index = [10, 20, 30][:count]
    return frame


def test_interface_preserves_index_and_returns_scores_in_range():
    frame = _feature_frame()
    scores = model.predict_item_probabilities(frame)

    assert isinstance(scores, pd.Series)
    assert scores.name == "risk_score"
    assert scores.index.equals(frame.index)
    assert len(scores) == len(frame)
    assert scores.notna().all()
    assert np.isfinite(scores.to_numpy()).all()
    assert scores.between(0, 1).all()


def test_scores_are_deterministic_and_row_order_independent():
    frame = _feature_frame().reset_index(drop=True)
    first = model.predict_item_probabilities(frame)
    second = model.predict_item_probabilities(frame)
    reversed_scores = model.predict_item_probabilities(frame.iloc[::-1])

    assert first.equals(second)
    assert reversed_scores.loc[2] == first.loc[2]
    assert reversed_scores.loc[0] == first.loc[0]


def test_empty_input_returns_empty_series():
    features = model.get_artifact().features
    frame = pd.DataFrame(columns=features)
    scores = model.predict_item_probabilities(frame)

    assert isinstance(scores, pd.Series)
    assert scores.empty


def test_missing_model_feature_is_rejected():
    artifact = model.get_artifact()
    missing = artifact.features[0]
    frame = _feature_frame().drop(columns=missing)

    with pytest.raises(ValueError, match=f"Missing model features: {missing}"):
        model.predict_item_probabilities(frame)


def test_real_model_scores_depend_on_features():
    demo = load_demo_data()
    base = demo.items.loc[:, demo.feature_columns].iloc[[0]].copy()
    assert not model.IS_PLACEHOLDER
    scores = model.predict_item_probabilities(base)

    changed = pd.concat([base, base], ignore_index=True)
    changed.loc[0, "Shipping Mode"] = "Standard Class"
    changed.loc[0, "Order Item Total"] = 5.0
    changed.loc[0, "total_order_value"] = 5.0
    changed.loc[1, "Shipping Mode"] = "Same Day"
    changed.loc[1, "Order Item Total"] = 5000.0
    changed.loc[1, "total_order_value"] = 5000.0
    changed_scores = model.predict_item_probabilities(changed)

    assert not changed_scores.equals(pd.concat([scores, scores], ignore_index=True))
