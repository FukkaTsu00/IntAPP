"""Real approval-time model boundary for late-delivery risk scores.

Loads the exported Olist approval pipeline from ``models/approval``. The rest of
the app calls only ``predict_late_risk`` and expects a 0..1 float Series aligned
to the input index. The 148 prepared columns are decoded back to the four raw
categoricals; the newer history features absent from those files are passed as
NaN so the pipeline's training-fitted imputer fills them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "approval"
IS_PLACEHOLDER = False


@lru_cache(maxsize=1)
def _load_artifact():
    contract = json.loads(
        (ARTIFACT_DIR / "input_columns.json").read_text(encoding="utf-8")
    )
    pipeline = joblib.load(ARTIFACT_DIR / "pipeline.joblib")
    return (
        pipeline,
        list(contract["all_input_columns"]),
        set(contract["categorical_columns"]),
    )


def predict_late_risk(df: pd.DataFrame) -> pd.Series:
    """Return one real approval-time risk score in [0, 1] per row."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if "order_id" not in df.columns:
        raise ValueError("df must contain an 'order_id' column")

    order_ids = df["order_id"]
    if order_ids.isna().any():
        raise ValueError("order_id contains missing values")
    order_ids = order_ids.astype(str)
    if order_ids.str.strip().eq("").any():
        raise ValueError("order_id contains blank values")

    if df.empty:
        return pd.Series([], index=df.index, dtype="float64", name="risk_score")

    # Imported lazily because app.data imports this module.
    from app.data import decode_onehot

    pipeline, columns, categorical = _load_artifact()
    frame = pd.DataFrame(index=df.index)
    for column in columns:
        if column in categorical:
            frame[column] = decode_onehot(df, f"{column}_").to_numpy()
        elif column in df.columns:
            frame[column] = pd.to_numeric(df[column], errors="coerce").to_numpy(
                dtype="float64"
            )
        else:
            frame[column] = np.nan

    scores = pipeline.predict_proba(frame)[:, 1].astype("float64")
    return pd.Series(scores, index=df.index, name="risk_score")
