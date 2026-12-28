"""Model boundary for late-delivery risk scores.

Replace the placeholder below with the real model. The rest of the app calls
only ``predict_late_risk`` and expects a 0..1 float Series aligned to the input
index. Any preprocessing must be fitted on training data and applied inside
this file (or by a pipeline/artifact loaded here).
"""

from __future__ import annotations

import hashlib

import pandas as pd

IS_PLACEHOLDER = True


def _placeholder_score(order_id: str) -> float:
    digest = hashlib.sha256(order_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def predict_late_risk(df: pd.DataFrame) -> pd.Series:
    """Return one deterministic placeholder risk score in [0, 1] per row."""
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

    scores = order_ids.map(_placeholder_score).astype("float64")
    scores.name = "risk_score"
    return scores
