"""Validated upload scoring for prepared DataCo item feature files."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from app.data import (
    MissingColumnsError,
    score_orders,
    validate_feature_schema,
)


class UploadError(ValueError):
    """Raised when an uploaded file cannot be read or validated."""


def read_uploaded_table(file_obj, filename: str) -> pd.DataFrame:
    extension = Path(filename).suffix.lower()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    if extension == ".csv":
        try:
            df = pd.read_csv(file_obj)
        except pd.errors.EmptyDataError as exc:
            raise UploadError("Could not read CSV: the file is empty.") from exc
        except Exception as exc:
            raise UploadError(f"Could not read CSV file: {exc}") from exc
    elif extension == ".parquet":
        try:
            df = pd.read_parquet(file_obj)
        except Exception as exc:
            raise UploadError(f"Could not read Parquet file: {exc}") from exc
    else:
        raise UploadError("Unsupported file type. Upload a .csv or .parquet file.")

    if df.empty:
        raise UploadError("The uploaded file contains no rows.")
    if "order_id" not in df.columns and "Order Id" in df.columns:
        df = df.rename(columns={"Order Id": "order_id"})
    return df


def validate_uploaded_features(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    numeric_columns: Sequence[str],
) -> None:
    validate_feature_schema(feature_columns)
    numeric = list(numeric_columns)
    required = ["order_id", *feature_columns]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise MissingColumnsError(missing)

    order_ids = df["order_id"]
    if order_ids.isna().any() or order_ids.astype(str).str.strip().eq("").any():
        raise UploadError("Column 'order_id' contains missing or blank values.")

    invalid_numeric: list[str] = []
    for column in numeric:
        try:
            values = pd.to_numeric(df[column], errors="coerce").astype("float64")
        except (TypeError, ValueError):
            invalid_numeric.append(column)
            continue
        if not np.isfinite(values.to_numpy()).all():
            invalid_numeric.append(column)
    if invalid_numeric:
        shown = ", ".join(invalid_numeric[:10])
        if len(invalid_numeric) > 10:
            shown += f" (+{len(invalid_numeric) - 10} more)"
        raise UploadError(
            "Feature columns must contain finite numeric values; check: " + shown
        )

    invalid_categorical: list[str] = []
    for column in feature_columns:
        if column in numeric:
            continue
        values = df[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            invalid_categorical.append(column)
    if invalid_categorical:
        shown = ", ".join(invalid_categorical[:10])
        if len(invalid_categorical) > 10:
            shown += f" (+{len(invalid_categorical) - 10} more)"
        raise UploadError(
            "Categorical feature columns must contain non-empty values; check: "
            + shown
        )


def score_uploaded_table(
    file_obj,
    filename: str,
    feature_columns: Sequence[str],
    numeric_columns: Sequence[str],
) -> pd.DataFrame:
    raw = read_uploaded_table(file_obj, filename)
    validate_uploaded_features(raw, feature_columns, numeric_columns)
    result = score_orders(raw, feature_columns)
    return (
        result.loc[:, ["order_id", "risk_score"]]
        .sort_values("risk_score", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
