"""Contract API schemas, feature derivation, and model loading."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, Sequence, get_args

import joblib
import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    field_validator,
)
from typing import Annotated

FreeText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
OrderDateText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=35)
]

ShippingMode = Literal["First Class", "Same Day", "Second Class", "Standard Class"]
PaymentType = Literal["CASH", "DEBIT", "PAYMENT", "TRANSFER"]
Market = Literal["Africa", "Europe", "LATAM", "Pacific Asia", "USCA"]
CustomerSegment = Literal["Consumer", "Corporate", "Home Office"]

API_FIXED_ENUMS: dict[str, dict[str, Any]] = {
    "shipping_mode": {"column": "Shipping Mode", "values": list(get_args(ShippingMode))},
    "payment_type": {"column": "Type", "values": list(get_args(PaymentType))},
    "market": {"column": "Market", "values": list(get_args(Market))},
    "customer_segment": {
        "column": "Customer Segment",
        "values": list(get_args(CustomerSegment)),
    },
}

REQUEST_TO_TRAINING = {
    "shipping_mode": "Shipping Mode",
    "payment_type": "Type",
    "market": "Market",
    "destination_region": "Order Region",
    "destination_country": "Order Country",
    "destination_state": "Order State",
    "destination_city": "Order City",
    "customer_segment": "Customer Segment",
    "customer_state": "Customer State",
}

ORDER_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"
ORDER_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ContractItem(ContractModel):
    category: FreeText
    department: FreeText
    quantity: StrictInt = Field(ge=1, le=1000)
    total: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    discount_rate: float = Field(ge=0, le=1, allow_inf_nan=False)


class ContractRequest(ContractModel):
    order_date: OrderDateText
    shipping_mode: ShippingMode
    payment_type: PaymentType
    market: Market
    destination_region: FreeText
    destination_country: FreeText
    destination_state: FreeText
    destination_city: FreeText
    customer_segment: CustomerSegment
    customer_state: FreeText
    items: list[ContractItem] = Field(min_length=1, max_length=100)

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        if not ORDER_DATE_PATTERN.fullmatch(value):
            raise ValueError(
                "order_date must be an ISO 8601 date-time without timezone, "
                "for example 2017-01-15T14:30:00"
            )
        try:
            datetime.strptime(value, ORDER_DATE_FORMAT)
        except ValueError as exc:
            raise ValueError("order_date is not a valid calendar date and time") from exc
        return value


class PredictionResponse(ContractModel):
    late_probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    predicted_late: bool
    threshold: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]


@dataclass(frozen=True)
class ModelArtifact:
    pipeline: Any
    metadata: dict[str, Any]
    features: list[str]
    target: str
    threshold: float
    model_version: str
    categorical_columns: list[str]
    numeric_columns: list[str]


def build_order_feature_frame(
    order: ContractRequest,
    feature_columns: Sequence[str],
    categorical_columns: Sequence[str],
    numeric_columns: Sequence[str],
) -> pd.DataFrame:
    """Turn one API contract into the item rows expected by the model."""
    feature_columns = list(feature_columns)
    categorical_columns = list(categorical_columns)
    numeric_columns = list(numeric_columns)
    if set(categorical_columns) & set(numeric_columns):
        raise RuntimeError("Model feature schema has overlapping column types.")
    if set(feature_columns) != set(categorical_columns) | set(numeric_columns):
        raise RuntimeError("Model feature schema does not cover all features.")

    parsed = datetime.strptime(order.order_date, ORDER_DATE_FORMAT)
    n_items = len(order.items)
    total_quantity = sum(item.quantity for item in order.items)
    total_order_value = float(sum(float(item.total) for item in order.items))

    base = {target: getattr(order, source) for source, target in REQUEST_TO_TRAINING.items()}
    base.update(
        {
            "order_month": parsed.month,
            "order_day_of_week": parsed.weekday(),
            "order_hour": parsed.hour,
            "is_weekend": int(parsed.weekday() >= 5),
            "n_items": n_items,
            "total_quantity": total_quantity,
            "total_order_value": total_order_value,
        }
    )

    rows = []
    for item in order.items:
        row = dict(base)
        row.update(
            {
                "Category Name": item.category,
                "Department Name": item.department,
                "Order Item Quantity": item.quantity,
                "Order Item Total": float(item.total),
                "Order Item Discount Rate": float(item.discount_rate),
            }
        )
        rows.append(row)

    frame = pd.DataFrame(rows)
    missing = [column for column in feature_columns if column not in frame.columns]
    extra = [column for column in frame.columns if column not in feature_columns]
    if missing or extra:
        raise RuntimeError(
            "Model feature schema mismatch"
            + (f"; missing: {missing}" if missing else "")
            + (f"; extra: {extra}" if extra else "")
        )
    frame = frame.loc[:, feature_columns].copy()

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise RuntimeError(f"Feature {column!r} must be numeric.")
    for column in categorical_columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            raise RuntimeError(f"Feature {column!r} must be categorical.")
    return frame


def _check_library_versions(metadata: dict[str, Any]) -> None:
    expected_versions = metadata.get("library_versions", {})
    mismatches = []
    for package, expected in expected_versions.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            mismatches.append(f"{package} is not installed")
        else:
            if installed != expected:
                mismatches.append(f"{package}: expected {expected}, installed {installed}")
    if mismatches:
        raise RuntimeError(
            "Model artifact dependency mismatch: " + "; ".join(mismatches)
        )


def load_model_artifact(model_dir: Path | str) -> ModelArtifact:
    model_dir = Path(model_dir)
    pipeline_path = model_dir / "pipeline.joblib"
    metadata_path = model_dir / "metadata.json"
    features_path = model_dir / "features.json"
    missing = [p.name for p in (pipeline_path, metadata_path, features_path) if not p.is_file()]
    if missing:
        raise RuntimeError(
            f"Model artifact is incomplete in {model_dir}; missing: {', '.join(missing)}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features_document = json.loads(features_path.read_text(encoding="utf-8"))
    required_metadata = {
        "model_version",
        "threshold",
        "target",
        "features",
        "categorical_columns",
        "numeric_columns",
        "fixed_enums",
        "library_versions",
        "validation",
    }
    missing_keys = sorted(required_metadata - set(metadata))
    if missing_keys:
        raise RuntimeError(f"Model metadata is missing keys: {', '.join(missing_keys)}")

    features = metadata["features"]
    if features != features_document.get("FEATURES"):
        raise RuntimeError("Model metadata features do not match features.json.")
    if metadata["target"] != features_document.get("TARGET"):
        raise RuntimeError("Model metadata target does not match features.json.")

    fixed_enums = metadata["fixed_enums"]
    for field, spec in API_FIXED_ENUMS.items():
        stored = fixed_enums.get(field, {})
        if stored.get("column") != spec["column"] or stored.get("values") != spec["values"]:
            raise RuntimeError(f"Model metadata fixed enum mismatch for {field}.")

    threshold = float(metadata["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("Model threshold must be within [0, 1].")

    _check_library_versions(metadata)
    pipeline = joblib.load(pipeline_path)
    if not hasattr(pipeline, "predict_proba"):
        raise RuntimeError("Loaded model does not provide predict_proba.")
    if int(getattr(pipeline, "n_features_in_", -1)) != len(features):
        raise RuntimeError("Loaded model feature count does not match features.json.")

    return ModelArtifact(
        pipeline=pipeline,
        metadata=metadata,
        features=list(features),
        target=str(metadata["target"]),
        threshold=threshold,
        model_version=str(metadata["model_version"]),
        categorical_columns=list(metadata["categorical_columns"]),
        numeric_columns=list(metadata["numeric_columns"]),
    )


def score_order(order: ContractRequest, artifact: ModelArtifact) -> PredictionResponse:
    frame = build_order_feature_frame(
        order,
        artifact.features,
        artifact.categorical_columns,
        artifact.numeric_columns,
    )
    probabilities = np.asarray(
        artifact.pipeline.predict_proba(frame)[:, 1], dtype=float
    )
    if probabilities.shape != (len(order.items),):
        raise RuntimeError("Model returned an unexpected number of probabilities.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise RuntimeError("Model returned invalid probabilities.")
    late_probability = float(probabilities.mean())
    if not math.isfinite(late_probability):
        raise RuntimeError("Model returned a non-finite probability.")
    return PredictionResponse(
        late_probability=late_probability,
        predicted_late=bool(late_probability >= artifact.threshold),
        threshold=float(artifact.threshold),
        model_version=artifact.model_version,
    )
