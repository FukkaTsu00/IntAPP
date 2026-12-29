"""DataCo validation-data loading, leakage guards, and risk-queue helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from app import model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR_CANDIDATES = (PROJECT_ROOT / "data" / "processed" / "dataco",)
VALIDATION_FILENAME = "val.parquet"
ORDER_ID_COLUMN = "order_id"
ORDER_DATE_COLUMN = "order_date"
CUSTOMER_STATE_FEATURE = "Customer State"

BANNED_MODEL_COLUMNS = frozenset(
    {
        "is_late",
        "Late_delivery_risk",
        "Delivery Status",
        "Days for shipping (real)",
    }
)
NON_FEATURE_IDENTIFIERS = frozenset(
    {"order_id", "order_date", "Order Id", "order date (DateOrders)"}
)
RISK_QUEUE_COLUMNS = [
    "order_id",
    "order_date",
    "customer_state",
    "risk_score",
]


class MissingColumnsError(ValueError):
    """Raised when a scoring input lacks required columns."""

    def __init__(self, missing: Sequence[str]):
        self.missing = list(missing)
        super().__init__(
            f"Missing required columns ({len(self.missing)}): "
            + ", ".join(self.missing)
        )


@dataclass
class DemoData:
    items: pd.DataFrame
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    threshold: float
    source_label: str
    synthetic: bool
    fallback_reason: str = ""


def is_leakage_column(name: str) -> bool:
    return name in BANNED_MODEL_COLUMNS or name.startswith("review_")


def validate_feature_schema(feature_columns: Sequence[str]) -> None:
    columns = list(feature_columns)
    if not columns:
        raise ValueError("Feature schema is empty")
    if len(columns) != len(set(columns)):
        raise ValueError("Feature schema contains duplicate column names")
    forbidden = sorted(
        column
        for column in columns
        if is_leakage_column(column) or column in NON_FEATURE_IDENTIFIERS
    )
    if forbidden:
        raise ValueError(
            "Feature schema contains leakage or non-feature columns: "
            + ", ".join(forbidden)
        )


def prepare_model_input(
    df: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Project to order_id + features; target/outcome columns never pass."""
    validate_feature_schema(feature_columns)
    required = ["order_id", *feature_columns]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise MissingColumnsError(missing)
    model_input = df.loc[:, required].copy()
    order_ids = model_input["order_id"]
    if order_ids.isna().any() or order_ids.astype(str).str.strip().eq("").any():
        raise ValueError("order_id contains missing or blank values")
    return model_input


def score_items(
    df: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.Series:
    """Score item rows without passing outcomes or identifiers to the model."""
    model_input = prepare_model_input(df, feature_columns)
    scores = model.predict_item_probabilities(
        model_input.loc[:, list(feature_columns)]
    )
    if not isinstance(scores, pd.Series):
        raise ValueError("Model must return a pandas Series")
    if not scores.index.equals(model_input.index):
        raise ValueError("Model scores must preserve the input index")
    try:
        scores = pd.to_numeric(scores, errors="raise").astype("float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("Model scores must be numeric") from exc
    if scores.isna().any() or not scores.between(0, 1).all():
        raise ValueError("Model scores must be finite and in [0, 1]")
    return scores.rename("risk_score")


def score_orders(
    items: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Average item probabilities per order_id."""
    item_scores = score_items(items, feature_columns)
    work = pd.DataFrame(
        {
            "order_id": items["order_id"].astype(str),
            "risk_score": item_scores.to_numpy(),
        },
        index=items.index,
    )
    return work.groupby("order_id", as_index=False, sort=True)[
        "risk_score"
    ].mean()


def order_score_table(
    items: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Return order_id, order_date, customer_state, and averaged risk_score."""
    required = ["order_id", "order_date", CUSTOMER_STATE_FEATURE]
    missing = [column for column in required if column not in items.columns]
    if missing:
        raise MissingColumnsError(missing)
    scores = score_orders(items, feature_columns)
    metadata = (
        items.loc[:, required]
        .assign(order_id=lambda frame: frame["order_id"].astype(str))
        .drop_duplicates(subset=["order_id"], keep="first")
        .rename(columns={CUSTOMER_STATE_FEATURE: "customer_state"})
    )
    return metadata.merge(scores, on="order_id", how="inner")


def find_data_dir() -> Path | None:
    for candidate in DATA_DIR_CANDIDATES:
        if (candidate / VALIDATION_FILENAME).is_file():
            return candidate
    return None


def _read_validation(data_dir: Path) -> DemoData:
    artifact = model.get_artifact()
    feature_columns = list(artifact.features)
    validate_feature_schema(feature_columns)

    validation_path = data_dir / VALIDATION_FILENAME
    schema_names = set(pq.read_schema(validation_path).names)
    load_columns = ["Order Id", "order date (DateOrders)", *feature_columns]
    missing = [column for column in load_columns if column not in schema_names]
    if missing:
        raise ValueError(
            "val.parquet is missing required columns: " + ", ".join(missing)
        )

    items = pq.read_table(validation_path, columns=load_columns).to_pandas()
    if items.empty:
        raise ValueError("val.parquet contains no rows")
    order_ids = items["Order Id"]
    if order_ids.isna().any() or order_ids.astype(str).str.strip().eq("").any():
        raise ValueError("val.parquet has missing or blank Order Id values")
    items["order_id"] = order_ids.astype(str).str.strip()
    items["order_date"] = pd.to_datetime(
        items["order date (DateOrders)"], errors="raise"
    )
    items = items.loc[:, ["order_id", "order_date", *feature_columns]]

    try:
        shown_path = validation_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        shown_path = validation_path.name
    return DemoData(
        items=items,
        feature_columns=feature_columns,
        numeric_columns=list(artifact.numeric_columns),
        categorical_columns=list(artifact.categorical_columns),
        threshold=float(artifact.threshold),
        source_label=f"Validation set ({shown_path})",
        synthetic=False,
    )


def _synthetic_demo(reason: str) -> DemoData:
    artifact = model.get_artifact()
    rng = np.random.default_rng(20261229)
    order_count = 240
    start = pd.Timestamp("2017-03-16 15:09:00")
    offsets = np.sort(rng.integers(0, 174 * 24 * 3600, order_count))
    order_dates = start + pd.to_timedelta(offsets, unit="s")

    shipping_modes = ["Standard Class", "Second Class", "First Class", "Same Day"]
    payment_types = ["DEBIT", "TRANSFER", "PAYMENT", "CASH"]
    markets = ["LATAM", "Europe", "Pacific Asia", "USCA", "Africa"]
    regions = ["Caribbean", "Western Europe", "Eastern Asia", "Oceania", "North America"]
    countries = ["Estados Unidos", "Francia", "Australia", "Alemania", "Brasil"]
    states = ["CA", "TX", "NY", "FL", "PA", "IL", "OH", "GA", "NC", "MI"]
    cities = ["Los Angeles", "Houston", "New York", "Miami", "Chicago"]
    segments = ["Consumer", "Corporate", "Home Office"]
    categories = ["Sports", "Fishing", "Electronics", "Clothing", "Books"]
    departments = ["Fan Shop", "Apparel", "Golf", "Footwear", "Technology"]

    rows = []
    for index in range(order_count):
        order_date = order_dates[index]
        order_id = f"SYN-{index + 1:06d}"
        n_items = int(rng.integers(1, 4))
        quantities = rng.integers(1, 4, n_items)
        totals = np.round(rng.lognormal(3.8, 0.6, n_items), 2)
        discounts = np.round(rng.uniform(0.0, 0.3, n_items), 3)
        market_pick = int(rng.integers(0, len(markets)))
        state_pick = int(rng.integers(0, len(states)))
        base = {
            "Shipping Mode": shipping_modes[int(rng.integers(0, len(shipping_modes)))],
            "Type": payment_types[int(rng.integers(0, len(payment_types)))],
            "Market": markets[market_pick],
            "Order Region": regions[market_pick],
            "Order Country": countries[market_pick],
            "Order State": states[state_pick],
            "Order City": cities[int(rng.integers(0, len(cities)))],
            "Customer Segment": segments[int(rng.integers(0, len(segments)))],
            "Customer State": states[state_pick],
            "order_month": int(order_date.month),
            "order_day_of_week": int(order_date.day_of_week),
            "order_hour": int(order_date.hour),
            "is_weekend": int(order_date.day_of_week >= 5),
            "n_items": n_items,
            "total_quantity": int(quantities.sum()),
            "total_order_value": float(np.round(totals.sum(), 2)),
        }
        for item_index in range(n_items):
            row = dict(base)
            row.update(
                {
                    "Category Name": categories[
                        int(rng.integers(0, len(categories)))
                    ],
                    "Department Name": departments[
                        int(rng.integers(0, len(departments)))
                    ],
                    "Order Item Quantity": int(quantities[item_index]),
                    "Order Item Total": float(totals[item_index]),
                    "Order Item Discount Rate": float(discounts[item_index]),
                    "order_id": order_id,
                    "order_date": order_date,
                }
            )
            rows.append(row)

    feature_columns = list(artifact.features)
    items = pd.DataFrame(rows).loc[
        :, ["order_id", "order_date", *feature_columns]
    ]
    return DemoData(
        items=items,
        feature_columns=feature_columns,
        numeric_columns=list(artifact.numeric_columns),
        categorical_columns=list(artifact.categorical_columns),
        threshold=float(artifact.threshold),
        source_label=f"SYNTHETIC DEMO DATA ({reason})",
        synthetic=True,
        fallback_reason=reason,
    )


def load_demo_data(data_dir: Path | str | None = None) -> DemoData:
    if data_dir is None:
        found = find_data_dir()
        if found is None:
            return _synthetic_demo("val.parquet was not found")
        data_dir = found
    data_dir = Path(data_dir)
    try:
        return _read_validation(data_dir)
    except Exception as exc:  # Missing or unreadable demo files fall back clearly.
        return _synthetic_demo(
            f"could not use prepared validation data: {type(exc).__name__}: {exc}"
        )


def build_risk_queue(
    scored_orders: pd.DataFrame,
    start_date,
    end_date,
    states: Sequence[str] | None,
    threshold: float,
) -> tuple[pd.DataFrame, int]:
    required = ["order_id", "order_date", "customer_state", "risk_score"]
    missing = [column for column in required if column not in scored_orders.columns]
    if missing:
        raise MissingColumnsError(missing)

    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    order_dates = scored_orders["order_date"].dt.date
    mask = (order_dates >= start) & (order_dates <= end)
    selected_states = list(states) if states else []
    if selected_states:
        mask &= scored_orders["customer_state"].isin(selected_states)

    filtered = scored_orders.loc[mask]
    flagged = (
        filtered.loc[filtered["risk_score"] >= float(threshold)]
        .sort_values(
            ["risk_score", "order_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return flagged, len(filtered)


def risk_queue_csv(flagged: pd.DataFrame) -> bytes:
    return flagged.loc[:, RISK_QUEUE_COLUMNS].to_csv(index=False).encode("utf-8")


def _format_feature_value(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "missing"
    if number.is_integer():
        return str(int(number))
    return f"{number:.4f}".rstrip("0").rstrip(".")


def main_feature_table(
    row: pd.Series, feature_columns: Sequence[str]
) -> pd.DataFrame:
    rows = [
        {"feature": column, "value": _format_feature_value(row[column])}
        for column in feature_columns
    ]
    return pd.DataFrame(rows, columns=["feature", "value"])


def order_detail_features(
    order_items: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    if order_items.empty:
        return pd.DataFrame(columns=["feature", "value"])
    if len(order_items) == 1:
        return main_feature_table(order_items.iloc[0], feature_columns)
    rows = []
    for item_number, (_, row) in enumerate(order_items.iterrows(), start=1):
        for column in feature_columns:
            rows.append(
                {
                    "feature": f"Item {item_number} - {column}",
                    "value": _format_feature_value(row[column]),
                }
            )
    return pd.DataFrame(rows, columns=["feature", "value"])
