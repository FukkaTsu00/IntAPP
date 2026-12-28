"""Prepared-data loading, leakage guards, and risk-queue helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from app import model

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR_CANDIDATES = (
    REPO_ROOT / "data" / "processed" / "brazillian e-commerce",
    REPO_ROOT / "data" / "brazillian e-commerce" / "processed",
)
DICTIONARY_FILENAME = "data_dictionary.json"
VALIDATION_FILENAME = "validation.parquet"

NUMERIC_FEATURE_COLUMNS = [
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "approval_delay_hours",
    "days_approval_to_estimated_delivery",
    "days_approval_to_shipping_limit",
    "n_items",
    "n_sellers",
    "n_products",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "payment_installments",
    "seller_customer_distance_km",
    "seller_past_n",
    "seller_past_late_rate",
    "seller_past_handling_hours",
    "route_past_n",
    "route_past_late_rate",
    "route_past_handling_hours",
]

CATEGORY_VALUES = {
    "primary_category": [
        "agro_industry_and_commerce", "air_conditioning", "art",
        "arts_and_craftmanship", "audio", "auto", "baby", "bed_bath_table",
        "books_general_interest", "books_imported", "books_technical",
        "cds_dvds_musicals", "christmas_supplies", "cine_photo", "computers",
        "computers_accessories", "consoles_games",
        "construction_tools_construction", "construction_tools_lights",
        "construction_tools_safety", "cool_stuff", "costruction_tools_garden",
        "costruction_tools_tools", "diapers_and_hygiene", "drinks",
        "dvds_blu_ray", "electronics", "fashio_female_clothing",
        "fashion_bags_accessories", "fashion_childrens_clothes",
        "fashion_male_clothing", "fashion_shoes", "fashion_sport",
        "fashion_underwear_beach", "fixed_telephony", "flowers", "food",
        "food_drink", "furniture_bedroom", "furniture_decor",
        "furniture_living_room", "furniture_mattress_and_upholstery",
        "garden_tools", "health_beauty", "home_appliances",
        "home_appliances_2", "home_comfort_2", "home_confort",
        "home_construction", "housewares", "industry_commerce_and_business",
        "kitchen_dining_laundry_garden_furniture", "la_cuisine",
        "luggage_accessories", "market_place", "music", "musical_instruments",
        "office_furniture", "party_supplies", "pc_gamer", "perfumery",
        "pet_shop", "security_and_services", "signaling_and_security",
        "small_appliances", "small_appliances_home_oven_and_coffee",
        "sports_leisure", "stationery", "tablets_printing_image", "telephony",
        "toys", "unknown", "watches_gifts",
    ],
    "payment_type": ["boleto", "credit_card", "debit_card", "unknown", "voucher"],
    "customer_state": [
        "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG",
        "MS", "MT", "PA", "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR",
        "RS", "SC", "SE", "SP", "TO",
    ],
    "seller_state": [
        "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
        "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RS", "SC", "SE", "SP",
    ],
}
DECODED_CATEGORY_COLUMNS = tuple(CATEGORY_VALUES)
ENCODED_PREFIXES = tuple(f"{name}_" for name in DECODED_CATEGORY_COLUMNS)
FALLBACK_FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + [
    f"{source}_{value}"
    for source, values in CATEGORY_VALUES.items()
    for value in values
]

BANNED_MODEL_COLUMNS = frozenset(
    {
        "is_late",
        "order_status",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "delivered_date",
        "order_estimated_delivery_date",
    }
)
NON_FEATURE_IDENTIFIERS = frozenset({"order_id", "order_approved_at"})
RISK_QUEUE_COLUMNS = [
    "order_id",
    "order_approved_at",
    "customer_state",
    "risk_score",
]


class MissingColumnsError(ValueError):
    """Raised when a scoring input lacks required prepared columns."""

    def __init__(self, missing: Sequence[str]):
        self.missing = list(missing)
        super().__init__(
            f"Missing required columns ({len(self.missing)}): "
            + ", ".join(self.missing)
        )


@dataclass
class DemoData:
    orders: pd.DataFrame
    feature_columns: list[str]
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
    return df.loc[:, required].copy()


def score_orders(df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.Series:
    model_input = prepare_model_input(df, feature_columns)
    scores = model.predict_late_risk(model_input)
    if not isinstance(scores, pd.Series):
        raise ValueError("predict_late_risk must return a pandas Series")
    if not scores.index.equals(model_input.index):
        raise ValueError("predict_late_risk must preserve the input index")
    try:
        scores = pd.to_numeric(scores, errors="raise").astype("float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("predict_late_risk must return numeric scores") from exc
    if scores.isna().any() or not scores.between(0, 1).all():
        raise ValueError("predict_late_risk scores must be finite and in [0, 1]")
    return scores.rename("risk_score")


def decode_onehot(df: pd.DataFrame, prefix: str) -> pd.Series:
    columns = [column for column in df.columns if column.startswith(prefix)]
    if not columns or df.empty:
        return pd.Series(["unknown"] * len(df), index=df.index, dtype="object")
    values = (
        df[columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=float)
    )
    has_value = values.max(axis=1) > 0.5
    labels = np.asarray([column[len(prefix):] for column in columns], dtype=object)
    decoded = np.where(has_value, labels[values.argmax(axis=1)], "unknown")
    return pd.Series(decoded, index=df.index, dtype="object")


def _add_decoded_categories(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    for source in DECODED_CATEGORY_COLUMNS:
        orders[source] = decode_onehot(orders, f"{source}_")
    return orders


def find_data_dir() -> Path | None:
    for candidate in DATA_DIR_CANDIDATES:
        if (candidate / DICTIONARY_FILENAME).is_file() and (
            candidate / VALIDATION_FILENAME
        ).is_file():
            return candidate
    return None


def _read_validation(data_dir: Path) -> DemoData:
    dictionary_path = data_dir / DICTIONARY_FILENAME
    validation_path = data_dir / VALIDATION_FILENAME
    dictionary = json.loads(dictionary_path.read_text(encoding="utf-8"))
    feature_columns = list(dictionary["feature_columns"])
    validate_feature_schema(feature_columns)

    schema_names = set(pq.read_schema(validation_path).names)
    load_columns = ["order_id", "order_approved_at", *feature_columns]
    missing = [column for column in load_columns if column not in schema_names]
    if missing:
        raise ValueError(
            "validation.parquet is missing required columns: " + ", ".join(missing)
        )

    orders = pq.read_table(validation_path, columns=load_columns).to_pandas()
    if orders.empty:
        raise ValueError("validation.parquet contains no rows")
    if orders["order_id"].isna().any() or (
        orders["order_id"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("validation.parquet has missing or blank order_id values")
    if orders["order_id"].duplicated().any():
        raise ValueError("validation.parquet has duplicate order_id values")
    orders["order_approved_at"] = pd.to_datetime(
        orders["order_approved_at"], errors="raise"
    )
    orders = _add_decoded_categories(orders)

    try:
        shown_path = validation_path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        shown_path = validation_path.name
    return DemoData(
        orders=orders,
        feature_columns=feature_columns,
        source_label=f"Validation set ({shown_path})",
        synthetic=False,
    )


def _synthetic_demo(reason: str) -> DemoData:
    rng = np.random.default_rng(20261228)
    count = 240
    order_ids = [f"SYN-{index:06d}" for index in range(1, count + 1)]
    start = pd.Timestamp("2018-04-15 23:50:12")
    approval_offsets = np.sort(rng.integers(0, 67 * 24 * 3600, count))
    approved_at = start + pd.to_timedelta(approval_offsets, unit="s")
    approval_delay_hours = rng.uniform(0.1, 48.0, count)
    purchase_time = approved_at - pd.to_timedelta(approval_delay_hours, unit="h")

    n_items = rng.integers(1, 5, count).astype(float)
    numeric = pd.DataFrame(
        {
            "purchase_month": purchase_time.month.astype(float),
            "purchase_weekday": purchase_time.day_of_week.astype(float),
            "purchase_hour": purchase_time.hour.astype(float),
            "approval_delay_hours": approval_delay_hours,
            "days_approval_to_estimated_delivery": rng.integers(8, 46, count).astype(float),
            "days_approval_to_shipping_limit": rng.uniform(1.0, 12.0, count),
            "n_items": n_items,
            "n_sellers": rng.integers(1, 3, count).astype(float),
            "n_products": rng.integers(1, n_items.astype(int) + 1).astype(float),
            "total_price": np.round(rng.lognormal(4.3, 0.8, count), 2),
            "total_freight": np.round(rng.lognormal(2.8, 0.6, count), 2),
            "total_weight_g": np.round(rng.uniform(200, 8000, count), 1),
            "total_volume_cm3": np.round(rng.uniform(500, 40000, count), 1),
            "payment_installments": rng.integers(1, 11, count).astype(float),
            "seller_customer_distance_km": np.round(rng.uniform(20, 2500, count), 2),
            "seller_past_n": rng.integers(0, 51, count).astype(float),
            "seller_past_late_rate": rng.uniform(0.0, 0.35, count),
            "seller_past_handling_hours": rng.uniform(24, 120, count),
            "route_past_n": rng.integers(0, 51, count).astype(float),
            "route_past_late_rate": rng.uniform(0.0, 0.35, count),
            "route_past_handling_hours": rng.uniform(24, 120, count),
        },
        index=pd.RangeIndex(count),
    )
    encoded = {}
    for source, values in CATEGORY_VALUES.items():
        picks = rng.integers(0, len(values), count)
        for position, value in enumerate(values):
            encoded[f"{source}_{value}"] = (picks == position).astype(float)
    features = pd.concat(
        [numeric, pd.DataFrame(encoded, index=numeric.index)], axis=1
    ).loc[:, FALLBACK_FEATURE_COLUMNS]

    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "order_approved_at": approved_at,
        }
    )
    orders = pd.concat([orders, features], axis=1)
    orders = _add_decoded_categories(orders)
    return DemoData(
        orders=orders,
        feature_columns=list(FALLBACK_FEATURE_COLUMNS),
        source_label=f"SYNTHETIC DEMO DATA ({reason})",
        synthetic=True,
        fallback_reason=reason,
    )


def load_demo_data(data_dir: Path | str | None = None) -> DemoData:
    if data_dir is None:
        found = find_data_dir()
        if found is None:
            return _synthetic_demo(
                "data_dictionary.json and validation.parquet were not found"
            )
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
    required = ["order_id", "order_approved_at", "customer_state", "risk_score"]
    missing = [column for column in required if column not in scored_orders.columns]
    if missing:
        raise MissingColumnsError(missing)

    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    approved_dates = scored_orders["order_approved_at"].dt.date
    mask = (approved_dates >= start) & (approved_dates <= end)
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


def main_feature_table(row: pd.Series, feature_columns: Sequence[str]) -> pd.DataFrame:
    numeric_features = [
        column
        for column in feature_columns
        if not column.startswith(ENCODED_PREFIXES)
    ]
    rows = [
        {"feature": column, "value": _format_feature_value(row[column])}
        for column in numeric_features
    ]
    for column in DECODED_CATEGORY_COLUMNS:
        if column in row.index:
            rows.append({"feature": column, "value": str(row[column])})
    return pd.DataFrame(rows, columns=["feature", "value"])
