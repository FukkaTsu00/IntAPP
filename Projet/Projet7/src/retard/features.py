"""Variables autorisées, connues à la validation de la commande (Olist)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .contract import (
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    normalize_category_value,
)

NUMERIC_FEATURES = list(NUMERIC_COLUMNS)

EARTH_RADIUS_KM = 6371.0


@lru_cache(maxsize=2)
def _load_geo_centroids_cached(
    geo_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Médianes lat/lng par préfixe postal et par état (dédupliquées)."""
    geo = pd.read_csv(
        geo_path,
        usecols=[
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_state",
        ],
    )
    geo = geo.dropna(
        subset=[
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_state",
        ]
    ).copy()
    geo["zip"] = geo["geolocation_zip_code_prefix"].astype(int)

    zip_centroids = (
        geo.groupby("zip", sort=False)[["geolocation_lat", "geolocation_lng"]]
        .median()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )
    state_centroids = (
        geo.groupby("geolocation_state", sort=False)[
            ["geolocation_lat", "geolocation_lng"]
        ]
        .median()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )
    return zip_centroids, state_centroids


def load_geo_centroids(
    data_dir: str | Path = config.DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    geo_path = str(Path(data_dir) / config.GEOLOCATION_FILE)
    return _load_geo_centroids_cached(geo_path)


def haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    """Distance haversine en km entre deux points (vecteurs acceptés)."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lng1 = np.radians(np.asarray(lng1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lng2 = np.radians(np.asarray(lng2, dtype=float))

    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _lookup_coords(
    zips: pd.Series,
    states: pd.Series,
    zip_centroids: pd.DataFrame,
    state_centroids: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    zip_values = pd.to_numeric(zips, errors="coerce").astype("Int64")
    lat = zip_values.map(zip_centroids["lat"]).astype(float)
    lng = zip_values.map(zip_centroids["lng"]).astype(float)

    missing = lat.isna() | lng.isna()
    if missing.any():
        state_lat = states.map(state_centroids["lat"]).astype(float)
        state_lng = states.map(state_centroids["lng"]).astype(float)
        lat = lat.fillna(state_lat)
        lng = lng.fillna(state_lng)

    return lat.to_numpy(), lng.to_numpy()


def compute_distance_km(
    df: pd.DataFrame,
    zip_centroids: pd.DataFrame,
    state_centroids: pd.DataFrame,
) -> pd.Series:
    """Distance vendeur-client ; repli sur la médiane de l'état si le préfixe manque."""
    customer_lat, customer_lng = _lookup_coords(
        df["customer_zip_code_prefix"],
        df["customer_state"],
        zip_centroids,
        state_centroids,
    )
    seller_lat, seller_lng = _lookup_coords(
        df["seller_zip_code_prefix"],
        df["seller_state"],
        zip_centroids,
        state_centroids,
    )
    distance = pd.Series(
        haversine_km(customer_lat, customer_lng, seller_lat, seller_lng),
        index=df.index,
        dtype=float,
    )
    if distance.isna().any():
        distance = distance.fillna(distance.median())
    return distance


def normalize_category(categories: pd.Series) -> pd.Series:
    return categories.map(normalize_category_value)


def build_category_vocab(
    categories: pd.Series, top_n: int = config.TOP_CATEGORIES
) -> list[str]:
    """Catégories les plus fréquentes (apprises sur le train uniquement)."""
    normalized = normalize_category(categories)
    counts = normalized[normalized != "autre"].value_counts()
    return counts.head(top_n).index.tolist()


def apply_category_vocab(
    categories: pd.Series, category_vocab: list[str]
) -> pd.Series:
    normalized = normalize_category(categories)
    allowed = set(category_vocab)
    return normalized.where(normalized.isin(allowed), "autre")


def add_seller_history(
    df: pd.DataFrame,
    target_col: str = config.TARGET,
    ts_col: str = "purchase_ts",
    seller_col: str = "seller_id",
) -> pd.DataFrame:
    """Historique vendeur calculé uniquement sur les commandes STRICTEMENT antérieures.

    Pour chaque commande :
    - `seller_past_orders` : nombre de commandes du même vendeur achetées avant ;
    - `seller_past_late_rate` : proportion de retards parmi ces commandes passées
      (0.0 s'il n'y a aucun antécédent).

    La recherche par `searchsorted(side="left")` exclut la commande courante et
    toutes celles du même horodatage : aucune information future n'entre dans X.
    """
    df = df.copy()
    n = len(df)
    past_orders = np.zeros(n, dtype=np.int64)
    past_late = np.zeros(n, dtype=np.int64)

    for _, group_index in df.groupby(seller_col, sort=False).groups.items():
        group = df.loc[group_index]
        timestamps = group[ts_col].to_numpy(dtype="datetime64[ns]").astype("int64")
        order = np.argsort(timestamps, kind="mergesort")
        sorted_timestamps = timestamps[order]
        sorted_target = group[target_col].to_numpy(dtype=np.int64)[order]
        sorted_index = group.index.to_numpy()[order]

        counts = np.searchsorted(sorted_timestamps, sorted_timestamps, side="left")
        cumulative_late = np.concatenate([[0], np.cumsum(sorted_target)])
        late = cumulative_late[counts]

        past_orders[sorted_index] = counts
        past_late[sorted_index] = late

    df["seller_past_orders"] = past_orders
    df["seller_past_late_rate"] = np.where(
        past_orders > 0, past_late / np.maximum(past_orders, 1), 0.0
    )
    return df


def build_features(
    dataset: pd.DataFrame,
    data_dir: str | Path = config.DATA_DIR,
    geo_centroids: tuple[pd.DataFrame, pd.DataFrame] | None = None,
    category_vocab: list[str] | None = None,
) -> pd.DataFrame:
    """Construit les variables du contrat + métadonnées de découpage.

    Retourne `order_id`, `purchase_ts`, `seller_id`, la cible `retard` (pour
    l'entraînement uniquement) et les colonnes de `FEATURE_COLUMNS`. Les dates
    de livraison réelle / transporteur et le statut ne sont jamais retournés.
    """
    df = (
        dataset.sort_values("order_purchase_timestamp", kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )

    purchase = pd.to_datetime(df["order_purchase_timestamp"])
    estimated = pd.to_datetime(df["order_estimated_delivery_date"])
    df["purchase_ts"] = purchase
    df["promised_days"] = (
        (estimated.dt.normalize() - purchase.dt.normalize()).dt.days.astype(float)
    )
    df["purchase_weekday"] = purchase.dt.day_of_week.astype(int)
    df["purchase_month"] = purchase.dt.month.astype(int)

    if geo_centroids is None:
        zip_centroids, state_centroids = load_geo_centroids(data_dir)
    else:
        zip_centroids, state_centroids = geo_centroids
    df["distance_km"] = compute_distance_km(
        df, zip_centroids, state_centroids
    ).astype(float)

    for col in ("weight_g", "volume_cm3", "price", "freight_value"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    if category_vocab is None:
        df["category"] = normalize_category(df["category"])
    else:
        df["category"] = apply_category_vocab(df["category"], category_vocab)

    df = add_seller_history(df)

    columns = ["order_id", "purchase_ts", "seller_id", config.TARGET] + FEATURE_COLUMNS
    return df[columns].copy()
