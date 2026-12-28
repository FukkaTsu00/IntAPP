"""Causal order features shared by the modeling notebook and the app.

All history is computed from timestamped events using only information available
at the prediction time. Final order status is never used here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BRAZIL_LAT = (-33.75, 5.27)
BRAZIL_LNG = (-73.99, -34.79)

OPEN_WINDOW_DAYS = 60
RATE_WINDOWS = (7, 30)

BASE_NUMERIC = [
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
]
OLD_HISTORY_NUMERIC = [
    "seller_past_n",
    "seller_past_late_rate",
    "seller_past_handling_hours",
    "route_past_n",
    "route_past_late_rate",
    "route_past_handling_hours",
]
NEW_NUMERIC = [
    "seller_awaiting_handoff_60d",
    "seller_overdue_open_60d",
    "seller_late_rate_7d",
    "seller_late_count_7d",
    "seller_late_rate_30d",
    "seller_late_count_30d",
    "route_late_rate_7d",
    "route_late_count_7d",
    "route_late_rate_30d",
    "route_late_count_30d",
]
HANDOFF_NUMERIC = ["handling_hours", "days_left_to_estimate"]
CATEGORICAL = ["primary_category", "payment_type", "customer_state", "seller_state"]

OLD_NUMERIC = BASE_NUMERIC + OLD_HISTORY_NUMERIC
APPROVAL_NUMERIC = BASE_NUMERIC + OLD_HISTORY_NUMERIC + NEW_NUMERIC
HANDOFF_NUMERIC_ALL = BASE_NUMERIC + OLD_HISTORY_NUMERIC + NEW_NUMERIC + HANDOFF_NUMERIC

RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_raw_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {key: pd.read_csv(Path(data_dir) / name) for key, name in RAW_FILES.items()}


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def prepare_order_tables(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build one order-level table plus order-seller and order-route memberships."""
    customers = raw["customers"][
        ["customer_id", "customer_zip_code_prefix", "customer_state"]
    ].copy()
    customers["customer_state"] = customers["customer_state"].str.upper().str.strip()

    sellers = raw["sellers"][
        ["seller_id", "seller_zip_code_prefix", "seller_state"]
    ].copy()
    sellers["seller_state"] = sellers["seller_state"].str.upper().str.strip()

    geo0 = raw["geolocation"].copy()
    in_brazil = geo0["geolocation_lat"].between(*BRAZIL_LAT) & geo0[
        "geolocation_lng"
    ].between(*BRAZIL_LNG)
    geo = (
        geo0.loc[in_brazil]
        .drop_duplicates()
        .groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(geo_lat=("geolocation_lat", "median"), geo_lng=("geolocation_lng", "median"))
    )

    products = raw["products"].copy()
    measures = [
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    products[measures] = products[measures].mask(products[measures] <= 0)
    products["product_volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )
    products["product_category_name"] = products["product_category_name"].fillna("unknown")
    trans = raw["category_translation"].copy()
    products = products.merge(trans, on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna(
        products["product_category_name"]
    )
    products = products[
        [
            "product_id",
            "category",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
            "product_volume_cm3",
        ]
    ]

    items0 = raw["order_items"].copy()
    items0["shipping_limit_date"] = pd.to_datetime(
        items0["shipping_limit_date"], errors="coerce"
    )
    bad_items = (
        (items0["price"] <= 0)
        | (items0["freight_value"] < 0)
        | items0["shipping_limit_date"].isna()
    )
    items = items0.loc[~bad_items].merge(products, on="product_id", how="left")
    items_agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", lambda s: s.sum(min_count=1)),
        total_volume_cm3=("product_volume_cm3", lambda s: s.sum(min_count=1)),
        earliest_shipping_limit=("shipping_limit_date", "min"),
    ).reset_index()
    cat_value = (
        items.groupby(["order_id", "category"], as_index=False)["price"]
        .sum()
        .sort_values(["order_id", "price", "category"], ascending=[True, False, True])
    )
    primary_category = cat_value.drop_duplicates("order_id")[
        ["order_id", "category"]
    ].rename(columns={"category": "primary_category"})
    items_agg = items_agg.merge(primary_category, on="order_id", how="left")

    seller_value = (
        items.groupby(["order_id", "seller_id"], as_index=False)["price"]
        .sum()
        .sort_values(["order_id", "price", "seller_id"], ascending=[True, False, True])
    )
    primary_seller = seller_value.drop_duplicates("order_id")[
        ["order_id", "seller_id"]
    ].rename(columns={"seller_id": "primary_seller_id"})
    items_agg = items_agg.merge(primary_seller, on="order_id", how="left")

    payments0 = raw["payments"].copy()
    bad_payment = (payments0["payment_value"] <= 0) | (
        payments0["payment_installments"] <= 0
    )
    payments = payments0.loc[~bad_payment].copy()
    payments["payment_type"] = payments["payment_type"].replace({"not_defined": np.nan})
    pay_sorted = payments.sort_values(
        ["order_id", "payment_value", "payment_sequential"],
        ascending=[True, False, True],
    )
    primary_payment = pay_sorted.drop_duplicates("order_id")[
        ["order_id", "payment_type"]
    ]
    payments_agg = (
        payments.groupby("order_id", as_index=False)["payment_installments"]
        .max()
        .merge(primary_payment, on="order_id", how="left")
    )

    orders = raw["orders"].copy()
    for col in DATE_COLS:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")
    orders["estimated_date"] = orders["order_estimated_delivery_date"].dt.normalize()
    orders["estimated_end"] = orders["estimated_date"] + pd.Timedelta(days=1)
    orders["delivered_at"] = orders["order_delivered_customer_date"]
    orders["carrier_at"] = orders["order_delivered_carrier_date"]
    orders["approved_at"] = orders["order_approved_at"]
    orders["purchase_at"] = orders["order_purchase_timestamp"]

    base = orders.merge(
        customers[["customer_id", "customer_zip_code_prefix", "customer_state"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    base = base.merge(items_agg, on="order_id", how="left", validate="one_to_one")
    seller_info = sellers[
        ["seller_id", "seller_state", "seller_zip_code_prefix"]
    ].rename(columns={"seller_id": "primary_seller_id"})
    base = base.merge(seller_info, on="primary_seller_id", how="left", validate="many_to_one")
    base = base.merge(payments_agg, on="order_id", how="left", validate="one_to_one")

    geo_customer = geo.rename(
        columns={
            "geolocation_zip_code_prefix": "customer_zip_code_prefix",
            "geo_lat": "customer_lat",
            "geo_lng": "customer_lng",
        }
    )
    base = base.merge(
        geo_customer, on="customer_zip_code_prefix", how="left", validate="many_to_one"
    )
    geo_seller = geo.rename(
        columns={
            "geolocation_zip_code_prefix": "seller_zip_code_prefix",
            "geo_lat": "seller_lat",
            "geo_lng": "seller_lng",
        }
    )
    base = base.merge(
        geo_seller, on="seller_zip_code_prefix", how="left", validate="many_to_one"
    )

    base["seller_customer_distance_km"] = _haversine_km(
        base["customer_lat"], base["customer_lng"], base["seller_lat"], base["seller_lng"]
    )
    base["purchase_month"] = base["purchase_at"].dt.month
    base["purchase_weekday"] = base["purchase_at"].dt.weekday
    base["purchase_hour"] = base["purchase_at"].dt.hour
    base["approval_delay_hours"] = (
        (base["approved_at"] - base["purchase_at"]).dt.total_seconds() / 3600.0
    )
    base["days_approval_to_estimated_delivery"] = (
        base["estimated_date"] - base["approved_at"].dt.normalize()
    ).dt.days
    base["days_approval_to_shipping_limit"] = (
        (base["earliest_shipping_limit"] - base["approved_at"]).dt.total_seconds()
        / 86400.0
    )
    raw_handling = (
        (base["carrier_at"] - base["approved_at"]).dt.total_seconds() / 3600.0
    )
    base["handling_hours"] = raw_handling.where(raw_handling >= 0)
    base["route"] = np.where(
        base["seller_state"].notna(),
        base["customer_state"].astype(str) + "_" + base["seller_state"].astype(str),
        np.nan,
    )
    base["valid_base"] = (
        base["purchase_at"].notna()
        & base["approved_at"].notna()
        & base["estimated_end"].notna()
        & (base["approved_at"] >= base["purchase_at"])
        & (base["estimated_end"] > base["approved_at"])
    )

    order_cols = [
        "order_id",
        "purchase_at",
        "approved_at",
        "carrier_at",
        "estimated_end",
        "delivered_at",
        "valid_base",
    ]
    memberships = items[["order_id", "seller_id"]].drop_duplicates()
    memberships = memberships.merge(
        base[order_cols + ["customer_state"]], on="order_id", how="inner"
    )
    memberships = memberships.merge(
        sellers[["seller_id", "seller_state"]], on="seller_id", how="left"
    )
    memberships["route"] = np.where(
        memberships["seller_state"].notna(),
        memberships["customer_state"].astype(str) + "_" + memberships["seller_state"].astype(str),
        np.nan,
    )
    memberships["primary_seller_id"] = memberships["seller_id"]

    return {"orders": base, "memberships": memberships}


def _old_history(
    target: pd.DataFrame,
    time: pd.Series,
    events: pd.DataFrame,
    key: str,
    prefix: str,
) -> pd.DataFrame:
    n = len(target)
    out_n = np.zeros(n, dtype=float)
    out_rate = np.full(n, np.nan)
    out_handle = np.full(n, np.nan)
    offsets = target.index.to_numpy()

    grouped_events = {
        k: g.sort_values("event_time")
        for k, g in events.loc[events[key].notna()].groupby(key, sort=False)
    }
    for k, qg in target.loc[target[key].notna()].groupby(key, sort=False):
        ev = grouped_events.get(k)
        if ev is None or ev.empty:
            continue
        times = ev["event_time"].to_numpy()
        idx = np.searchsorted(times, time.loc[qg.index].to_numpy(), side="left") - 1
        has = idx >= 0
        if not has.any():
            continue
        pos = offsets[qg.index.to_numpy()[has]] - offsets.min()
        ii = idx[has]
        cnt = ii + 1
        late = np.cumsum(ev["is_late"].to_numpy(dtype=float))
        h = ev["handling_hours"].to_numpy(dtype=float)
        h_valid = ~np.isnan(h)
        h_sum = np.cumsum(np.where(h_valid, h, 0.0))
        h_cnt = np.cumsum(h_valid.astype(int))
        out_n[pos] = cnt
        out_rate[pos] = late[ii] / cnt
        hc = h_cnt[ii]
        out_handle[pos] = np.where(hc > 0, h_sum[ii] / np.where(hc > 0, hc, 1), np.nan)

    return pd.DataFrame(
        {
            f"{prefix}_past_n": out_n,
            f"{prefix}_past_late_rate": out_rate,
            f"{prefix}_past_handling_hours": out_handle,
        },
        index=target.index,
    )


def _open_counts(
    target: pd.DataFrame,
    time: pd.Series,
    sellers: pd.DataFrame,
) -> pd.DataFrame:
    n = len(target)
    awaiting = np.zeros(n, dtype=float)
    overdue = np.zeros(n, dtype=float)
    offsets = target.index.to_numpy()
    base = offsets.min()
    window = np.timedelta64(OPEN_WINDOW_DAYS, "D")

    grouped = {
        k: g for k, g in sellers.loc[sellers["valid_base"]].groupby("seller_id", sort=False)
    }
    for k, qg in target.loc[target["primary_seller_id"].notna()].groupby(
        "primary_seller_id", sort=False
    ):
        ev = grouped.get(k)
        if ev is None or ev.empty:
            continue
        approvals = ev["approved_at"].to_numpy(dtype="datetime64[ns]")
        carriers = ev["carrier_at"].to_numpy(dtype="datetime64[ns]")
        deadlines = ev["estimated_end"].to_numpy(dtype="datetime64[ns]")
        qtimes = time.loc[qg.index].to_numpy(dtype="datetime64[ns]")
        qpos = offsets[qg.index.to_numpy()] - base
        for j in range(len(qtimes)):
            t = qtimes[j]
            if np.isnat(t):
                continue
            in_window = (approvals > t - window) & (approvals <= t)
            not_handed = np.isnat(carriers) | (carriers > t)
            is_open = in_window & not_handed
            awaiting[qpos[j]] = is_open.sum()
            overdue[qpos[j]] = (is_open & (deadlines < t)).sum()

    return pd.DataFrame(
        {
            "seller_awaiting_handoff_60d": awaiting,
            "seller_overdue_open_60d": overdue,
        },
        index=target.index,
    )


def _rate_features(
    target: pd.DataFrame,
    time: pd.Series,
    events: pd.DataFrame,
    key: str,
    prefix: str,
) -> pd.DataFrame:
    n = len(target)
    out = {
        f"{prefix}_late_rate_7d": np.full(n, np.nan),
        f"{prefix}_late_count_7d": np.zeros(n, dtype=float),
        f"{prefix}_late_rate_30d": np.full(n, np.nan),
        f"{prefix}_late_count_30d": np.zeros(n, dtype=float),
    }
    offsets = target.index.to_numpy()
    base = offsets.min()
    grouped = {
        k: g.sort_values("event_time")
        for k, g in events.loc[events[key].notna()].groupby(key, sort=False)
    }
    for k, qg in target.loc[target[key].notna()].groupby(key, sort=False):
        ev = grouped.get(k)
        if ev is None or ev.empty:
            continue
        times = ev["event_time"].to_numpy(dtype="datetime64[ns]")
        late = ev["is_late"].to_numpy(dtype=float)
        late_cum = np.concatenate(([0.0], np.cumsum(late)))
        qtimes = time.loc[qg.index].to_numpy(dtype="datetime64[ns]")
        qpos = offsets[qg.index.to_numpy()] - base
        q_order_ids = target.loc[qg.index, "order_id"].to_numpy()
        self_lookup = {
            oid: (et, lt)
            for oid, et, lt in zip(ev["order_id"], ev["event_time"], ev["is_late"])
        }
        for j in range(len(qtimes)):
            t = qtimes[j]
            if np.isnat(t):
                continue
            for window_days in RATE_WINDOWS:
                left = t - np.timedelta64(window_days, "D")
                lo = np.searchsorted(times, left, side="right")
                hi = np.searchsorted(times, t, side="right")
                cnt = hi - lo
                late_sum = late_cum[hi] - late_cum[lo]
                self_ev = self_lookup.get(q_order_ids[j])
                if self_ev is not None:
                    st, self_late = self_ev
                    if st > left and st <= t:
                        cnt -= 1
                        late_sum -= float(self_late)
                out[f"{prefix}_late_count_{window_days}d"][qpos[j]] = cnt
                if cnt > 0:
                    out[f"{prefix}_late_rate_{window_days}d"][qpos[j]] = late_sum / cnt

    return pd.DataFrame(out, index=target.index)


def add_causal_features(
    orders: pd.DataFrame,
    memberships: pd.DataFrame,
    time_col: str = "order_approved_at",
) -> pd.DataFrame:
    """Return orders with old and new history features as of ``time_col``.

    ``time_col`` is either ``order_approved_at`` (approval model) or
    ``order_delivered_carrier_date`` (handoff model).
    """
    frame = orders.reset_index(drop=True).copy()
    if time_col == "order_approved_at":
        t = frame["approved_at"]
    elif time_col == "order_delivered_carrier_date":
        t = frame["carrier_at"]
    else:
        raise ValueError("time_col must be approval or carrier timestamp")

    # Order-level names used by the app and notebook.
    frame["order_approved_at"] = frame["approved_at"]
    frame["order_delivered_carrier_date"] = frame["carrier_at"]
    frame["order_estimated_delivery_date"] = frame["estimated_end"]

    old_events = frame.loc[
        frame["valid_base"] & frame["delivered_at"].notna(),
        ["order_id", "primary_seller_id", "route", "delivered_at", "estimated_end", "handling_hours"],
    ].copy()
    old_events = old_events.rename(columns={"delivered_at": "event_time"})
    old_events["is_late"] = (old_events["event_time"] >= old_events["estimated_end"]).astype(
        float
    )

    old_seller = _old_history(frame, t, old_events, "primary_seller_id", "seller")
    old_route = _old_history(frame, t, old_events, "route", "route")

    seller_events = memberships.loc[memberships["valid_base"]].copy()
    seller_events["event_time"] = seller_events["estimated_end"]
    seller_events["is_late"] = (
        seller_events["delivered_at"].isna()
        | (seller_events["delivered_at"] >= seller_events["estimated_end"])
    ).astype(float)

    route_events = (
        seller_events.loc[seller_events["route"].notna()]
        .drop_duplicates(["order_id", "route"])
        .copy()
    )

    open_feats = _open_counts(frame, t, seller_events)
    seller_rates = _rate_features(frame, t, seller_events, "primary_seller_id", "seller")
    route_rates = _rate_features(frame, t, route_events, "route", "route")

    out = pd.concat([frame, old_seller, old_route, open_feats, seller_rates, route_rates], axis=1)
    out["handling_hours"] = (
        (out["carrier_at"] - out["approved_at"]).dt.total_seconds() / 3600.0
    ).where(lambda s: s >= 0)
    out["days_left_to_estimate"] = (
        (out["estimated_end"] - out["carrier_at"]).dt.total_seconds() / 86400.0
    )
    return out


def handoff_eligible(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["valid_base"]
        & frame["carrier_at"].notna()
        & frame["approved_at"].notna()
        & frame["estimated_end"].notna()
        & (frame["carrier_at"] >= frame["approved_at"])
        & (frame["carrier_at"] < frame["estimated_end"])
    )
