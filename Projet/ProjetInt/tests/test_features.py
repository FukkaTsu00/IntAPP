from datetime import datetime, timedelta

import pandas as pd

from app import features


def _objects():
    t = pd.Timestamp("2025-03-01 12:00:00")
    orders = [
        # current query order, just approved
        dict(order_id="Q", approved_at=t, carrier_at=pd.NaT,
             estimated_end=t + pd.Timedelta(days=5), delivered_at=pd.NaT),
        # open 10 days ago and overdue by 5 days
        dict(order_id="OPEN_RECENT", approved_at=t - pd.Timedelta(days=10),
             carrier_at=pd.NaT, estimated_end=t - pd.Timedelta(days=5),
             delivered_at=pd.NaT),
        # open 61 days ago, outside the 60-day window
        dict(order_id="OPEN_OLD", approved_at=t - pd.Timedelta(days=61),
             carrier_at=pd.NaT, estimated_end=t - pd.Timedelta(days=50),
             delivered_at=pd.NaT),
        # approved recently and already handed off
        dict(order_id="HANDED", approved_at=t - pd.Timedelta(days=10),
             carrier_at=t - pd.Timedelta(days=8),
             estimated_end=t + pd.Timedelta(days=2), delivered_at=pd.NaT),
        # resolved-late 3 days ago
        dict(order_id="LATE_3", approved_at=t - pd.Timedelta(days=15),
             carrier_at=t - pd.Timedelta(days=13),
             estimated_end=t - pd.Timedelta(days=3),
             delivered_at=t - pd.Timedelta(days=1)),
        # resolved on-time 10 days ago
        dict(order_id="ONTIME_10", approved_at=t - pd.Timedelta(days=20),
             carrier_at=t - pd.Timedelta(days=18),
             estimated_end=t - pd.Timedelta(days=10),
             delivered_at=t - pd.Timedelta(days=11)),
        # resolved late 40 days ago, outside both rate windows
        dict(order_id="LATE_40", approved_at=t - pd.Timedelta(days=50),
             carrier_at=t - pd.Timedelta(days=48),
             estimated_end=t - pd.Timedelta(days=40),
             delivered_at=t - pd.Timedelta(days=35)),
    ]
    orders = pd.DataFrame(orders)
    orders["primary_seller_id"] = "S"
    orders["route"] = "SP_SP"
    orders["valid_base"] = True
    orders["handling_hours"] = (
        (orders["carrier_at"] - orders["approved_at"]).dt.total_seconds() / 3600
    ).where(lambda s: s >= 0)
    memberships = orders[
        ["order_id", "primary_seller_id", "route", "valid_base", "approved_at",
         "carrier_at", "estimated_end", "delivered_at"]
    ].copy()
    memberships["seller_id"] = "S"
    return orders, memberships


def test_approval_features_use_only_prior_events_and_60_day_open_window():
    orders, memberships = _objects()
    out = features.add_causal_features(orders, memberships).set_index("order_id")
    q = out.loc["Q"]
    assert q["seller_awaiting_handoff_60d"] == 2  # Q itself + OPEN_RECENT
    assert q["seller_overdue_open_60d"] == 1
    # LATE_3 plus OPEN_RECENT (missed its deadline but still undelivered).
    assert q["seller_late_count_7d"] == 2
    assert q["seller_late_rate_7d"] == 1.0
    assert q["seller_late_count_30d"] == 3
    assert q["seller_late_rate_30d"] == 2 / 3
    assert q["route_late_count_7d"] == 2

    # A future outcome cannot change Q's as-of-approval features.
    changed = orders.copy()
    mask = changed["order_id"] == "HANDED"
    changed.loc[mask, "delivered_at"] = pd.Timestamp("2025-03-10")
    out2 = features.add_causal_features(changed, memberships).set_index("order_id")
    assert (out2.loc["Q", features.NEW_NUMERIC].to_numpy()
            == q[features.NEW_NUMERIC].to_numpy()).all()


def test_handoff_eligibility_rejects_early_and_late_handoffs():
    t = pd.Timestamp("2025-03-01 12:00:00")
    frame = pd.DataFrame({
        "order_id": ["ok", "early", "after_due"],
        "valid_base": [True, True, True],
        "approved_at": [t, t, t],
        "carrier_at": [
            t + pd.Timedelta(hours=2),
            t - pd.Timedelta(hours=2),
            t + pd.Timedelta(days=6),
        ],
        "estimated_end": [t + pd.Timedelta(days=5)] * 3,
    })
    assert features.handoff_eligible(frame).tolist() == [True, False, False]
