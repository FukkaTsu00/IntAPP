import pandas as pd

from retard.data import filter_outcomes_known_before, load_orders


def _write_orders(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_orders_target_by_day_and_no_leakage(tmp_path):
    orders = [
        {
            "order_id": "o1",
            "customer_id": "c1",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 10:00:00",
            "order_approved_at": "2020-01-01 10:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-10 18:00:00",
            "order_estimated_delivery_date": "2020-01-10 00:00:00",
        },
        {
            "order_id": "o2",
            "customer_id": "c2",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 11:00:00",
            "order_approved_at": "2020-01-01 11:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-11 08:00:00",
            "order_estimated_delivery_date": "2020-01-10 00:00:00",
        },
        {
            "order_id": "o3",
            "customer_id": "c3",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 12:00:00",
            "order_approved_at": "2020-01-01 12:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-09 08:00:00",
            "order_estimated_delivery_date": "2020-01-10 00:00:00",
        },
        {
            "order_id": "o4",
            "customer_id": "c4",
            "order_status": "canceled",
            "order_purchase_timestamp": "2020-01-01 13:00:00",
            "order_approved_at": "2020-01-01 13:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-12 08:00:00",
            "order_estimated_delivery_date": "2020-01-10 00:00:00",
        },
        {
            "order_id": "o5",
            "customer_id": "c5",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 14:00:00",
            "order_approved_at": "2020-01-01 14:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": None,
            "order_estimated_delivery_date": "2020-01-10 00:00:00",
        },
    ]
    _write_orders(tmp_path / "olist_orders_dataset.csv", orders)

    out = load_orders(tmp_path)

    assert out["order_id"].tolist() == ["o1", "o2", "o3"]
    assert out["retard"].tolist() == [0, 1, 0]
    for forbidden in (
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_status",
        "outcome_available_ts",
    ):
        assert forbidden not in out.columns


def test_load_orders_can_expose_outcome_availability_for_history(tmp_path):
    rows = [
        {
            "order_id": "o1",
            "customer_id": "c1",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 10:00:00",
            "order_approved_at": "2020-01-01 10:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-10 18:00:00",
            "order_estimated_delivery_date": "2020-01-09 00:00:00",
        }
    ]
    _write_orders(tmp_path / "olist_orders_dataset.csv", rows)
    out = load_orders(tmp_path, include_outcome_time=True)
    assert "outcome_available_ts" in out.columns
    assert pd.Timestamp(out.loc[0, "outcome_available_ts"]) == pd.Timestamp(
        "2020-01-10 18:00:00"
    )


def test_filter_outcomes_known_before_is_strict_and_drops_missing():
    df = pd.DataFrame(
        {
            "order_id": ["a", "b", "c", "d"],
            "outcome_available_ts": pd.to_datetime(
                ["2020-01-01 10:00", "2020-01-02 10:00", None, "2020-01-03 00:00"],
                format="mixed",
            ),
        }
    )
    cutoff = pd.Timestamp("2020-01-02 10:00")
    out = filter_outcomes_known_before(df, cutoff)
    assert out["order_id"].tolist() == ["a"]
