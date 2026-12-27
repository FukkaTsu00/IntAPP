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
            "order_id": "late_o1",
            "customer_id": "c1",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 10:00:00",
            "order_approved_at": "2020-01-01 10:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-10 18:00:00",
            "order_estimated_delivery_date": "2020-01-09 00:00:00",
        },
        {
            "order_id": "ontime_o2",
            "customer_id": "c2",
            "order_status": "delivered",
            "order_purchase_timestamp": "2020-01-01 11:00:00",
            "order_approved_at": "2020-01-01 11:05:00",
            "order_delivered_carrier_date": "2020-01-02 09:00:00",
            "order_delivered_customer_date": "2020-01-08 18:00:00",
            "order_estimated_delivery_date": "2020-01-09 00:00:00",
        },
    ]
    _write_orders(tmp_path / "olist_orders_dataset.csv", rows)
    out = load_orders(tmp_path, include_outcome_time=True).set_index("order_id")
    assert "outcome_available_ts" in out.columns
    # Retard : l'issue est connue dès le lendemain de la date estimée, pas à
    # la livraison réelle (10 janvier).
    assert out.loc["late_o1", "retard"] == 1
    assert pd.Timestamp(out.loc["late_o1", "outcome_available_ts"]) == pd.Timestamp(
        "2020-01-10 00:00:00"
    )
    # À l'heure : l'issue est connue à la livraison effective.
    assert out.loc["ontime_o2", "retard"] == 0
    assert pd.Timestamp(out.loc["ontime_o2", "outcome_available_ts"]) == pd.Timestamp(
        "2020-01-08 18:00:00"
    )


def test_filter_outcomes_known_before_uses_estimated_date_not_outcome():
    df = pd.DataFrame(
        {
            "order_id": ["a", "b", "c", "d"],
            "order_estimated_delivery_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", None, "2020-01-03"], format="mixed"
            ),
            "outcome_available_ts": pd.to_datetime(
                ["2020-01-02 10:00", "2020-01-05 10:00", "2020-01-01 10:00", "2020-01-03 10:00"],
                format="mixed",
            ),
            "retard": [1, 0, 0, 0],
        }
    )
    cutoff = pd.Timestamp("2020-01-02 09:00")
    out = filter_outcomes_known_before(df, cutoff)
    assert out["order_id"].tolist() == ["a"]


def test_filter_keeps_late_order_undelivered_at_cutoff_with_passed_estimate():
    """Un retard livré après le cutoff reste dans le train si sa date estimée est passée."""
    df = pd.DataFrame(
        {
            "order_id": ["late_in_transit", "on_time", "delivered_early_but_promised_late"],
            "order_estimated_delivery_date": pd.to_datetime(
                ["2020-01-05", "2020-01-09", "2020-01-12"]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                ["2020-01-20 10:00", "2020-01-08 15:00", "2020-01-11 10:00"]
            ),
            "outcome_available_ts": pd.to_datetime(
                ["2020-01-06 00:00", "2020-01-08 15:00", "2020-01-11 10:00"]
            ),
            "retard": [1, 0, 0],
        }
    )
    cutoff = pd.Timestamp("2020-01-10 09:00")
    out = filter_outcomes_known_before(df, cutoff)
    # Le retard n'était pas encore livré au cutoff (livraison le 20) mais sa
    # date estimée (5) est passée : le label est connu et la ligne reste.
    # La dernière ligne, estimée après le cutoff, est exclue même si elle a
    # été livrée avant : le filtre ne dépend pas de l'issue.
    assert out["order_id"].tolist() == ["late_in_transit", "on_time"]
    assert out["retard"].tolist() == [1, 0]
