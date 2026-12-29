from pathlib import Path

import pandas as pd
import pytest

from app.order_map import (
    COUNTRY_CENTERS,
    OrderMapDataError,
    load_order_map_data,
)

COLUMNS = [
    "Order Id",
    "Latitude",
    "Longitude",
    "Order Country",
    "Shipping Mode",
    "Days for shipment (scheduled)",
    "Customer Email",
    "Late_delivery_risk",
]


def write_orders_csv(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        path, index=False, encoding="latin-1"
    )
    return path


def test_load_order_map_data_prepares_mapped_order_sample(tmp_path):
    csv_path = write_orders_csv(
        tmp_path / "orders.csv",
        [
            {
                "Order Id": 101,
                "Latitude": 18.25,
                "Longitude": -66.03,
                "Order Country": "Francia",
                "Shipping Mode": "Standard Class",
                "Days for shipment (scheduled)": 4,
                "Customer Email": "secret@example.com",
                "Late_delivery_risk": 1,
            },
            {
                # Same order repeated for another item: must stay one row.
                "Order Id": 101,
                "Latitude": 18.25,
                "Longitude": -66.03,
                "Order Country": "Francia",
                "Shipping Mode": "Standard Class",
                "Days for shipment (scheduled)": 4,
                "Customer Email": "secret@example.com",
                "Late_delivery_risk": 1,
            },
            {
                "Order Id": 102,
                "Latitude": 18.30,
                "Longitude": -66.10,
                "Order Country": "Estados Unidos",
                "Shipping Mode": "First Class",
                "Days for shipment (scheduled)": 1,
                "Customer Email": "other@example.com",
                "Late_delivery_risk": 0,
            },
            {
                "Order Id": 103,
                "Latitude": 18.40,
                "Longitude": -66.20,
                "Order Country": "Unknownland",
                "Shipping Mode": "Same Day",
                "Days for shipment (scheduled)": 0,
                "Customer Email": "unmapped@example.com",
                "Late_delivery_risk": 0,
            },
        ],
    )

    data = load_order_map_data(csv_path, sample_size=10, seed=42)

    assert data.total_orders == 3
    assert data.mapped_orders == 2
    assert data.left_out_orders == 1
    assert data.left_out_pct == pytest.approx(100.0 / 3.0)
    assert data.orders["order_id"].tolist() == ["101", "102"]
    assert set(data.orders["destination_country"]) == {"Francia", "Estados Unidos"}
    assert "Customer Email" not in data.orders.columns
    assert "Late_delivery_risk" not in data.orders.columns

    france = data.orders.set_index("order_id").loc["101"]
    assert france["start_lat"] == pytest.approx(18.25)
    assert france["start_lon"] == pytest.approx(-66.03)
    assert france["dest_lat"] == pytest.approx(COUNTRY_CENTERS["Francia"][0])
    assert france["dest_lon"] == pytest.approx(COUNTRY_CENTERS["Francia"][1])
    assert france["shipping_mode"] == "Standard Class"
    assert france["scheduled_days"] == pytest.approx(4)


def test_load_order_map_data_caps_sample_at_200_deterministically(tmp_path):
    rows = [
        {
            "Order Id": order_id,
            "Latitude": 18.0 + order_id / 10000.0,
            "Longitude": -66.0,
            "Order Country": "Francia" if order_id % 2 else "Estados Unidos",
            "Shipping Mode": "Standard Class",
            "Days for shipment (scheduled)": 3,
            "Customer Email": f"user{order_id}@example.com",
            "Late_delivery_risk": 0,
        }
        for order_id in range(1, 301)
    ]
    csv_path = write_orders_csv(tmp_path / "orders.csv", rows)

    first = load_order_map_data(csv_path, seed=42)
    second = load_order_map_data(csv_path, seed=42)

    assert first.total_orders == 300
    assert first.mapped_orders == 300
    assert first.left_out_orders == 0
    assert first.left_out_pct == 0.0
    assert len(first.orders) == 200
    assert first.orders["order_id"].is_unique
    assert set(first.orders["destination_country"]) <= set(COUNTRY_CENTERS)
    pd.testing.assert_frame_equal(first.orders, second.orders)


def test_load_order_map_data_reports_missing_file_and_missing_column(tmp_path):
    with pytest.raises(OrderMapDataError, match="not found"):
        load_order_map_data(tmp_path / "missing.csv")

    bad_path = tmp_path / "bad.csv"
    pd.DataFrame(
        [
            {
                "Order Id": 1,
                "Longitude": -66.0,
                "Order Country": "Francia",
                "Shipping Mode": "Standard Class",
                "Days for shipment (scheduled)": 4,
            }
        ]
    ).to_csv(bad_path, index=False)
    with pytest.raises(OrderMapDataError, match="Could not read"):
        load_order_map_data(bad_path)
