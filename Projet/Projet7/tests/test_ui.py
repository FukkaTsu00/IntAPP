import io

import pytest

from retard.contract import FEATURE_COLUMNS
from ui.app import (
    load_orders,
    orders_to_csv,
    parse_orders_csv,
    score_orders,
)

CSV_HEADER = ",".join(FEATURE_COLUMNS)


class FakePredictor:
    def predict_batch(self, orders):
        n = len(orders)
        k = max(1, (n + 9) // 10)
        ordered = sorted(
            range(n), key=lambda i: (-orders[i]["distance_km"], i)
        )
        return [
            {
                "index": int(index),
                "rank": rank,
                "probability": float(orders[index]["distance_km"] / 1000.0),
                "alert": rank <= k,
            }
            for rank, index in enumerate(ordered, start=1)
        ]


def _csv_row(**overrides):
    row = {
        "promised_days": 12,
        "purchase_weekday": 2,
        "purchase_month": 5,
        "distance_km": 50.0,
        "weight_g": 800,
        "volume_cm3": 3000,
        "price": 120.0,
        "freight_value": 25.0,
        "category": "toys",
        "seller_past_orders": 10,
        "seller_past_late_rate": 0.1,
    }
    row.update(overrides)
    return ",".join(str(row[col]) for col in FEATURE_COLUMNS)


def test_load_orders_from_example_file():
    orders = load_orders()
    assert len(orders) == 5
    assert "distance_km" in orders[0]


def test_score_orders_sorted_with_top_ten_percent_alert():
    orders = [{"distance_km": float(10 * i)} for i in range(1, 21)]
    rows = score_orders(FakePredictor(), orders)
    assert len(rows) == 20
    assert [row["rang"] for row in rows] == list(range(1, 21))
    assert rows[0]["index"] == 19
    assert rows[0]["alerte"] == "OUI"
    assert sum(1 for row in rows if row["alerte"] == "OUI") == 2
    assert rows[0]["probabilite"] == 0.2


def test_score_orders_empty():
    assert score_orders(FakePredictor(), []) == []


def test_parse_orders_csv_from_text():
    text = "\n".join(
        [
            CSV_HEADER,
            _csv_row(distance_km=10),
            _csv_row(distance_km=20, category=" Bed_Bath_Table "),
            "",
        ]
    )
    orders = parse_orders_csv(text)
    assert len(orders) == 2
    assert orders[0]["purchase_month"] == 5
    assert orders[0]["seller_past_orders"] == 10
    assert isinstance(orders[0]["purchase_weekday"], int)
    assert orders[1]["category"] == "bed_bath_table"


def test_parse_orders_csv_from_uploaded_bytes_and_semicolon():
    text = ";".join(FEATURE_COLUMNS) + "\n" + ";".join(
        [
            "12",
            "2",
            "5",
            "50",
            "800",
            "3000",
            "120",
            "25",
            "toys",
            "10",
            "0.1",
        ]
    )
    source = io.BytesIO(("\ufeff" + text).encode("utf-8"))
    orders = parse_orders_csv(source)
    assert len(orders) == 1
    assert orders[0]["distance_km"] == 50.0


def test_parse_orders_csv_ignores_extra_columns_and_blank_lines():
    text = (
        "order_id," + CSV_HEADER + "\n"
        "abc-1," + _csv_row() + "\n"
        ",\n"
    )
    orders = parse_orders_csv(text)
    assert len(orders) == 1
    assert "order_id" not in orders[0]


def test_parse_orders_csv_missing_columns():
    text = "promised_days,distance_km\n12,50\n"
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        parse_orders_csv(text)


def test_parse_orders_csv_empty():
    with pytest.raises(ValueError, match="vide"):
        parse_orders_csv("   \n")


def test_parse_orders_csv_invalid_numeric():
    text = CSV_HEADER + "\n" + _csv_row(distance_km="abc") + "\n"
    with pytest.raises(ValueError, match="numérique invalide"):
        parse_orders_csv(text)


def test_parse_orders_csv_out_of_bounds():
    text = CSV_HEADER + "\n" + _csv_row(purchase_month=13) + "\n"
    with pytest.raises(ValueError, match="hors bornes"):
        parse_orders_csv(text)
    text = CSV_HEADER + "\n" + _csv_row(seller_past_late_rate=1.5) + "\n"
    with pytest.raises(ValueError, match="hors bornes"):
        parse_orders_csv(text)


def test_orders_to_csv_roundtrip():
    sample = load_orders()
    text = orders_to_csv(sample)
    parsed = parse_orders_csv(text)
    assert len(parsed) == len(sample)
    assert parsed[0]["category"] == sample[0]["category"]
    assert parsed[0]["purchase_month"] == sample[0]["purchase_month"]
