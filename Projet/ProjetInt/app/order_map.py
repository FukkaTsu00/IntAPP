"""DataCo order map: approximate arcs from order coordinates to country centers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "DataCo" / "DataCoSupplyChainDataset.csv"

REQUIRED_COLUMNS = (
    "Order Id",
    "Latitude",
    "Longitude",
    "Order Country",
    "Shipping Mode",
    "Days for shipment (scheduled)",
)
SAMPLE_SIZE = 200
SAMPLE_SEED = 42

# Approximate country centers for the 30 most frequent Order Country values.
# They cover about 83.5% of unique orders in the DataCo dataset.
COUNTRY_CENTERS: dict[str, tuple[float, float]] = {
    "Estados Unidos": (39.83, -98.58),
    "Francia": (46.23, 2.21),
    "México": (23.63, -102.55),
    "Australia": (-25.27, 133.78),
    "Alemania": (51.17, 10.45),
    "Reino Unido": (55.38, -3.44),
    "Brasil": (-14.24, -51.93),
    "China": (35.86, 104.20),
    "India": (20.59, 78.96),
    "Indonesia": (-0.79, 113.92),
    "Italia": (41.87, 12.57),
    "España": (40.46, -3.75),
    "República Dominicana": (18.74, -70.16),
    "El Salvador": (13.79, -88.90),
    "Cuba": (21.52, -77.78),
    "Honduras": (15.20, -86.24),
    "Turquía": (38.96, 35.24),
    "Nicaragua": (12.87, -85.21),
    "Filipinas": (12.88, 121.77),
    "Guatemala": (15.78, -90.23),
    "Nigeria": (9.08, 8.68),
    "Países Bajos": (52.13, 5.29),
    "Panamá": (8.54, -80.78),
    "Argentina": (-38.42, -63.62),
    "Colombia": (4.57, -74.30),
    "Nueva Zelanda": (-40.90, 174.89),
    "Austria": (47.52, 14.55),
    "Irán": (32.43, 53.69),
    "Tailandia": (15.87, 100.99),
    "Egipto": (26.82, 30.80),
}


class OrderMapDataError(ValueError):
    """The DataCo CSV is missing, unreadable, or lacks required columns."""


@dataclass(frozen=True)
class OrderMapData:
    orders: pd.DataFrame
    total_orders: int
    mapped_orders: int
    left_out_orders: int
    left_out_pct: float


def load_order_map_data(
    csv_path: Path | str = DEFAULT_CSV_PATH,
    *,
    country_centers: dict[str, tuple[float, float]] | None = None,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> OrderMapData:
    """Load a deterministic random sample of mapped DataCo orders."""
    path = Path(csv_path)
    if not path.is_file():
        raise OrderMapDataError(f"DataCo CSV not found: {path}")

    try:
        frame = pd.read_csv(
            path,
            encoding="latin-1",
            usecols=list(REQUIRED_COLUMNS),
            dtype={"Order Id": str},
        )
    except (
        ValueError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise OrderMapDataError(f"Could not read DataCo CSV: {exc}") from exc

    frame["Order Id"] = frame["Order Id"].astype(str).str.strip()
    frame["Order Country"] = frame["Order Country"].astype(str).str.strip()
    orders = frame.drop_duplicates(subset=["Order Id"], keep="first").copy()
    total_orders = len(orders)

    centers = COUNTRY_CENTERS if country_centers is None else country_centers
    merged = orders.loc[orders["Order Country"].isin(centers)].copy()
    mapped_orders = len(merged)
    left_out_orders = total_orders - mapped_orders
    left_out_pct = (
        left_out_orders / total_orders * 100.0 if total_orders else 0.0
    )

    merged["start_lat"] = pd.to_numeric(merged["Latitude"], errors="coerce")
    merged["start_lon"] = pd.to_numeric(merged["Longitude"], errors="coerce")
    merged["scheduled_days"] = pd.to_numeric(
        merged["Days for shipment (scheduled)"], errors="coerce"
    )
    merged["shipping_mode"] = merged["Shipping Mode"].astype(str).str.strip()
    merged["destination_country"] = merged["Order Country"]
    centers_by_country = merged["destination_country"].map(centers)
    merged["dest_lat"] = centers_by_country.map(lambda point: point[0])
    merged["dest_lon"] = centers_by_country.map(lambda point: point[1])
    merged = merged.dropna(
        subset=[
            "start_lat",
            "start_lon",
            "dest_lat",
            "dest_lon",
            "scheduled_days",
        ]
    )

    sample_n = min(max(sample_size, 0), len(merged))
    if sample_n:
        merged = merged.sample(n=sample_n, random_state=seed)

    sampled = merged.loc[
        :,
        [
            "Order Id",
            "start_lat",
            "start_lon",
            "dest_lat",
            "dest_lon",
            "destination_country",
            "shipping_mode",
            "scheduled_days",
        ],
    ].rename(columns={"Order Id": "order_id"})
    sampled = sampled.sort_values("order_id", kind="mergesort").reset_index(
        drop=True
    )
    return OrderMapData(
        orders=sampled,
        total_orders=total_orders,
        mapped_orders=mapped_orders,
        left_out_orders=left_out_orders,
        left_out_pct=left_out_pct,
    )


def render_order_map_page(csv_path: Path | str = DEFAULT_CSV_PATH) -> None:
    """Render the Order map page in Streamlit."""
    import pydeck as pdk
    import streamlit as st

    st.header("Order map")
    try:
        data = load_order_map_data(csv_path)
    except OrderMapDataError as exc:
        st.warning(str(exc))
        return

    if data.orders.empty:
        st.info(
            "No mapped orders are available. "
            f"Left out: {data.left_out_orders:,} orders "
            f"({data.left_out_pct:.1f}%)."
        )
        return

    selected_id = st.selectbox(
        "Order ID",
        options=data.orders["order_id"].tolist(),
        key="order_map_order_id",
    )
    row = data.orders.loc[data.orders["order_id"] == selected_id].iloc[0]

    arc_frame = pd.DataFrame(
        [
            {
                "start_lat": row["start_lat"],
                "start_lon": row["start_lon"],
                "dest_lat": row["dest_lat"],
                "dest_lon": row["dest_lon"],
                "destination_country": row["destination_country"],
            }
        ]
    )
    deck = pdk.Deck(
        layers=[
            pdk.Layer(
                "ArcLayer",
                data=arc_frame,
                get_source_position=["start_lon", "start_lat"],
                get_target_position=["dest_lon", "dest_lat"],
                get_source_color=[0, 120, 255, 200],
                get_target_color=[255, 80, 80, 200],
                get_width=2,
                pickable=True,
                auto_highlight=True,
            )
        ],
        initial_view_state=pdk.ViewState(
            latitude=(row["start_lat"] + row["dest_lat"]) / 2,
            longitude=(row["start_lon"] + row["dest_lon"]) / 2,
            zoom=1,
            pitch=0,
        ),
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={"text": "{destination_country}"},
    )
    st.pydeck_chart(deck)

    country_col, mode_col, days_col = st.columns(3)
    country_col.metric("Destination country", str(row["destination_country"]))
    mode_col.metric("Shipping mode", str(row["shipping_mode"]))
    days_value = row["scheduled_days"]
    days_label = (
        str(int(days_value))
        if float(days_value).is_integer()
        else f"{days_value:g}"
    )
    days_col.metric("Scheduled shipping days", days_label)

    st.caption("Approximate line, not the actual delivery route")
    st.caption(
        f"Random sample of {len(data.orders)} mapped orders "
        f"({data.mapped_orders:,} mapped of {data.total_orders:,} unique orders). "
        f"Left out: {data.left_out_orders:,} orders "
        f"({data.left_out_pct:.1f}%) with an unmapped destination country."
    )
