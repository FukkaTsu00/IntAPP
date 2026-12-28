"""Streamlit viewer for late-delivery risk scores."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app import model
from app.data import (
    RISK_QUEUE_COLUMNS,
    build_risk_queue,
    load_demo_data,
    main_feature_table,
    risk_queue_csv,
    score_orders,
)
from app.upload import MissingColumnsError, UploadError, score_uploaded_table

PLACEHOLDER_BANNER = "PLACEHOLDER MODEL: scores are not real predictions"
PAGES = ["Risk queue", "Order detail", "Upload"]


def _show_demo_source(demo) -> None:
    if demo.synthetic:
        st.warning(f"SYNTHETIC DEMO DATA - {demo.fallback_reason}")
    else:
        st.caption(f"Demo data: {demo.source_label}. Validation split only.")


def _render_risk_queue(demo) -> None:
    st.header("Risk queue")
    _show_demo_source(demo)

    scores = score_orders(demo.orders, demo.feature_columns)
    scored = demo.orders[["order_id", "order_approved_at", "customer_state"]].copy()
    scored["risk_score"] = scores

    min_date = scored["order_approved_at"].min().date()
    max_date = scored["order_approved_at"].max().date()
    states = sorted(scored["customer_state"].unique().tolist())

    date_from_col, date_to_col, state_col = st.columns(3)
    with date_from_col:
        start_date = st.date_input(
            "Approved from",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key="queue_start_date",
        )
    with date_to_col:
        end_date = st.date_input(
            "Approved to",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="queue_end_date",
        )
    with state_col:
        selected_states = st.multiselect(
            "Customer state",
            options=states,
            default=[],
            placeholder="All states",
            key="queue_states",
        )

    threshold = st.slider(
        "Risk score threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.01,
        format="%.2f",
        key="queue_threshold",
    )
    if start_date > end_date:
        st.error("'Approved from' must be on or before 'Approved to'.")
        return

    flagged, matching_count = build_risk_queue(
        scored, start_date, end_date, selected_states, threshold
    )
    flagged_col, matching_col = st.columns(2)
    flagged_col.metric("Flagged orders", len(flagged))
    matching_col.metric("Matching filters", matching_count)
    st.caption(
        f"Flagged means risk score >= {threshold:.2f}. Orders are sorted by "
        "risk score, highest first."
    )

    display = flagged.loc[:, RISK_QUEUE_COLUMNS]
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "order_id": "Order ID",
            "order_approved_at": st.column_config.DatetimeColumn(
                "Approved at", format="YYYY-MM-DD HH:mm"
            ),
            "customer_state": "Customer state",
            "risk_score": st.column_config.NumberColumn(
                "Risk score", format="%.3f"
            ),
        },
    )
    if flagged.empty:
        st.info("No orders meet the current filters and threshold.")

    filename = "synthetic_risk_queue.csv" if demo.synthetic else "risk_queue.csv"
    st.download_button(
        "Download flagged orders (CSV)",
        data=risk_queue_csv(flagged),
        file_name=filename,
        mime="text/csv",
        disabled=flagged.empty,
    )


def _render_order_detail(demo) -> None:
    st.header("Order detail")
    _show_demo_source(demo)

    scores = score_orders(demo.orders, demo.feature_columns)
    detail = demo.orders.copy()
    detail["risk_score"] = scores
    detail = detail.sort_values(
        ["risk_score", "order_id"], ascending=[False, True], kind="mergesort"
    )
    order_ids = detail["order_id"].tolist()
    selected_order_id = st.selectbox("Order ID", options=order_ids, index=0)
    row = detail.loc[detail["order_id"] == selected_order_id].iloc[0]

    score_col, date_col, state_col = st.columns(3)
    score_col.metric("Risk score", f"{row['risk_score']:.3f}")
    date_col.metric("Approved at", row["order_approved_at"].strftime("%Y-%m-%d %H:%M"))
    state_col.metric("Customer state", str(row["customer_state"]))

    st.caption(
        "Input features are shown for context only, not as explanations of the "
        "score. The placeholder score depends only on order_id."
    )
    st.dataframe(
        main_feature_table(row, demo.feature_columns),
        hide_index=True,
        width="stretch",
        column_config={"feature": "Feature", "value": "Value"},
    )


def _render_upload(demo) -> None:
    st.header("Upload prepared features")
    st.caption(
        "Required: order_id plus "
        f"{len(demo.feature_columns)} prepared feature columns from the data "
        "dictionary. Accepted formats: CSV or Parquet."
    )
    uploaded = st.file_uploader("Upload CSV or Parquet", type=["csv", "parquet"])
    if uploaded is None:
        return
    try:
        result = score_uploaded_table(
            uploaded, uploaded.name, demo.feature_columns
        )
    except MissingColumnsError as exc:
        st.error(str(exc))
    except UploadError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Could not score this file: {exc}")
    else:
        st.success(f"Scored {len(result)} orders.")
        st.caption(
            "Only order_id and risk score are shown. Extra input columns, "
            "including outcomes, are not passed to the model."
        )
        st.dataframe(
            result,
            hide_index=True,
            width="stretch",
            column_config={
                "order_id": "Order ID",
                "risk_score": st.column_config.NumberColumn(
                    "Risk score", format="%.3f"
                ),
            },
        )


def main() -> None:
    st.set_page_config(page_title="Late Delivery Risk", layout="wide")
    if getattr(model, "IS_PLACEHOLDER", False):
        st.warning(PLACEHOLDER_BANNER)

    page = st.sidebar.radio("Page", PAGES)
    demo = load_demo_data()

    if page == "Risk queue":
        _render_risk_queue(demo)
    elif page == "Order detail":
        _render_order_detail(demo)
    else:
        _render_upload(demo)


if __name__ == "__main__":
    main()
