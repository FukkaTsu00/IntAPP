"""Streamlit viewer for late-delivery risk scores."""

from __future__ import annotations

import math
import sys
from datetime import date, datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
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
from app.security import (
    LoginThrottle,
    UiSettings,
    load_ui_settings,
    verify_credentials,
)
from app.ui_services import (
    PredictionClientError,
    load_contract_schema,
    request_prediction,
)
from app.order_map import render_order_map_page
from app.upload import MissingColumnsError, UploadError, score_uploaded_table

PLACEHOLDER_BANNER = "PLACEHOLDER MODEL: scores are not real predictions"
PAGES = ["Risk queue", "Order detail", "Upload", "Score order", "Order map"]
_LOGIN_THROTTLE = LoginThrottle(max_failures=5, lockout_seconds=300)
_LOGIN_KEY = "ui"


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
        "score. Scores come from the real approval-time model and depend on the "
        "order's input features."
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


def _login_locked_message(retry_after: float) -> str:
    seconds = max(1, int(math.ceil(retry_after)))
    if seconds < 60:
        return f"Too many failed login attempts. Try again in {seconds} seconds."
    minutes = max(1, int(math.ceil(seconds / 60)))
    return f"Too many failed login attempts. Try again in about {minutes} minute(s)."


def _render_login(settings: UiSettings) -> bool:
    st.title("Late-delivery risk viewer")
    st.caption("Sign in to continue.")
    with st.form("login_form"):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input(
            "Password", type="password", autocomplete="current-password"
        )
        submitted = st.form_submit_button("Log in")

    locked, retry_after = _LOGIN_THROTTLE.status(_LOGIN_KEY)
    if locked:
        st.error(_login_locked_message(retry_after))
        return False
    if submitted:
        if verify_credentials(settings, username.strip(), password):
            _LOGIN_THROTTLE.reset(_LOGIN_KEY)
            st.session_state["authenticated"] = True
            st.session_state["username"] = settings.username
            st.rerun()
        locked_now, retry = _LOGIN_THROTTLE.record_failure(_LOGIN_KEY)
        if locked_now:
            st.error(_login_locked_message(retry))
        else:
            st.error("Invalid username or password.")
    return False


def _option_index(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


def _clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _items_from_editor(frame: pd.DataFrame) -> list[dict]:
    if frame is None or len(frame) == 0:
        raise ValueError("Add at least one item.")
    items: list[dict] = []
    for row_number, row in frame.iterrows():
        category = _clean_text(row.get("category"))
        department = _clean_text(row.get("department"))
        if not category or not department:
            raise ValueError(
                f"Item {row_number + 1}: category and department are required."
            )
        try:
            quantity_value = float(row.get("quantity"))
            total_value = float(row.get("total"))
            discount_value = float(row.get("discount_rate"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Item {row_number + 1}: quantity, total and discount rate must be numeric."
            ) from exc
        if not all(
            math.isfinite(value)
            for value in (quantity_value, total_value, discount_value)
        ):
            raise ValueError(
                f"Item {row_number + 1}: quantity, total and discount rate must be finite."
            )
        if not quantity_value.is_integer() or quantity_value < 1:
            raise ValueError(
                f"Item {row_number + 1}: quantity must be a whole number >= 1."
            )
        items.append(
            {
                "category": category,
                "department": department,
                "quantity": int(quantity_value),
                "total": total_value,
                "discount_rate": discount_value,
            }
        )
    return items


def _render_score_order(settings: UiSettings) -> None:
    st.header("Score order")
    st.caption(
        "Score one order with the trained DataCo model. The request is sent from "
        "the Streamlit server to the prediction API."
    )
    schema = load_contract_schema(settings.model_dir)
    fixed = schema["fixed_enums"]

    with st.form("score_order_form"):
        date_col, time_col = st.columns(2)
        with date_col:
            order_date = st.date_input("Order date", value=date(2017, 1, 15))
        with time_col:
            order_time = st.time_input("Order time", value=time(14, 30))

        ship_col, pay_col = st.columns(2)
        with ship_col:
            shipping_mode = st.selectbox(
                "Shipping mode", options=fixed["shipping_mode"]["values"]
            )
        with pay_col:
            payment_options = fixed["payment_type"]["values"]
            payment_type = st.selectbox(
                "Payment type",
                options=payment_options,
                index=_option_index(payment_options, "DEBIT"),
            )

        market_col, segment_col = st.columns(2)
        with market_col:
            market_options = fixed["market"]["values"]
            market = st.selectbox(
                "Market",
                options=market_options,
                index=_option_index(market_options, "LATAM"),
            )
        with segment_col:
            customer_segment = st.selectbox(
                "Customer segment", options=fixed["customer_segment"]["values"]
            )

        region_col, country_col = st.columns(2)
        with region_col:
            destination_region = st.text_input("Destination region", value="Caribbean")
        with country_col:
            destination_country = st.text_input(
                "Destination country", value="Dominican Republic"
            )
        state_col, city_col = st.columns(2)
        with state_col:
            destination_state = st.text_input(
                "Destination state", value="Santo Domingo"
            )
        with city_col:
            destination_city = st.text_input("Destination city", value="Santo Domingo")
        customer_state = st.text_input("Customer state", value="Santo Domingo")

        st.subheader("Items")
        default_items = pd.DataFrame(
            [
                {
                    "category": "Electronics",
                    "department": "Fan Shop",
                    "quantity": 1,
                    "total": 159.99,
                    "discount_rate": 0.10,
                }
            ]
        )
        items_frame = st.data_editor(
            default_items,
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "category": st.column_config.TextColumn("Category", required=True),
                "department": st.column_config.TextColumn(
                    "Department", required=True
                ),
                "quantity": st.column_config.NumberColumn(
                    "Quantity", min_value=1, step=1, required=True
                ),
                "total": st.column_config.NumberColumn(
                    "Item total", min_value=0.0, step=1.0, required=True
                ),
                "discount_rate": st.column_config.NumberColumn(
                    "Discount rate",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    required=True,
                ),
            },
            key="score_order_items",
        )
        submitted = st.form_submit_button("Score order")

    if not submitted:
        return

    try:
        items = _items_from_editor(items_frame)
    except ValueError as exc:
        st.error(str(exc))
        return

    payload = {
        "order_date": datetime.combine(order_date, order_time).strftime(
            "%Y-%m-%dT%H:%M:%S"
        ),
        "shipping_mode": shipping_mode,
        "payment_type": payment_type,
        "market": market,
        "destination_region": destination_region,
        "destination_country": destination_country,
        "destination_state": destination_state,
        "destination_city": destination_city,
        "customer_segment": customer_segment,
        "customer_state": customer_state,
        "items": items,
    }
    with st.spinner("Scoring order..."):
        try:
            result = request_prediction(payload, settings)
        except PredictionClientError as exc:
            st.error(str(exc))
            return

    probability = float(result["late_probability"])
    threshold = float(result["threshold"])
    predicted_late = bool(result["predicted_late"])
    st.success("Order scored.")
    probability_col, decision_col, threshold_col = st.columns(3)
    probability_col.metric("Late probability", f"{probability:.3f}")
    decision_col.metric("Decision", "Late" if predicted_late else "On time")
    threshold_col.metric("Threshold", f"{threshold:.3f}")
    st.caption(f"Model version: {result['model_version']}")


def main() -> None:
    st.set_page_config(page_title="Late Delivery Risk", layout="wide")
    try:
        settings = load_ui_settings()
    except RuntimeError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()
        return

    if not st.session_state.get("authenticated"):
        if not _render_login(settings):
            return

    with st.sidebar:
        st.caption(f"Signed in as {st.session_state.get('username', '')}")
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()

    page = st.sidebar.radio("Page", PAGES)
    if page == "Order map":
        render_order_map_page()
        return
    if page == "Score order":
        _render_score_order(settings)
        return

    if getattr(model, "IS_PLACEHOLDER", False):
        st.warning(PLACEHOLDER_BANNER)

    demo = load_demo_data()
    if page == "Risk queue":
        _render_risk_queue(demo)
    elif page == "Order detail":
        _render_order_detail(demo)
    else:
        _render_upload(demo)


if __name__ == "__main__":
    main()
