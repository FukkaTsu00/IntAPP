"""Server-side BFF for the React UI: session login, page data, and prediction proxy."""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.concurrency import run_in_threadpool

from app.data import (
    RISK_QUEUE_COLUMNS,
    MissingColumnsError,
    build_risk_queue,
    load_demo_data,
    order_detail_features,
    order_score_table,
    risk_queue_csv,
)
from app.order_map import (
    DEFAULT_CSV_PATH as ORDER_MAP_CSV_PATH,
    OrderMapDataError,
    load_order_map_data,
)
from app.rag import (
    MAX_QUESTION_CHARS,
    RagError,
    answer_question,
    load_knowledge_base,
    load_rag_settings,
)
from app.security import (
    ConfigurationError,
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
from app.upload import UploadError, score_uploaded_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

SESSION_COOKIE = "ui_session"
SESSION_MAX_AGE_SECONDS = 8 * 3600
SESSION_SALT = "projetint-ui-session"
MIN_SESSION_SECRET_LENGTH = 32
UI_REQUEST_HEADER = "x-ui-request"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

_LOGIN_MAX_FAILURES = 5
_LOGIN_LOCKOUT_SECONDS = 300.0
_DATE_FORMAT = "%Y-%m-%d %H:%M"


@dataclass(frozen=True)
class WebSettings:
    ui: UiSettings
    session_secret: str
    cookie_secure: bool


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str
    password: str


class AssistantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=MAX_QUESTION_CHARS,
        ),
    ]


def _load_session_secret() -> str:
    secret = os.environ.get("UI_SESSION_SECRET", "").strip()
    if len(secret) < MIN_SESSION_SECRET_LENGTH:
        raise ConfigurationError(
            "UI_SESSION_SECRET must be at least "
            f"{MIN_SESSION_SECRET_LENGTH} characters."
        )
    return secret


def _cookie_secure_from_env() -> bool:
    raw = os.environ.get("UI_COOKIE_SECURE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def load_web_settings() -> WebSettings:
    return WebSettings(
        ui=load_ui_settings(),
        session_secret=_load_session_secret(),
        cookie_secure=_cookie_secure_from_env(),
    )


def _serializer(settings: WebSettings) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(settings.session_secret, salt=SESSION_SALT)


def _session_username(request: Request, settings: WebSettings) -> str | None:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    try:
        payload = _serializer(settings).loads(
            token, max_age=SESSION_MAX_AGE_SECONDS
        )
    except (BadSignature, SignatureExpired):
        return None
    if isinstance(payload, dict) and payload.get("u") == settings.ui.username:
        return str(payload["u"])
    return None


def _require_ui_request_header(request: Request) -> None:
    if request.headers.get(UI_REQUEST_HEADER) != "1":
        raise HTTPException(
            status_code=403, detail="Missing or invalid request header."
        )


def _require_session(request: Request) -> str:
    settings: WebSettings = request.app.state.settings
    username = _session_username(request, settings)
    if username is None:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return username


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _lockout_message(retry_after: float) -> str:
    seconds = max(1, int(math.ceil(retry_after)))
    if seconds < 60:
        return f"Too many failed login attempts. Try again in {seconds} seconds."
    minutes = max(1, int(math.ceil(seconds / 60)))
    return (
        f"Too many failed login attempts. Try again in about {minutes} minute(s)."
    )


def _too_many_attempts(retry_after: float) -> HTTPException:
    seconds = max(1, int(math.ceil(retry_after)))
    return HTTPException(
        status_code=429,
        detail=_lockout_message(retry_after),
        headers={"Retry-After": str(seconds)},
    )


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON."
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object."
        )
    return payload


def _prediction_error_status(message: str) -> int:
    if message.startswith("Invalid order") or (
        message == "The order payload failed validation."
    ):
        return 422
    if message == "Rate limit exceeded. Please try again shortly.":
        return 429
    if message == "The order payload is too large.":
        return 413
    if message == "Prediction service timed out. Please try again.":
        return 504
    return 502


def _format_date(value: Any) -> str:
    if hasattr(value, "strftime"):
        return value.strftime(_DATE_FORMAT)
    return str(value)


def _demo_source_payload(demo: Any) -> dict[str, Any]:
    return {
        "synthetic": bool(demo.synthetic),
        "source_label": str(demo.source_label),
        "fallback_reason": str(demo.fallback_reason),
    }


def _scored_orders(demo: Any) -> pd.DataFrame:
    return order_score_table(demo.items, demo.feature_columns)


def _serialize_risk_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in frame.loc[:, RISK_QUEUE_COLUMNS].iterrows():
        rows.append(
            {
                "order_id": str(row["order_id"]),
                "order_date": _format_date(row["order_date"]),
                "customer_state": str(row["customer_state"]),
                "risk_score": float(row["risk_score"]),
            }
        )
    return rows


def _compute_risk_queue(
    *,
    start: str | None,
    end: str | None,
    states: list[str] | None,
    threshold: float | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    demo = load_demo_data()
    resolved_threshold = float(
        demo.threshold if threshold is None else threshold
    )
    scored = _scored_orders(demo)
    min_date = scored["order_date"].min().date()
    max_date = scored["order_date"].max().date()
    state_options = sorted(
        scored["customer_state"].astype(str).unique().tolist()
    )

    try:
        start_date = date.fromisoformat(start) if start else min_date
        end_date = date.fromisoformat(end) if end else max_date
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="Dates must use YYYY-MM-DD format."
        ) from exc
    if start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="'Order date from' must be on or before 'Order date to'.",
        )

    flagged, matching_count = build_risk_queue(
        scored, start_date, end_date, states or [], resolved_threshold
    )
    flagged = flagged.loc[:, RISK_QUEUE_COLUMNS].reset_index(drop=True)
    csv_filename = (
        "synthetic_risk_queue.csv" if demo.synthetic else "risk_queue.csv"
    )
    payload = {
        **_demo_source_payload(demo),
        "min_date": min_date.isoformat(),
        "max_date": max_date.isoformat(),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "states": state_options,
        "threshold": resolved_threshold,
        "flagged_count": int(len(flagged)),
        "matching_count": int(matching_count),
        "rows": _serialize_risk_rows(flagged),
        "csv_filename": csv_filename,
    }
    return payload, flagged


def create_app() -> FastAPI:
    settings = load_web_settings()
    app = FastAPI(
        title="Late-delivery UI server",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.rag_settings = load_rag_settings()
    app.state.retriever = load_knowledge_base()
    app.state.login_throttle = LoginThrottle(
        max_failures=_LOGIN_MAX_FAILURES,
        lockout_seconds=_LOGIN_LOCKOUT_SECONDS,
    )

    @app.middleware("http")
    async def prevent_api_caching(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/ui/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/ui/api/session")
    async def session(request: Request) -> dict[str, Any]:
        username = _session_username(request, settings)
        return {"authenticated": username is not None, "username": username}

    @app.post(
        "/ui/api/login",
        dependencies=[Depends(_require_ui_request_header)],
    )
    async def login(request: Request, credentials: LoginRequest) -> JSONResponse:
        throttle: LoginThrottle = request.app.state.login_throttle
        key = _client_key(request)
        locked, retry_after = throttle.status(key)
        if locked:
            raise _too_many_attempts(retry_after)

        username = credentials.username.strip()
        if verify_credentials(settings.ui, username, credentials.password):
            throttle.reset(key)
            token = _serializer(settings).dumps({"u": settings.ui.username})
            response = JSONResponse({"username": settings.ui.username})
            response.set_cookie(
                SESSION_COOKIE,
                token,
                max_age=SESSION_MAX_AGE_SECONDS,
                httponly=True,
                secure=settings.cookie_secure,
                samesite="lax",
                path="/",
            )
            return response

        locked_now, retry = throttle.record_failure(key)
        if locked_now:
            raise _too_many_attempts(retry)
        raise HTTPException(
            status_code=401, detail="Invalid username or password."
        )

    @app.post(
        "/ui/api/logout",
        dependencies=[Depends(_require_ui_request_header)],
    )
    async def logout() -> JSONResponse:
        response = JSONResponse({"ok": True})
        response.delete_cookie(
            SESSION_COOKIE,
            path="/",
            httponly=True,
            secure=settings.cookie_secure,
            samesite="lax",
        )
        return response

    @app.get("/ui/api/score-order/options")
    async def score_order_options(
        _: str = Depends(_require_session),
    ) -> dict[str, Any]:
        try:
            schema = load_contract_schema(settings.ui.model_dir)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"fixed_enums": schema["fixed_enums"]}

    @app.post(
        "/ui/api/score-order/predict",
        dependencies=[Depends(_require_ui_request_header)],
    )
    async def score_order_predict(
        request: Request, _: str = Depends(_require_session)
    ) -> dict[str, Any]:
        payload = await _read_json_object(request)
        try:
            return request_prediction(payload, settings.ui)
        except PredictionClientError as exc:
            message = str(exc)
            raise HTTPException(
                status_code=_prediction_error_status(message), detail=message
            ) from exc

    @app.get("/ui/api/risk-queue")
    async def risk_queue(
        _: str = Depends(_require_session),
        start: str | None = Query(default=None),
        end: str | None = Query(default=None),
        states: list[str] | None = Query(default=None),
        threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> dict[str, Any]:
        payload, _flagged = _compute_risk_queue(
            start=start, end=end, states=states, threshold=threshold
        )
        return payload

    @app.get("/ui/api/risk-queue.csv")
    async def risk_queue_download(
        _: str = Depends(_require_session),
        start: str | None = Query(default=None),
        end: str | None = Query(default=None),
        states: list[str] | None = Query(default=None),
        threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> Response:
        payload, flagged = _compute_risk_queue(
            start=start, end=end, states=states, threshold=threshold
        )
        if flagged.empty:
            raise HTTPException(
                status_code=400, detail="No flagged orders to download."
            )
        return Response(
            content=risk_queue_csv(flagged),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{payload["csv_filename"]}"'
                )
            },
        )

    @app.get("/ui/api/orders")
    async def orders_list(
        _: str = Depends(_require_session),
    ) -> dict[str, Any]:
        demo = load_demo_data()
        scored = _scored_orders(demo)
        detail = scored.sort_values(
            ["risk_score", "order_id"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)
        return {
            **_demo_source_payload(demo),
            "orders": _serialize_risk_rows(detail),
        }

    @app.get("/ui/api/orders/{order_id}")
    async def order_detail(
        order_id: str, _: str = Depends(_require_session)
    ) -> dict[str, Any]:
        demo = load_demo_data()
        matches = demo.items.loc[
            demo.items["order_id"].astype(str) == str(order_id)
        ]
        if matches.empty:
            raise HTTPException(status_code=404, detail="Order not found.")
        scored = _scored_orders(demo)
        score_rows = scored.loc[scored["order_id"].astype(str) == str(order_id)]
        if score_rows.empty:
            raise HTTPException(status_code=404, detail="Order not found.")
        row = score_rows.iloc[0]
        features = order_detail_features(matches, demo.feature_columns)
        return {
            "order_id": str(row["order_id"]),
            "risk_score": float(row["risk_score"]),
            "order_date": _format_date(row["order_date"]),
            "customer_state": str(row["customer_state"]),
            "features": [
                {"feature": str(item["feature"]), "value": str(item["value"])}
                for _, item in features.iterrows()
            ],
        }

    @app.get("/ui/api/upload/schema")
    async def upload_schema(_: str = Depends(_require_session)) -> dict[str, Any]:
        demo = load_demo_data()
        return {
            "feature_count": len(demo.feature_columns),
            "accepted_types": ["csv", "parquet"],
            "max_bytes": MAX_UPLOAD_BYTES,
        }

    @app.post(
        "/ui/api/upload",
        dependencies=[Depends(_require_ui_request_header)],
    )
    async def upload(
        file: UploadFile = File(...),
        _: str = Depends(_require_session),
    ) -> dict[str, Any]:
        filename = file.filename or ""
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        await file.close()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The uploaded file is too large (max 10 MB).",
            )
        demo = load_demo_data()
        try:
            result = score_uploaded_table(
                io.BytesIO(content),
                filename,
                demo.feature_columns,
                demo.numeric_columns,
            )
        except MissingColumnsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not score this file: {exc}"
            ) from exc
        rows = [
            {
                "order_id": str(row["order_id"]),
                "risk_score": float(row["risk_score"]),
            }
            for _, row in result.iterrows()
        ]
        return {"count": len(rows), "rows": rows}

    @app.post(
        "/ui/api/assistant",
        dependencies=[Depends(_require_ui_request_header)],
    )
    async def assistant(
        request: Request,
        payload: AssistantRequest,
        _: str = Depends(_require_session),
    ) -> dict[str, Any]:
        try:
            return await run_in_threadpool(
                answer_question,
                payload.question,
                request.app.state.retriever,
                request.app.state.rag_settings,
            )
        except RagError as exc:
            message = str(exc)
            status = 504 if "timed out" in message.lower() else 502
            raise HTTPException(status_code=status, detail=message) from exc

    @app.get("/ui/api/order-map")
    async def order_map(_: str = Depends(_require_session)) -> dict[str, Any]:
        try:
            data = load_order_map_data(ORDER_MAP_CSV_PATH)
        except OrderMapDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        rows = [
            {
                "order_id": str(row["order_id"]),
                "start_lat": float(row["start_lat"]),
                "start_lon": float(row["start_lon"]),
                "dest_lat": float(row["dest_lat"]),
                "dest_lon": float(row["dest_lon"]),
                "destination_country": str(row["destination_country"]),
                "shipping_mode": str(row["shipping_mode"]),
                "scheduled_days": float(row["scheduled_days"]),
            }
            for _, row in data.orders.iterrows()
        ]
        return {
            "orders": rows,
            "total_orders": int(data.total_orders),
            "mapped_orders": int(data.mapped_orders),
            "left_out_orders": int(data.left_out_orders),
            "left_out_pct": float(data.left_out_pct),
        }

    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="assets",
        )

    @app.get("/")
    async def index() -> Any:
        index_file = FRONTEND_DIST / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Frontend build not found. Run `npm run build` in frontend/."
            },
        )

    return app
