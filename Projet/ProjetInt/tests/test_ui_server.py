import csv
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import ui_server
from app import upload as upload_module
from app.data import DemoData
from app.order_map import OrderMapData, OrderMapDataError
from app.security import LoginThrottle, hash_password
from app.ui_services import PredictionClientError

API_KEY = "react-ui-test-key-" + "z" * 32
USERNAME = "reviewer"
PASSWORD = "correct horse battery staple"
PASSWORD_HASH = hash_password(PASSWORD, rounds=4)
SESSION_SECRET = "session-secret-" + "s" * 40
CSRF_HEADERS = {"X-UI-Request": "1"}

SAMPLE_PAYLOAD = {
    "order_date": "2017-01-15T14:30:00",
    "shipping_mode": "Standard Class",
    "payment_type": "DEBIT",
    "market": "Europe",
    "destination_region": "Western Europe",
    "destination_country": "France",
    "destination_state": "Ile-de-France",
    "destination_city": "Paris",
    "customer_segment": "Consumer",
    "customer_state": "Ile-de-France",
    "items": [
        {
            "category": "Fishing",
            "department": "Sports",
            "quantity": 1,
            "total": 59.99,
            "discount_rate": 0.1,
        }
    ],
}
SAMPLE_PREDICTION = {
    "late_probability": 0.42,
    "predicted_late": False,
    "threshold": 0.45,
    "model_version": "dataco-lightgbm-v1",
}


def configure_env(monkeypatch, *, cookie_secure: str = "false") -> None:
    monkeypatch.setenv("CONTRACT_API_KEY", API_KEY)
    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    monkeypatch.setenv("UI_USERNAME", USERNAME)
    monkeypatch.setenv("UI_PASSWORD_HASH", PASSWORD_HASH)
    monkeypatch.setenv("MODEL_DIR", "models/dataco")
    monkeypatch.setenv("UI_SESSION_SECRET", SESSION_SECRET)
    monkeypatch.setenv("UI_COOKIE_SECURE", cookie_secure)


@pytest.fixture
def app(monkeypatch):
    configure_env(monkeypatch)
    return ui_server.create_app()


@pytest.fixture
def client(app):
    return TestClient(app)


def login(client) -> None:
    response = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
        headers=CSRF_HEADERS,
    )
    assert response.status_code == 200


def test_login_session_cookie_and_logout(client):
    response = client.get("/ui/api/session")
    assert response.status_code == 200
    assert response.json() == {"authenticated": False, "username": None}
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/ui/api/score-order/options").status_code == 401

    missing_header = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
    )
    assert missing_header.status_code == 403

    bad_login = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": "wrong"},
        headers=CSRF_HEADERS,
    )
    assert bad_login.status_code == 401
    assert bad_login.json() == {"detail": "Invalid username or password."}

    response = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
        headers=CSRF_HEADERS,
    )
    assert response.status_code == 200
    assert response.json() == {"username": USERNAME}
    set_cookie = response.headers["set-cookie"]
    assert set_cookie.startswith(f"{ui_server.SESSION_COOKIE}=")
    lowered_cookie = set_cookie.lower()
    assert "httponly" in lowered_cookie
    assert "samesite=lax" in lowered_cookie
    assert "secure" not in lowered_cookie
    assert API_KEY not in response.text
    assert PASSWORD_HASH not in response.text

    session = client.get("/ui/api/session")
    assert session.json() == {"authenticated": True, "username": USERNAME}

    assert client.post("/ui/api/logout").status_code == 403
    logout = client.post("/ui/api/logout", headers=CSRF_HEADERS)
    assert logout.status_code == 200
    assert client.get("/ui/api/session").json() == {
        "authenticated": False,
        "username": None,
    }


def test_secure_cookie_flag_from_env(monkeypatch):
    configure_env(monkeypatch, cookie_secure="true")
    client = TestClient(ui_server.create_app())
    response = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
        headers=CSRF_HEADERS,
    )
    assert response.status_code == 200
    assert "secure" in response.headers["set-cookie"].lower()


def test_login_lockout_after_five_failures(monkeypatch):
    configure_env(monkeypatch)
    app = ui_server.create_app()
    now = [100.0]
    app.state.login_throttle = LoginThrottle(
        max_failures=5,
        lockout_seconds=300,
        clock=lambda: now[0],
    )
    client = TestClient(app)

    for _ in range(4):
        response = client.post(
            "/ui/api/login",
            json={"username": USERNAME, "password": "wrong"},
            headers=CSRF_HEADERS,
        )
        assert response.status_code == 401

    fifth = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": "wrong"},
        headers=CSRF_HEADERS,
    )
    assert fifth.status_code == 429
    assert "Too many failed login attempts" in fifth.json()["detail"]
    assert fifth.headers["retry-after"] == "300"

    locked_valid = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
        headers=CSRF_HEADERS,
    )
    assert locked_valid.status_code == 429

    now[0] += 301
    unlocked = client.post(
        "/ui/api/login",
        json={"username": USERNAME, "password": PASSWORD},
        headers=CSRF_HEADERS,
    )
    assert unlocked.status_code == 200


def test_score_order_options_requires_session_and_returns_fixed_enums(client):
    login(client)
    response = client.get("/ui/api/score-order/options")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"fixed_enums"}
    assert set(data["fixed_enums"]) == {
        "shipping_mode",
        "payment_type",
        "market",
        "customer_segment",
    }
    assert "First Class" in data["fixed_enums"]["shipping_mode"]["values"]
    assert "DEBIT" in data["fixed_enums"]["payment_type"]["values"]
    assert API_KEY not in response.text
    assert PASSWORD_HASH not in response.text
    assert "api_key" not in response.text.lower()
    assert "password" not in response.text.lower()


def test_score_order_predict_requires_session_and_proxies_payload(
    client, monkeypatch
):
    captured = {}

    def fake_request_prediction(payload, settings):
        captured["payload"] = payload
        captured["settings"] = settings
        return SAMPLE_PREDICTION

    monkeypatch.setattr(ui_server, "request_prediction", fake_request_prediction)

    unauthenticated = client.post(
        "/ui/api/score-order/predict",
        json=SAMPLE_PAYLOAD,
        headers=CSRF_HEADERS,
    )
    assert unauthenticated.status_code == 401

    login(client)
    missing_header = client.post(
        "/ui/api/score-order/predict",
        json=SAMPLE_PAYLOAD,
    )
    assert missing_header.status_code == 403

    response = client.post(
        "/ui/api/score-order/predict",
        json=SAMPLE_PAYLOAD,
        headers=CSRF_HEADERS,
    )
    assert response.status_code == 200
    assert response.json() == SAMPLE_PREDICTION
    assert captured["payload"] == SAMPLE_PAYLOAD
    assert captured["settings"].api_key == API_KEY
    assert API_KEY not in response.text


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [
        ("Invalid order: shipping_mode: bad value", 422),
        ("The order payload failed validation.", 422),
        ("Rate limit exceeded. Please try again shortly.", 429),
        ("The order payload is too large.", 413),
        ("Prediction service timed out. Please try again.", 504),
        ("Could not reach the prediction service. Please try again.", 502),
        ("Authentication with the prediction service failed.", 502),
    ],
)
def test_score_order_predict_maps_prediction_errors(
    client, monkeypatch, message, expected_status
):
    login(client)

    def fake_request_prediction(payload, settings):
        raise PredictionClientError(message)

    monkeypatch.setattr(ui_server, "request_prediction", fake_request_prediction)
    response = client.post(
        "/ui/api/score-order/predict",
        json=SAMPLE_PAYLOAD,
        headers=CSRF_HEADERS,
    )
    assert response.status_code == expected_status
    assert response.json() == {"detail": message}


def test_react_source_never_references_server_secrets():
    frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
    files = [
        frontend_dir / "index.html",
        frontend_dir / "vite.config.js",
        frontend_dir / "package.json",
        *sorted((frontend_dir / "src").rglob("*")),
    ]
    checked = 0
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        checked += 1
        for forbidden in (
            "CONTRACT_API_KEY",
            "UI_PASSWORD_HASH",
            "UI_SESSION_SECRET",
            "UI_COOKIE_SECURE",
        ):
            assert forbidden not in text, f"{forbidden} found in {path}"
    assert checked > 0


RISK_ORDERS = [
    {
        "order_id": "ORD-1",
        "order_date": pd.Timestamp("2018-05-02 10:15:00"),
        "Customer State": "SP",
        "feature_a": 1.0,
    },
    {
        "order_id": "ORD-2",
        "order_date": pd.Timestamp("2018-05-03 12:00:00"),
        "Customer State": "RJ",
        "feature_a": 2.0,
    },
    {
        "order_id": "ORD-3",
        "order_date": pd.Timestamp("2018-05-04 09:00:00"),
        "Customer State": "SP",
        "feature_a": 3.0,
    },
    {
        "order_id": "ORD-4",
        "order_date": pd.Timestamp("2018-06-01 09:00:00"),
        "Customer State": "MG",
        "feature_a": 4.0,
    },
]

DETAIL_ORDERS = [
    {
        "order_id": "ORD-A",
        "order_date": pd.Timestamp("2018-05-01 08:00:00"),
        "Customer State": "SP",
        "feature_a": 10.0,
    },
    {
        "order_id": "ORD-B",
        "order_date": pd.Timestamp("2018-05-02 09:30:00"),
        "Customer State": "RJ",
        "feature_a": 2.5,
    },
    {
        "order_id": "ORD-C",
        "order_date": pd.Timestamp("2018-05-03 10:45:00"),
        "Customer State": "MG",
        "feature_a": 7.0,
    },
]


def make_demo(orders=None, feature_columns=None, synthetic=True):
    if feature_columns is None:
        feature_columns = ["feature_a"]
    if orders is None:
        orders = RISK_ORDERS
    return DemoData(
        items=pd.DataFrame(orders),
        feature_columns=feature_columns,
        numeric_columns=list(feature_columns),
        categorical_columns=[],
        threshold=0.45,
        source_label=(
            "SYNTHETIC DEMO DATA (test)"
            if synthetic
            else "Validation set (test)"
        ),
        synthetic=synthetic,
        fallback_reason="test fallback" if synthetic else "",
    )


def patch_demo(monkeypatch, demo, scores=None):
    monkeypatch.setattr(ui_server, "load_demo_data", lambda: demo)
    if scores is not None:

        def fake_order_score_table(items, feature_columns):
            metadata = (
                items.loc[:, ["order_id", "order_date", "Customer State"]]
                .drop_duplicates(subset=["order_id"], keep="first")
                .rename(columns={"Customer State": "customer_state"})
            )
            return metadata.assign(risk_score=list(scores))

        monkeypatch.setattr(ui_server, "order_score_table", fake_order_score_table)


@pytest.mark.parametrize(
    "path",
    [
        "/ui/api/risk-queue",
        "/ui/api/risk-queue.csv",
        "/ui/api/orders",
        "/ui/api/orders/ORD-A",
        "/ui/api/upload/schema",
        "/ui/api/order-map",
    ],
)
def test_page_endpoints_require_session(client, path):
    assert client.get(path).status_code == 401


def test_risk_queue_endpoint_filters_and_exposes_counts(client, monkeypatch):
    patch_demo(monkeypatch, make_demo(), [0.80, 0.55, 0.20, 0.90])
    login(client)

    response = client.get("/ui/api/risk-queue")
    assert response.status_code == 200
    data = response.json()
    assert data["synthetic"] is True
    assert data["fallback_reason"] == "test fallback"
    assert data["min_date"] == "2018-05-02"
    assert data["max_date"] == "2018-06-01"
    assert data["states"] == ["MG", "RJ", "SP"]
    assert data["threshold"] == pytest.approx(0.45)
    assert data["flagged_count"] == 3
    assert data["matching_count"] == 4
    assert [row["order_id"] for row in data["rows"]] == [
        "ORD-4",
        "ORD-1",
        "ORD-2",
    ]
    assert data["rows"][1]["order_date"] == "2018-05-02 10:15"
    assert data["rows"][0]["risk_score"] == pytest.approx(0.90)
    assert data["csv_filename"] == "synthetic_risk_queue.csv"
    assert API_KEY not in response.text

    filtered = client.get(
        "/ui/api/risk-queue",
        params=[
            ("start", "2018-05-01"),
            ("end", "2018-05-31"),
            ("states", "SP"),
            ("threshold", "0.70"),
        ],
    )
    assert filtered.status_code == 200
    payload = filtered.json()
    assert payload["flagged_count"] == 1
    assert payload["matching_count"] == 2
    assert [row["order_id"] for row in payload["rows"]] == ["ORD-1"]
    assert payload["rows"][0]["risk_score"] == pytest.approx(0.80)
    assert payload["start_date"] == "2018-05-01"
    assert payload["threshold"] == 0.70

    bad_range = client.get(
        "/ui/api/risk-queue",
        params={"start": "2018-06-01", "end": "2018-05-01"},
    )
    assert bad_range.status_code == 400
    assert bad_range.json() == {
        "detail": "'Order date from' must be on or before 'Order date to'."
    }

    bad_date = client.get(
        "/ui/api/risk-queue", params={"start": "06/01/2018"}
    )
    assert bad_date.status_code == 400
    assert bad_date.json() == {
        "detail": "Dates must use YYYY-MM-DD format."
    }


def test_risk_queue_csv_download(client, monkeypatch):
    patch_demo(monkeypatch, make_demo(), [0.80, 0.55, 0.20, 0.90])
    login(client)

    response = client.get(
        "/ui/api/risk-queue.csv",
        params=[
            ("start", "2018-05-01"),
            ("end", "2018-05-31"),
            ("states", "SP"),
            ("threshold", "0.7"),
        ],
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == (
        'attachment; filename="synthetic_risk_queue.csv"'
    )
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == 1
    assert rows[0]["order_id"] == "ORD-1"
    assert rows[0]["order_date"] == "2018-05-02 10:15:00"
    assert rows[0]["customer_state"] == "SP"
    assert float(rows[0]["risk_score"]) == pytest.approx(0.8)

    empty = client.get(
        "/ui/api/risk-queue.csv", params={"threshold": "0.99"}
    )
    assert empty.status_code == 400
    assert empty.json() == {"detail": "No flagged orders to download."}


def test_orders_list_and_detail_endpoints(client, monkeypatch):
    patch_demo(
        monkeypatch,
        make_demo(orders=DETAIL_ORDERS, synthetic=False),
        [0.4, 0.9, 0.4],
    )
    login(client)

    listing = client.get("/ui/api/orders")
    assert listing.status_code == 200
    data = listing.json()
    assert data["synthetic"] is False
    assert data["source_label"] == "Validation set (test)"
    assert [order["order_id"] for order in data["orders"]] == [
        "ORD-B",
        "ORD-A",
        "ORD-C",
    ]
    assert data["orders"][0]["risk_score"] == pytest.approx(0.9)
    assert data["orders"][0]["order_date"] == "2018-05-02 09:30"

    detail = client.get("/ui/api/orders/ORD-B")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload == {
        "order_id": "ORD-B",
        "risk_score": pytest.approx(0.9),
        "order_date": "2018-05-02 09:30",
        "customer_state": "RJ",
        "features": [
            {"feature": "feature_a", "value": "2.5"},
        ],
    }

    missing = client.get("/ui/api/orders/UNKNOWN")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Order not found."}


def test_upload_schema_and_scoring(client, monkeypatch):
    patch_demo(
        monkeypatch,
        make_demo(feature_columns=["feature_a", "feature_b"]),
    )
    monkeypatch.setattr(
        upload_module,
        "score_orders",
        lambda df, columns: pd.DataFrame(
            {"order_id": df["order_id"].astype(str), "risk_score": [0.2, 0.8]}
        ),
    )
    login(client)

    schema = client.get("/ui/api/upload/schema")
    assert schema.status_code == 200
    assert schema.json() == {
        "feature_count": 2,
        "accepted_types": ["csv", "parquet"],
        "max_bytes": ui_server.MAX_UPLOAD_BYTES,
    }

    csv_bytes = (
        b"order_id,feature_a,feature_b,Customer Email,Late_delivery_risk\n"
        b"A,1,2,secret@example.com,0\n"
        b"B,3,4,other@example.com,1\n"
    )
    missing_header = client.post(
        "/ui/api/upload",
        files={"file": ("orders.csv", csv_bytes, "text/csv")},
    )
    assert missing_header.status_code == 403

    response = client.post(
        "/ui/api/upload",
        files={"file": ("orders.csv", csv_bytes, "text/csv")},
        headers=CSRF_HEADERS,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert [row["order_id"] for row in payload["rows"]] == ["B", "A"]
    assert payload["rows"][0]["risk_score"] == pytest.approx(0.8)
    assert payload["rows"][1]["risk_score"] == pytest.approx(0.2)
    assert set(payload["rows"][0]) == {"order_id", "risk_score"}
    assert "secret@example.com" not in response.text
    assert "Customer Email" not in response.text
    assert "Late_delivery_risk" not in response.text


def test_upload_errors_are_reported(client, monkeypatch):
    patch_demo(
        monkeypatch,
        make_demo(feature_columns=["feature_a"]),
    )
    login(client)

    missing = client.post(
        "/ui/api/upload",
        files={"file": ("orders.csv", b"order_id,other\nA,1\n", "text/csv")},
        headers=CSRF_HEADERS,
    )
    assert missing.status_code == 400
    assert missing.json()["detail"].startswith(
        "Missing required columns (1): feature_a"
    )

    bad_extension = client.post(
        "/ui/api/upload",
        files={"file": ("orders.txt", b"abc", "text/plain")},
        headers=CSRF_HEADERS,
    )
    assert bad_extension.status_code == 400
    assert "Unsupported file type" in bad_extension.json()["detail"]

    empty = client.post(
        "/ui/api/upload",
        files={"file": ("orders.csv", b"", "text/csv")},
        headers=CSRF_HEADERS,
    )
    assert empty.status_code == 400
    assert "empty" in empty.json()["detail"]

    monkeypatch.setattr(ui_server, "MAX_UPLOAD_BYTES", 8)
    too_large = client.post(
        "/ui/api/upload",
        files={"file": ("orders.csv", b"x" * 20, "text/csv")},
        headers=CSRF_HEADERS,
    )
    assert too_large.status_code == 413
    assert too_large.json() == {
        "detail": "The uploaded file is too large (max 10 MB)."
    }


def test_order_map_endpoint_and_missing_csv(client, monkeypatch):
    frame = pd.DataFrame(
        [
            {
                "order_id": "101",
                "start_lat": 18.25,
                "start_lon": -66.03,
                "dest_lat": 46.23,
                "dest_lon": 2.21,
                "destination_country": "Francia",
                "shipping_mode": "Standard Class",
                "scheduled_days": 4.0,
            }
        ]
    )
    fake = OrderMapData(
        orders=frame,
        total_orders=10,
        mapped_orders=8,
        left_out_orders=2,
        left_out_pct=20.0,
    )
    monkeypatch.setattr(
        ui_server, "load_order_map_data", lambda path: fake
    )
    login(client)

    response = client.get("/ui/api/order-map")
    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "orders": [
            {
                "order_id": "101",
                "start_lat": 18.25,
                "start_lon": -66.03,
                "dest_lat": 46.23,
                "dest_lon": 2.21,
                "destination_country": "Francia",
                "shipping_mode": "Standard Class",
                "scheduled_days": 4.0,
            }
        ],
        "total_orders": 10,
        "mapped_orders": 8,
        "left_out_orders": 2,
        "left_out_pct": 20.0,
    }

    def raise_missing(path):
        raise OrderMapDataError("DataCo CSV not found: test.csv")

    monkeypatch.setattr(ui_server, "load_order_map_data", raise_missing)
    missing = client.get("/ui/api/order-map")
    assert missing.status_code == 503
    assert missing.json() == {"detail": "DataCo CSV not found: test.csv"}


def test_assistant_requires_session_and_header_and_returns_answer(
    client, monkeypatch
):
    captured = {}

    def fake_answer(question, retriever, settings):
        captured["question"] = question
        captured["model"] = settings.model
        return {
            "answer": "The threshold is 0.45.",
            "sources": [{"source": "report.md", "heading": "Threshold"}],
            "model": settings.model,
        }

    monkeypatch.setattr(ui_server, "answer_question", fake_answer)
    payload = {"question": "  What is the DataCo threshold?  "}

    unauthorized = client.post(
        "/ui/api/assistant", json=payload, headers=CSRF_HEADERS
    )
    assert unauthorized.status_code == 401

    login(client)
    missing_header = client.post("/ui/api/assistant", json=payload)
    assert missing_header.status_code == 403

    invalid = client.post(
        "/ui/api/assistant",
        json={"question": "   "},
        headers=CSRF_HEADERS,
    )
    assert invalid.status_code == 422

    extra = client.post(
        "/ui/api/assistant",
        json={"question": "Hi", "extra": "nope"},
        headers=CSRF_HEADERS,
    )
    assert extra.status_code == 422

    response = client.post(
        "/ui/api/assistant", json=payload, headers=CSRF_HEADERS
    )
    assert response.status_code == 200
    assert response.json() == {
        "answer": "The threshold is 0.45.",
        "sources": [{"source": "report.md", "heading": "Threshold"}],
        "model": "qwen2.5:3b",
    }
    assert captured == {
        "question": "What is the DataCo threshold?",
        "model": "qwen2.5:3b",
    }
    assert API_KEY not in response.text
    assert PASSWORD_HASH not in response.text


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [
        ("The local assistant timed out. Please try again.", 504),
        ("Could not reach the local assistant. Check that Ollama is running.", 502),
        ("The local assistant model 'qwen2.5:3b' is unavailable.", 502),
    ],
)
def test_assistant_maps_rag_errors(client, monkeypatch, message, expected_status):
    login(client)

    def fake_answer(question, retriever, settings):
        raise ui_server.RagError(message)

    monkeypatch.setattr(ui_server, "answer_question", fake_answer)
    response = client.post(
        "/ui/api/assistant",
        json={"question": "What is the threshold?"},
        headers=CSRF_HEADERS,
    )
    assert response.status_code == expected_status
    assert response.json() == {"detail": message}
