# ProjetInt — Late-Delivery Risk Prediction

Context and evidence for writing the project report. All paths are relative to
`Projet/ProjetInt/` unless noted.

## 1. Project overview

- **Goal:** predict late-delivery risk for orders and expose the prediction
  through login-protected Streamlit and React UIs backed by a secured FastAPI
  service.
- **Active app path: DataCo Supply Chain.** Every scoring page (**Risk queue**,
  **Order detail**, **Upload**, **Score order**) uses the exported DataCo
  LightGBM pipeline in `models/dataco/`. **Score order** calls
  `POST /api/predictions`; the batch pages score prepared DataCo item rows
  locally (`data/processed/dataco/val.parquet`) and average item probabilities
  per order.
- **Olist Brazilian e-commerce** notebooks and artifacts (`models/approval/`,
  `models/handoff/`) remain in the repository as historical work, but no UI page
  uses them.
- **React UI assistant:** a local non-agentic RAG page answers project questions
  from `report.md`, `README.md`, and `frontend/README.md` using local Ollama
  (`qwen2.5:3b`).
- **Deployment:** two Docker containers (`projetint-api`, `projetint-ui`)
  orchestrated with `docker compose` and bound only to `127.0.0.1`. No public
  deployment is configured.

## 2. Repository layout

| Path | Purpose |
|---|---|
| `app/streamlit_app.py` | Streamlit backup UI, login gate, 5 pages |
| `app/ui_server.py` | React UI BFF: login, risk queue, orders, upload, map, RAG assistant |
| `app/data.py` | DataCo validation loading, leakage guards, order-averaged scoring, risk queue |
| `app/model.py` | DataCo model boundary (`predict_item_probabilities`) |
| `app/upload.py` | CSV/Parquet upload validation and order-averaged scoring |
| `app/rag.py` | Local deterministic retrieval + Ollama assistant client |
| `app/features.py` | Causal Olist feature engineering (legacy notebooks only) |
| `app/contract.py` | DataCo API contract, feature derivation, model loading/scoring |
| `app/security.py` | Env settings, bearer auth helpers, rate limiter, login throttle |
| `app/api.py` | FastAPI app, body-size middleware, auth/rate-limit deps, errors |
| `app/ui_services.py` | Server-side UI → API client with sanitized errors |
| `app/order_map.py` | DataCo order map data loading |
| `frontend/` | React UI (Vite) |
| `scripts/export_dataco_model.py` | Reproducible DataCo model export + verification |
| `notebooks/01–03` | Olist exploration/cleaning, baselines, improved models |
| `notebooks/04–05` | DataCo cleaning/split and model comparison |
| `models/approval/`, `models/handoff/` | Historical Olist models + contracts (not used by UI) |
| `models/dataco/` | Exported DataCo model + metadata + feature list |
| `reports/` | CV/validation/routing/audit CSV reports |
| `tests/` | Pytest suite (plus React tests under `frontend/`) |
| `Dockerfile.api`, `Dockerfile.ui`, `compose.yaml` | Container setup |

## 3. Dataset 1 — DataCo (all active UI pages + API)

### 3.1 Cleaning and splitting (`notebooks/04_dataco_clean_split.ipynb`)

- Raw file: `data/DataCo/DataCoSupplyChainDataset.csv` (latin-1), shape
  **(180,519 rows × 53 columns)**.
- Dropped **7,754 canceled rows** → 172,765 rows; **0 exact duplicate rows**;
  **0 orders with conflicting target values**.
- Whitelist after cleaning: 17 columns; missing categoricals filled with
  `"Unknown"`, dates/numbers/target parsed.
- Engineered placement-time features: `order_month`, `order_day_of_week`,
  `order_hour`, `is_weekend`, plus order-level aggregates `n_items`,
  `total_quantity`, `total_order_value`.
- **21 model features** = 11 categorical + 10 numeric; target `is_late`.
- Chronological order-level split (~70/15/15), all items of an order kept in
  one split:

| Split | Rows | Orders | Date range | Late rate |
|---|---:|---:|---|---:|
| train | 132,175 | 44,027 | 2015-01-01 → 2017-03-16 | 0.5735 |
| val | 28,211 | 9,435 | 2017-03-16 → 2017-09-05 | 0.5706 |
| test | 12,379 | 9,435 | 2017-09-05 → 2018-01-31 | 0.5720 |

Features are saved in `data/processed/dataco/features.json`; splits are tracked
by DVC (`data/processed/dataco.dvc`).

### 3.2 Model comparison (`notebooks/05_dataco_models.ipynb`)

- Validation design: 5 expanding-window folds (`TimeSeriesSplit`) on unique
  orders sorted by order date; fold membership mapped back to item rows.
- Preprocessing inside each pipeline: numeric median imputation + scaling,
  categorical most-frequent imputation + one-hot encoding
  (`handle_unknown="infrequent_if_exist"`, `min_frequency=50`).

| Model | CV ROC AUC | Val ROC AUC |
|---|---:|---:|
| Shipping Mode + Logistic Regression | 0.7412 ± 0.0031 | 0.7425 |
| All features + Logistic Regression (baseline) | 0.7430 ± 0.0033 | 0.7533 |
| Tuned Logistic Regression | 0.7441 ± 0.0024 | 0.7513 |
| Decision Tree | 0.7757 ± 0.0035 | 0.7748 |
| Random Forest | 0.7675 ± 0.0088 | 0.7761 |
| **LightGBM (selected)** | **0.7781 ± 0.0018** | **0.7834** |

- Selected LightGBM params: `n_estimators=200`, `learning_rate=0.05`,
  `num_leaves=31`; val ROC AUC 0.7834 vs logistic baseline 0.7533
  (+0.0301). Test evaluated once with validation-chosen threshold:
  **test ROC AUC 0.7746** vs baseline 0.7558 (+0.0188).
- Exported artifact `models/dataco/` (`pipeline.joblib`, `metadata.json`,
  `features.json`), model version **`dataco-lightgbm-v1`**.

### 3.3 Exported model validation metrics (`models/dataco/metadata.json`)

| Metric | Value |
|---|---:|
| Item-level validation ROC AUC | 0.7834 |
| Order-level validation ROC AUC (averaged item probs) | 0.7842 |
| Decision threshold | 0.45 |
| Precision / Recall / F1 (order level) | 0.8524 / 0.6214 / 0.7188 |
| Flagged share | 0.4157 |
| Validation orders | 9,435 |
| Training rows | 132,175 |
| Pinned libs | lightgbm 4.7.0, scikit-learn 1.9.1, joblib 1.6.0, numpy 2.4.6, pandas 3.1.2 |

Export is reproducible with:

```bash
python scripts/export_dataco_model.py --threshold 0.45
```

The script refuses to save unless item-level validation ROC AUC reproduces
notebook 05 (`0.7834 ± 0.001`) and checks training enums/order aggregation.

## 4. Dataset 2 — Olist (historical notebooks/artifacts only)

### 4.1 Prepared data

- Prepared parquet files in `data/processed/brazillian e-commerce/`
  (`train`, `validation`, `test`), data dictionary has **148 feature
  columns** (21 numeric + 127 one-hot categorical columns decoded to
  `primary_category`, `payment_type`, `customer_state`, `seller_state`).
- Target `is_late = 1` when delivery calendar date > estimated delivery date.
- Splits sorted by `order_approved_at`:

| Split | Rows | Features | Approval range | Late count | Late rate |
|---|---:|---:|---|---:|---:|
| train | 64,410 | 148 | 2016-09-15 → 2018-04-13 | 4,389 | 0.0681 |
| validation | 14,460 | 148 | 2018-04-15 → 2018-06-21 | 628 | 0.0434 |
| test | 14,460 | 148 | 2018-06-21 → 2018-08-29 | 618 | 0.0427 |

- The app **never uses the test split**; legacy pages load
  `validation.parquet` only (or a clearly labelled deterministic synthetic
  fallback if files are missing).
- Leakage guard: `is_late`, `order_status`, delivery dates, estimate date,
  `review_*`, `order_id`, `order_approved_at` are rejected as model features.

### 4.2 Improved causal models (`notebooks/03_improved_late_delivery.ipynb`)

- History recomputed as of approval/handoff time; 60-day open window; 7/30-day
  late-rate windows; source train+validation orders = 84,517.
- Training audit: new training rows 63,836, late rate 9.63% (includes
  undelivered-past-estimate as late), validation 14,460 rows, late rate 4.34%.
- Selected approval variant on CV: `D_new_rows_new_features_lightgbm`
  (CV ROC AUC 0.6633, val ROC AUC 0.7072, avg precision 0.0913).
- Selected handoff model on 13,935 eligible validation orders: ROC AUC 0.7962,
  avg precision 0.1773 (vs approval 0.7168 / 0.0941 on same rows).
- **Routed policy (handoff when eligible, else approval)** on all 14,460
  validation orders: ROC AUC **0.7850**, avg precision 0.1682, precision/recall
  @5% = 0.1812/0.2086, @10% = 0.1632/0.3758, @20% = 0.1217/0.5605.
- Fallback audit: 13,935 rows scored by handoff, 525 rows fallback to approval
  (3.63%): 503 invalid handoff timestamp (`carrier < approval`), 22 other.
- Exported artifacts: `models/approval/` (`pipeline.joblib`,
  `input_columns.json`, `metadata.json`) and `models/handoff/` (same layout).
  Contract note: pipeline performs imputation/encoding/scaling; input is 31
  numeric + 4 categorical raw feature columns.

## 5. Application

### 5.1 Streamlit backup UI (`app/streamlit_app.py`)

- Login required before any page: username + bcrypt password hash from env;
  login failures throttled after **5 attempts for 5 minutes**; constant-time
  username check.
- Five pages: **Risk queue**, **Order detail**, **Upload**, **Score order**, and
  **Order map**. All scoring pages use DataCo:
  1. **Risk queue** — scores `data/processed/dataco/val.parquet` item rows with
     `models/dataco`, averages item probabilities per order; filters by order
     date and customer state, risk-score threshold slider (defaults to `0.45`);
     shows flagged/matching counts, sorted table, CSV download.
  2. **Order detail** — one order's averaged risk score plus its item/order
     input features (context only, not explanations).
  3. **Upload** — CSV/Parquet with `order_id` (or `Order Id`) + the 21 DataCo
     item features; validates missing/invalid columns; averages probabilities
     per order; returns only `order_id` and `risk_score`; extra outcome columns
     never passed to the model.
  4. **Score order** — contract form calling FastAPI; server-side calls keep
     `CONTRACT_API_KEY` out of the browser.
  5. **Order map** — sampled DataCo orders plotted as arcs from order
     coordinates to destination country centers.
- **Model wiring (`app/model.py`):** loads and validates the
  `models/dataco/` artifact through `app/contract.py` and scores item rows with
  the 21 features from `models/dataco/features.json`; `is_late` and other
  outcome columns are never passed to the model.
- If `val.parquet` is missing or unreadable, the UI clearly labels deterministic
  synthetic demo data instead.

### 5.2 React UI (`frontend/`) and BFF (`app/ui_server.py`)

- Vite + React pages with feature parity: **Risk queue**, **Order detail**,
  **Upload**, **Score order**, **Order map**, **Assistant**, plus login.
- Browser talks only to the BFF; secrets (`CONTRACT_API_KEY`,
  `UI_PASSWORD_HASH`, `UI_SESSION_SECRET`) stay server-side. Login uses an
  HttpOnly, SameSite=Lax signed session cookie; login lockout is preserved.
- BFF endpoints: `/ui/api/login`, `/ui/api/logout`, `/ui/api/session`,
  `/ui/api/risk-queue`, `/ui/api/risk-queue.csv`, `/ui/api/orders`,
  `/ui/api/orders/{id}`, `/ui/api/upload`, `/ui/api/upload/schema`,
  `/ui/api/order-map`, and `POST /ui/api/assistant`. State-changing requests
  require `X-UI-Request: 1`; uploads are limited to 10 MB.
- Risk queue / order detail / upload use the same DataCo helpers as Streamlit
  (`app/data.py`, `app/upload.py`, `app/model.py`), so both UIs score and label
  DataCo orders consistently.
- **Assistant (`app/rag.py`):** non-agentic RAG over `report.md`, `README.md`,
  and `frontend/README.md` using deterministic local retrieval and Ollama
  (`OLLAMA_BASE_URL=http://127.0.0.1:11434`, `RAG_MODEL=qwen2.5:3b`,
  `RAG_TOP_K=4`, `RAG_TIMEOUT_SECONDS=120`). No tools, browsing, or outside
  knowledge; returns `{answer, sources, model}`.

### 5.3 FastAPI service (`app/api.py`, `app/contract.py`, `app/security.py`)

- `GET /health` — public, returns `{"status": "ok"}`.
- `POST /api/predictions` — requires `Authorization: Bearer $CONTRACT_API_KEY`
  (key must be ≥ 32 chars; constant-time comparison). Docs/OpenAPI disabled.
- Request limits: body ≤ `MAX_REQUEST_BYTES` (default 16,384 bytes, 413
  otherwise); per-client in-memory sliding-window rate limit
  (`RATE_LIMIT_PER_MINUTE`, default 30/min, 429 with `Retry-After`).
- Request contract (`ContractRequest`, extra fields forbidden, strict types):
  `order_date` ISO `YYYY-MM-DDTHH:MM:SS` without timezone; enums
  `shipping_mode` (4 values), `payment_type` (4), `market` (5),
  `customer_segment` (3); free-text destination region/country/state/city and
  `customer_state`; `items` list of 1–100 items each with `category`,
  `department`, `quantity` (1–1000), `total` (>0 ≤1,000,000),
  `discount_rate` [0,1].
- Feature derivation builds the 21 DataCo features per item, model predicts
  item probabilities, averages them into `late_probability`, and returns
  `{late_probability, predicted_late, threshold, model_version}` with
  `predicted_late = late_probability >= 0.45`.
- Error handling: validation errors return 422 with field/message/type and
  never echo sensitive input; unhandled exceptions return 500 and log only the
  exception class name; requests are not persisted.
- Model loading verifies artifact completeness, feature/target consistency,
  fixed enums, allowed library versions, `predict_proba`, and feature count.

### 5.4 UI ↔ API boundary (`app/ui_services.py`)

- Streamlit and React BFF servers call the API over HTTP using `API_BASE_URL`
  and the API key server-side; no key reaches the browser.
- Errors are translated to safe user-facing messages (401, 413, 429, 5xx,
  timeout/network, 422 field details, invalid response shape).

## 6. Security and configuration

- Required env vars: `CONTRACT_API_KEY` (≥32 chars), `UI_USERNAME`,
  `UI_PASSWORD_HASH` (bcrypt), `API_BASE_URL`; optional `MAX_REQUEST_BYTES`,
  `RATE_LIMIT_PER_MINUTE`, `MODEL_DIR` (default `models/dataco`).
- `.env` is git-ignored; `.env.example` documents the variables. In `.env`,
  `UI_PASSWORD_HASH` must be single-quoted because Compose otherwise expands
  the `$` characters in the bcrypt hash.
- Helper commands:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
python -c "import bcrypt, getpass; print(bcrypt.hashpw(getpass.getpass().encode(), bcrypt.gensalt()).decode())"
```

## 7. Docker deployment

- **API image** (`Dockerfile.api`): `python:3.11-slim`, installs `libgomp1`,
  non-root user `appuser` (uid 10001), `requirements-api.txt` (FastAPI, uvicorn,
  pydantic, numpy, pandas, scikit-learn, joblib, lightgbm, bcrypt), copies
  `app/` and `models/dataco/`.
- **UI image** (`Dockerfile.ui`): same base/non-root/`libgomp1`; installs
  `requirements-ui.txt` (streamlit, pandas, numpy, pyarrow, bcrypt, httpx,
  joblib, scikit-learn, lightgbm); copies `app/`, `models/dataco/`.
- **Compose** (`compose.yaml`):
  - `api` on `127.0.0.1:8000`, healthcheck `GET /health` every 5 s
    (3 s timeout, 12 retries), restarts unless-stopped.
  - `ui` on `127.0.0.1:8501`, depends on `api` healthy, restarts unless-stopped,
    read-only bind mount `./data/processed/dataco` →
    `/app/data/processed/dataco` so the UI uses the real DataCo validation split
    (without the mount it falls back to labelled synthetic demo data).
- `data/` is excluded from the Docker build context via `.dockerignore`.

## 8. Testing

Backend: `python -m pytest` (all passing). Frontend: `npm test` and
`npm run build` from `frontend/`. Test coverage by file:

- `tests/test_api.py` — health, prediction contract, feature derivation and
  item averaging, 422/extra-field sanitization, unseen enum values, auth
  failures, oversized body, rate limit, startup failure without key/artifact,
  artifact metadata matches contract/notebook metrics.
- `tests/test_data.py` — DataCo validation split loading without outcomes,
  synthetic fallback, leakage schema rejection, risk-queue filters/sort/CSV,
  model input excludes outcomes, order averaging, bad model outputs rejected.
- `tests/test_model.py` — index preservation, score range/finiteness,
  determinism/row-order independence, empty input, missing-feature rejection,
  real model depends on features.
- `tests/test_upload.py` — CSV/Parquet scoring, `Order Id` alias, order
  averaging, missing columns, extra outcome columns not passed,
  empty/unsupported/bad IDs, invalid numeric/categorical values.
- `tests/test_ui_server.py` — React BFF session auth, risk queue, order detail,
  upload, order map, assistant endpoint, CSRF header, limits.
- `tests/test_rag.py` — local retrieval and RAG response handling.
- `tests/test_order_map.py` — DataCo map data loading and safe columns.
- `tests/test_features.py` — causal processing-time feature tests for Olist
  (historical notebooks/artifacts only).
- `tests/test_ui_services.py` — bcrypt login helpers/throttle, env validation,
  API auth header/error sanitization, fixed contract schema.

## 9. How to run

From `Projet/ProjetInt/`:

```bash
# Docker (recommended)
docker compose --env-file .env up --build -d
docker compose --env-file .env logs -f api ui
docker compose --env-file .env down

# Local
python -m pip install -r requirements.txt
python -m pytest
python -m uvicorn app.api:create_app --factory --host 127.0.0.1 --port 8000  # terminal 1, env loaded
python -m streamlit run app/streamlit_app.py                                  # terminal 2, env loaded
```

URLs: API `http://127.0.0.1:8000/health`; UI `http://127.0.0.1:8501`.

## 10. Issues fixed during setup (useful for a "problems encountered" section)

1. **API container crashed on start:** `app/api.py` imports `app.security`,
   which imports `bcrypt`, but `requirements-api.txt` lacked it →
   `ModuleNotFoundError: No module named 'bcrypt'`. Added `bcrypt==5.1.0`.
2. **Compose mangled the bcrypt hash:** unquoted `UI_PASSWORD_HASH=$2b$...` in
   `.env` was treated as variable interpolation by Compose, producing warnings
   and a broken hash. Fixed by single-quoting the value in `.env`.
3. **Local uvicorn did not see `.env`:** app reads process environment only;
   for local runs env vars must be loaded into the shell (or use Compose).
4. **UI used placeholder scores:** `app/model.py` originally returned a SHA-256
   hash of `order_id` (`IS_PLACEHOLDER = True`). Replaced first with the Olist
   approval pipeline and later migrated to the DataCo pipeline (both UIs); UI
   image gained `scikit-learn`/`joblib`/`lightgbm` and `libgomp1` (LightGBM's
   native library otherwise fails to load in the slim UI image).
5. **UI showed synthetic demo data in Docker:** `data/` is not in the image;
   added the read-only DataCo validation-data volume mount to the `ui` service.

## 11. Limitations and possible future work

- The Olist model path is retained only for historical notebooks/artifacts; the
  UI and API both use DataCo. Streamlit and React scoring helpers are shared,
  but the React UI is not yet wired into `compose.yaml`/Dockerfiles.
- DataCo model is validated on 2017–2018 historical data; no monitoring/drift
  detection or retraining pipeline is implemented.
- Rate limiter and login throttle are in-memory per process (single container);
  reset on restart and not shared across replicas.
- No DVC remote storage is configured; data versions are local only.
- No public deployment/TLS/reverse proxy is configured; ports bind to
  loopback.
- `opencode.json` at repository root contains a local API key and is
  intentionally untracked; `.env` is ignored by Git.
