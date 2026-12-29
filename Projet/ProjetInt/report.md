# ProjetInt — Late-Delivery Risk Prediction

Context and evidence for writing the project report. All paths are relative to
`Projet/ProjetInt/` unless noted.

## 1. Project overview

- **Goal:** predict late-delivery risk for orders and expose the prediction
  through a login-protected Streamlit UI backed by a secured FastAPI service.
- **Two datasets / two model paths coexist in the app:**
  1. **Olist Brazilian e-commerce** — historical Streamlit pages (**Risk
     queue**, **Order detail**, **Upload**), backed by the exported Olist
     approval-time LightGBM pipeline in `models/approval/`.
  2. **DataCo Supply Chain** — **Score order** page calls
     `POST /api/predictions` on the FastAPI service, backed by the exported
     DataCo LightGBM pipeline in `models/dataco/`.
- **Deployment:** two Docker containers (`projetint-api`, `projetint-ui`)
  orchestrated with `docker compose` and bound only to `127.0.0.1`. No public
  deployment is configured.

## 2. Repository layout

| Path | Purpose |
|---|---|
| `app/streamlit_app.py` | Streamlit UI, login gate, 4 pages |
| `app/data.py` | Olist demo-data loading, leakage guards, risk-queue helpers |
| `app/model.py` | Real Olist approval model boundary (`predict_late_risk`) |
| `app/upload.py` | CSV/Parquet upload validation and scoring |
| `app/features.py` | Causal Olist feature engineering shared with notebooks |
| `app/contract.py` | DataCo API contract, feature derivation, model loading/scoring |
| `app/security.py` | Env settings, bearer auth helpers, rate limiter, login throttle |
| `app/api.py` | FastAPI app, body-size middleware, auth/rate-limit deps, errors |
| `app/ui_services.py` | Server-side UI → API client with sanitized errors |
| `scripts/export_dataco_model.py` | Reproducible DataCo model export + verification |
| `notebooks/01–03` | Olist exploration/cleaning, baselines, improved models |
| `notebooks/04–05` | DataCo cleaning/split and model comparison |
| `models/approval/`, `models/handoff/` | Exported Olist real models + contracts |
| `models/dataco/` | Exported DataCo model + metadata + feature list |
| `reports/` | CV/validation/routing/audit CSV reports |
| `tests/` | 57 pytest tests (56 pass, 1 skipped by design) |
| `Dockerfile.api`, `Dockerfile.ui`, `compose.yaml` | Container setup |

## 3. Dataset 1 — DataCo (API + Score order page)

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

## 4. Dataset 2 — Olist (legacy UI pages)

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

### 5.1 Streamlit UI (`app/streamlit_app.py`)

- Login required before any page: username + bcrypt password hash from env;
  login failures throttled after **5 attempts for 5 minutes**; constant-time
  username check.
- Four pages:
  1. **Risk queue** — scores validation orders with the real approval model;
     filters by approval date and customer state, risk-score threshold slider;
     shows flagged/matching counts, sorted table, CSV download.
  2. **Order detail** — one order's risk score and main input features
     (context only, not explanations).
  3. **Upload** — CSV/Parquet with `order_id` + 148 prepared feature columns;
     validates missing/non-numeric columns; returns only `order_id` and
     `risk_score`; extra outcome columns never passed to the model.
  4. **Score order** — contract form calling FastAPI; server-side calls keep
     `CONTRACT_API_KEY` out of the browser.
- **Real legacy model wiring (`app/model.py`):** loads
  `models/approval/pipeline.joblib` + `input_columns.json`,
  `IS_PLACEHOLDER = False`. Decodes the 4 one-hot categoricals back to raw
  categoricals, maps the 21 prepared numeric columns, passes the **10 newer
  causal history features** (absent from the 148 prepared columns) as `NaN` so
  the pipeline's training-fitted median imputer fills them.
  Limitation: these legacy scores are approval-model scores without the 10
  history features and without handoff routing; they are not identical to the
  notebook 03 routed validation metrics.

### 5.2 FastAPI service (`app/api.py`, `app/contract.py`, `app/security.py`)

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

### 5.3 UI ↔ API boundary (`app/ui_services.py`)

- Streamlit server calls the API over HTTP using `API_BASE_URL` and the API key
  server-side; no key reaches the browser.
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
  joblib, scikit-learn, lightgbm); copies `app/`, `models/dataco/`,
  `models/approval/`.
- **Compose** (`compose.yaml`):
  - `api` on `127.0.0.1:8000`, healthcheck `GET /health` every 5 s
    (3 s timeout, 12 retries), restarts unless-stopped.
  - `ui` on `127.0.0.1:8501`, depends on `api` healthy, restarts unless-stopped,
    read-only bind mount `./data/processed/brazillian e-commerce` →
    `/app/data/processed/brazillian e-commerce` so the UI uses the real Olist
    validation split (without the mount it falls back to labelled synthetic
    demo data).
- `data/` is excluded from the Docker build context via `.dockerignore`.

## 8. Testing

`python -m pytest` → **56 passed, 1 skipped** (the placeholder-hash test skips
because the real model is enabled). Test coverage by file:

- `tests/test_api.py` — health, prediction contract, feature derivation and
  item averaging, 422/extra-field sanitization, unseen enum values, auth
  failures, oversized body, rate limit, startup failure without key/artifact,
  artifact metadata matches contract/notebook metrics.
- `tests/test_data.py` — validation split loading without outcomes, synthetic
  fallback, leakage schema rejection, one-hot decoding, risk-queue filters/sort/
  CSV, model input excludes outcomes, bad model outputs rejected.
- `tests/test_model.py` — index preservation, score range/finiteness,
  determinism/row-order independence, empty input, order_id validation, real
  model depends on features not order_id.
- `tests/test_upload.py` — CSV/Parquet scoring, missing columns, extra outcome
  columns not passed, empty/unsupported/bad IDs, non-numeric values.
- `tests/test_features.py` — causal processing-time feature tests for Olist.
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
   hash of `order_id` (`IS_PLACEHOLDER = True`). Replaced with the real Olist
   approval pipeline; UI image gained `scikit-learn`/`joblib`/`lightgbm`,
   `models/approval`, and `libgomp1` (LightGBM's native library otherwise fails
   to load in the slim UI image).
5. **UI showed synthetic demo data in Docker:** `data/` is not in the image;
   added the read-only validation-data volume mount to the `ui` service.

## 11. Limitations and possible future work

- Legacy Olist pages use the approval model only (no handoff routing) and
  impute the 10 newer causal history features with training medians, since the
  prepared 148-column files do not contain them. For full notebook 03 parity,
  compute those features from raw Olist data or export a model trained on the
  148 prepared features.
- DataCo model is validated on 2017–2018 historical data; no monitoring/drift
  detection or retraining pipeline is implemented.
- Rate limiter and login throttle are in-memory per process (single container);
  reset on restart and not shared across replicas.
- No DVC remote storage is configured; data versions are local only.
- No public deployment/TLS/reverse proxy is configured; ports bind to
  loopback.
- `opencode.json` at repository root contains a local API key and is
  intentionally untracked; `.env` is ignored by Git.
