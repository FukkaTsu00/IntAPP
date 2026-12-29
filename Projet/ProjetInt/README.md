# Late-delivery risk viewer

Streamlit and React UIs that rank prepared orders by a **risk score**. All
scoring pages use the exported DataCo LightGBM pipeline in `models/dataco`:
**Risk queue**, **Order detail**, and **Upload** score prepared DataCo item
rows locally and average item probabilities per order, while **Score order**
calls the secured FastAPI endpoint backed by the same model. Access to the UI
requires login.

## Run

From `Projet/ProjetInt/`:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
python -m pytest
```

Open the local URL Streamlit prints. The app reads demo data from
`data/processed/dataco/val.parquet`. It never uses the test split. If the file
is missing or unreadable, the app clearly labels deterministic synthetic demo
data instead.

Pages:

- **Risk queue** — order-date and customer-state filters, adjustable risk score
  threshold (defaults to the model threshold `0.45`), flagged/matching counts,
  and a CSV download.
- **Order detail** — one order's averaged risk score and its item/order input
  features (not explanations of the score).
- **Upload** — score a CSV or Parquet file containing `order_id` (or `Order Id`)
  and the 21 DataCo item features; item probabilities are averaged per order.
  Missing or invalid columns are reported.
- **Score order** — submit one order contract to the prediction API, which
  derives training features, scores each item, averages item probabilities, and
  compares the average with the validation-selected threshold.

Actual outcomes (`is_late` and other outcome fields) are never passed to the
model. Prediction views show no outcome columns.

## Local RAG assistant (React UI)

The React UI includes an **Assistant** page for questions about the project.
It is a non-agentic RAG flow: the BFF retrieves matching passages from
`report.md`, `README.md`, and `frontend/README.md`, builds a context prompt, and
sends it to a local Ollama model. No tools or web access are used.

Start Ollama and make sure the model exists:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Optional environment variables (defaults shown):

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
RAG_MODEL=qwen2.5:3b
RAG_TOP_K=4
RAG_TIMEOUT_SECONDS=120
```

The assistant endpoint is `POST /ui/api/assistant`, requires a logged-in
session, and keeps everything server-side.

## Prediction API and Score order page

The API exposes `POST /api/predictions` and requires
`Authorization: Bearer $CONTRACT_API_KEY`. It does not persist requests. The UI
servers call the API; the API key is never sent to the browser.

Create a local `.env` (ignored by Git) from `.env.example` and generate values:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
python -c "import bcrypt, getpass; print(bcrypt.hashpw(getpass.getpass().encode(), bcrypt.gensalt()).decode())"
```

Required environment variables:

- API: `CONTRACT_API_KEY` (at least 32 characters), optional
  `MAX_REQUEST_BYTES=16384`, `RATE_LIMIT_PER_MINUTE=30`, `MODEL_DIR=models/dataco`.
- UI: `API_BASE_URL`, `CONTRACT_API_KEY`, `UI_USERNAME`, `UI_PASSWORD_HASH`,
  optional `MODEL_DIR=models/dataco`.

Run the two services locally with Docker Compose:

```bash
docker compose --env-file .env up --build -d
docker compose --env-file .env logs -f api ui
docker compose --env-file .env down
```

The API is bound to `127.0.0.1:8000` and the UI to `127.0.0.1:8501`. Open the
UI, log in with `UI_USERNAME` and the password whose bcrypt hash is in
`UI_PASSWORD_HASH`, and use the **Score order** page. Log in failures are
throttled after 5 attempts for 5 minutes. No public deployment is configured.

The exported artifact is in `models/dataco/` (`pipeline.joblib`,
`metadata.json`, `features.json`). The chosen threshold is `0.45`, selected on
validation order-level averaged probabilities (precision 0.8524, recall 0.6214,
flagged share 0.4157). The export reproduces notebook 05 validation item-level
ROC AUC (`0.7834` within `0.001`) or fails:

```bash
python scripts/export_dataco_model.py --threshold 0.45
```

## Data versioning (DVC)

Raw and processed data in `data/brazillian e-commerce`, raw `data/DataCo`, and
processed DataCo data in `data/processed/dataco` are tracked by DVC. No remote
storage is configured.

Save a new version after changing data:

```bash
dvc add "data/brazillian e-commerce" data/DataCo data/processed/dataco
git add data/.gitignore data/processed/.gitignore "data/brazillian e-commerce.dvc" data/DataCo.dvc data/processed/dataco.dvc
git commit -m "Update data"
git tag data-v2
```

Restore an old version:

```bash
git checkout data-v1
dvc checkout
```

## Model artifact

`app/model.py` loads `models/dataco/pipeline.joblib` and validates its metadata
and feature list through `app/contract.py`. Batch pages score item rows using
the 21 DataCo features (`models/dataco/features.json`) and average item
probabilities per order; **Score order** derives those features from a
single-order contract. Predictions keep the input index and return finite
scores in `[0, 1]`.
