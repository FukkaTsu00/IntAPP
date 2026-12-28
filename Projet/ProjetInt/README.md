# Late-delivery risk viewer

Streamlit app that ranks prepared orders by a **risk score**. The legacy demo
pages use a placeholder model: scores are deterministic hashes of `order_id`.
The **Score order** page calls the secured FastAPI endpoint backed by the
exported DataCo LightGBM pipeline. Access to the UI requires login.

## Run

From `Projet/ProjetInt/`:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
python -m pytest
```

Open the local URL Streamlit prints. The app reads demo data from
`data/processed/brazillian e-commerce/validation.parquet` plus
`data/processed/brazillian e-commerce/data_dictionary.json`.
It never uses the test split. If those files are missing or unreadable, the app
clearly labels deterministic synthetic demo data instead.

Pages:

- **Risk queue** — approval-date and customer-state filters, adjustable risk
  score threshold, flagged/matching counts, and a CSV download.
- **Order detail** — one order's risk score and main input features (not
  explanations of the score).
- **Upload** — score a CSV or Parquet file containing `order_id` and all 148
  prepared numeric features, with errors for missing or invalid columns.
- **Score order** — submit one order contract to the prediction API, which
  derives training features, scores each item, averages item probabilities, and
  compares the average with the validation-selected threshold.

Actual outcomes (`is_late`), `order_status`, raw delivery dates, and review
fields are never passed to the model. Prediction views show no outcome columns.

## Prediction API and Score order page

The API exposes `POST /api/predictions` and requires
`Authorization: Bearer $CONTRACT_API_KEY`. It does not persist requests. The
Streamlit server calls the API; the API key is never sent to the browser.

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

## Plug in the real model

Edit only `app/model.py`:

1. Keep `predict_late_risk(df: pd.DataFrame) -> pd.Series` and set
   `IS_PLACEHOLDER = False` so the placeholder banner disappears.
2. Input is `order_id` plus the 148 prepared feature columns
   (`data_dictionary.json["feature_columns"]`). Outcomes, status, raw delivery
   dates, and reviews are already excluded.
3. Return a finite float Series with the **same index** as `df`, values in
   `[0, 1]`, one per row. Keep the existing `order_id` validation.
4. Put all preprocessing inside `app/model.py` or an artifact it loads. Fit
   imputers, encoders, and scalers on training data only and save them with the
   model (for example, a scikit-learn pipeline serialized with joblib); load the
   fitted pipeline here and apply it inside `predict_late_risk`. Never fit on
   demo or uploaded data. The prepared Parquet features are already
   train-imputed and one-hot encoded, so only add transforms the real model
   requires.
5. The placeholder-hash test skips once `IS_PLACEHOLDER = False`; the remaining
   interface and input tests still apply.
