# Late-delivery risk viewer

Streamlit app that ranks prepared orders by a **risk score**. The current model
is a placeholder: scores are deterministic hashes of `order_id` and are not real
predictions. The app shows a visible placeholder banner and never calls the score
a probability.

## Run

From `Projet/ProjetInt/`:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
python -m pytest
```

Open the local URL Streamlit prints. The app reads demo data from
`data/brazillian e-commerce/processed/validation.parquet` plus
`data/brazillian e-commerce/processed/data_dictionary.json`.
It never uses the test split. If those files are missing or unreadable, the app
clearly labels deterministic synthetic demo data instead.

Pages:

- **Risk queue** — approval-date and customer-state filters, adjustable risk
  score threshold, flagged/matching counts, and a CSV download.
- **Order detail** — one order's risk score and main input features (not
  explanations of the score).
- **Upload** — score a CSV or Parquet file containing `order_id` and all 148
  prepared numeric features, with errors for missing or invalid columns.

Actual outcomes (`is_late`), `order_status`, raw delivery dates, and review
fields are never passed to the model. Prediction views show no outcome columns.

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
