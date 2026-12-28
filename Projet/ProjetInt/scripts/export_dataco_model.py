"""Reproducibly export the selected DataCo LightGBM pipeline and metadata."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.contract import API_FIXED_ENUMS

PROCESSED_DIR = ROOT / "data" / "processed" / "dataco"
MODEL_DIR = ROOT / "models" / "dataco"
MODEL_VERSION = "dataco-lightgbm-v1"
EXPECTED_VALIDATION_ROC_AUC = 0.7834
AUC_TOLERANCE = 0.001
DEFAULT_THRESHOLD = 0.45
PINNED_LIBRARIES = (
    "lightgbm",
    "scikit-learn",
    "joblib",
    "numpy",
    "pandas",
)


def build_pipeline(categorical_columns: list[str], numeric_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=50,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    classifier = LGBMClassifier(
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
    )
    return Pipeline([("prep", preprocessor), ("clf", classifier)])


def export_model(threshold: float = DEFAULT_THRESHOLD) -> dict:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1].")

    features_document = json.loads(
        (PROCESSED_DIR / "features.json").read_text(encoding="utf-8")
    )
    features = list(features_document["FEATURES"])
    target = str(features_document["TARGET"])

    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    categorical_columns = [
        column for column in features if not pd.api.types.is_numeric_dtype(train[column])
    ]
    numeric_columns = [column for column in features if column not in categorical_columns]

    pipeline = build_pipeline(categorical_columns, numeric_columns)
    pipeline.fit(train[features], train[target].astype(int))

    val_probabilities = pipeline.predict_proba(val[features])[:, 1]
    validation_roc_auc = float(roc_auc_score(val[target].astype(int), val_probabilities))
    print(f"Validation item-level ROC AUC: {validation_roc_auc:.6f}")
    if abs(validation_roc_auc - EXPECTED_VALIDATION_ROC_AUC) > AUC_TOLERANCE:
        raise RuntimeError(
            "Export did not reproduce notebook 05 validation ROC AUC: "
            f"expected {EXPECTED_VALIDATION_ROC_AUC:.4f} +/- {AUC_TOLERANCE:.4f}, "
            f"got {validation_roc_auc:.6f}."
        )

    validation = val[["Order Id", target]].copy()
    validation["probability"] = val_probabilities
    target_counts = validation.groupby("Order Id")[target].nunique()
    if (target_counts > 1).any():
        raise RuntimeError("Validation orders have conflicting targets.")
    orders = validation.groupby("Order Id", as_index=False).agg(
        **{target: (target, "first"), "probability": ("probability", "mean")}
    )
    if len(orders) != val["Order Id"].nunique():
        raise RuntimeError("Order-level validation aggregation failed.")

    order_probabilities = orders["probability"].to_numpy(dtype=float)
    order_targets = orders[target].astype(int).to_numpy()
    order_roc_auc = float(roc_auc_score(order_targets, order_probabilities))
    predicted = (order_probabilities >= threshold).astype(int)
    metrics = {
        "item_roc_auc": validation_roc_auc,
        "order_roc_auc": order_roc_auc,
        "threshold": float(threshold),
        "precision": float(precision_score(order_targets, predicted, zero_division=0)),
        "recall": float(recall_score(order_targets, predicted, zero_division=0)),
        "f1": float(f1_score(order_targets, predicted, zero_division=0)),
        "flagged_share": float(predicted.mean()),
        "orders": int(len(orders)),
        "expected_notebook_item_roc_auc": EXPECTED_VALIDATION_ROC_AUC,
        "auc_tolerance": AUC_TOLERANCE,
    }

    fixed_enums = {}
    for field, spec in API_FIXED_ENUMS.items():
        observed = sorted(train[spec["column"]].astype(str).unique().tolist())
        expected = list(spec["values"])
        if observed != expected:
            raise RuntimeError(
                f"Training values for {spec['column']} do not match fixed enum {field}."
            )
        fixed_enums[field] = {"column": spec["column"], "values": observed}

    metadata = {
        "model_version": MODEL_VERSION,
        "threshold": float(threshold),
        "target": target,
        "features": features,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "fixed_enums": fixed_enums,
        "validation": metrics,
        "library_versions": {
            package: version(package) for package in PINNED_LIBRARIES
        },
        "python_version": platform.python_version(),
        "training_rows": int(len(train)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "pipeline.joblib", compress=3)
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (MODEL_DIR / "features.json").write_text(
        json.dumps(features_document, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Saved {MODEL_DIR} with threshold={threshold:.4f}, "
        f"order ROC AUC={order_roc_auc:.4f}, "
        f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
        f"flagged={metrics['flagged_share']:.4f}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Validation-selected decision threshold (default: 0.45).",
    )
    args = parser.parse_args()
    export_model(args.threshold)


if __name__ == "__main__":
    main()
