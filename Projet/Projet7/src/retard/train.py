"""Entraînement des baselines et modèles candidats, évaluation temporelle.

Protocole sans fuite :
1. Découpage temporel global : 80 % des commandes les plus anciennes (train)
   et 20 % les plus récentes (test).
2. Dans le train, la partie la plus récente (20 %) sert de validation pour
   choisir le modèle (métrique principale : PR-AUC de validation).
3. Le modèle choisi est réentraîné sur tout le train puis évalué UNE SEULE
   FOIS sur le test. Les autres candidats sont aussi évalués sur le test pour
   comparaison, sans influencer la sélection.
4. Les essais sont enregistrés dans MLflow si la dépendance est disponible.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .data import build_orders_dataset, temporal_split
from .evaluate import bootstrap_ci, evaluate_scores
from .features import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    apply_category_vocab,
    build_category_vocab,
    build_features,
)

# Baseline (b) : régression logistique avec peu de variables.
SMALL_FEATURES = ["promised_days", "distance_km", "weight_g", "freight_value"]


def _numeric_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _categorical_encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_small_logistic() -> Pipeline:
    """(b) Régression logistique avec peu de variables."""
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("num", _numeric_pipeline(), SMALL_FEATURES)],
                    remainder="drop",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, random_state=config.RANDOM_STATE
                ),
            ),
        ]
    )


def build_full_logistic() -> Pipeline:
    """(c) Régression logistique avec toutes les variables autorisées."""
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", _numeric_pipeline(), NUMERIC_FEATURES),
                        ("cat", _categorical_encoder(), ["category"]),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000, random_state=config.RANDOM_STATE
                ),
            ),
        ]
    )


def build_hist_gradient_boosting() -> Pipeline:
    """(d) HistGradientBoostingClassifier (gradient boosting)."""
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", "passthrough", NUMERIC_FEATURES),
                        ("cat", _categorical_encoder(), ["category"]),
                    ]
                ),
            ),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=400,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=30,
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


CANDIDATES = {
    "a_always_on_time": None,
    "b_small_logistic": build_small_logistic,
    "c_logistic_full": build_full_logistic,
    "d_hist_gradient_boosting": build_hist_gradient_boosting,
}

# Le baseline (a) sert de référence, pas de modèle à déployer.
SELECTABLE_MODELS = [
    "b_small_logistic",
    "c_logistic_full",
    "d_hist_gradient_boosting",
]


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _baseline_metrics(y_true) -> dict:
    """(a) Toujours prédire « à l'heure » : aucune alerte émise."""
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    late_rate = float(y_true.mean()) if n else 0.0
    k = max(1, int(np.ceil(n * config.TOP_FRACTION))) if n else 0
    return {
        "n": int(n),
        "late_rate": late_rate,
        "pr_auc": late_rate,
        "roc_auc": 0.5,
        "precision_at_10pct": 0.0,
        "recall_at_10pct": 0.0,
        "k": int(k),
        "hits": 0,
        "total_positives": int(y_true.sum()),
        "precision_lift": 0.0,
        "note": (
            "Prédiction constante « à l'heure » : aucune alerte émise ; "
            "PR-AUC = taux de retard (hasard)."
        ),
    }


def _baseline_test_result(y_true, n_boot: int) -> dict:
    zero_scores = np.zeros(len(y_true), dtype=float)
    ci = bootstrap_ci(y_true, zero_scores, n_boot=n_boot)
    for key in ("precision_at_10pct", "recall_at_10pct"):
        ci[key] = {"ci_low": 0.0, "ci_high": 0.0, "bootstrap_mean": 0.0}
    return {"test": _baseline_metrics(y_true), "ci_95": ci}


def _with_vocab(df: pd.DataFrame, vocab: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["category"] = apply_category_vocab(out["category"], vocab)
    return out


def _print_split_summary(name: str, split: pd.DataFrame) -> None:
    missing = split[FEATURE_COLUMNS].isna().sum()
    missing = missing[missing > 0]
    print(
        f"{name}: n={len(split)} | retard={split[config.TARGET].mean():.4%} | "
        f"achats {split['purchase_ts'].min()} -> {split['purchase_ts'].max()}"
    )
    if missing.empty:
        print("  valeurs manquantes sur les variables: 0")
    else:
        print(f"  valeurs manquantes: {missing.to_dict()}")


def _split_info(split: pd.DataFrame) -> dict:
    return {
        "n": int(len(split)),
        "late_rate": float(split[config.TARGET].mean()),
        "purchase_min": str(split["purchase_ts"].min()),
        "purchase_max": str(split["purchase_ts"].max()),
    }


def _sample_orders(df: pd.DataFrame, n: int = 5) -> list[dict]:
    sample = df[FEATURE_COLUMNS].head(n).copy()
    for col in ("purchase_weekday", "purchase_month", "seller_past_orders"):
        sample[col] = sample[col].astype(int)
    for col in (
        "promised_days",
        "distance_km",
        "weight_g",
        "volume_cm3",
        "price",
        "freight_value",
        "seller_past_late_rate",
    ):
        sample[col] = sample[col].astype(float)
    sample["category"] = sample["category"].astype(str)
    return _to_builtin(sample.to_dict(orient="records"))


def _log_to_mlflow(
    payload: dict,
    model_path: Path,
    metrics_path: Path,
) -> None:
    try:
        import mlflow

        config.MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
            mlflow.create_experiment(
                config.MLFLOW_EXPERIMENT,
                artifact_location=config.MLRUNS_DIR.as_uri(),
            )
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="train-retard"):
            mlflow.log_params(
                {
                    "train_fraction": config.TRAIN_FRACTION,
                    "validation_fraction": config.VALIDATION_FRACTION,
                    "top_fraction": config.TOP_FRACTION,
                    "random_state": config.RANDOM_STATE,
                    "selected_model": payload["selected_model"],
                    "sklearn_version": sklearn.__version__,
                    "features": ",".join(FEATURE_COLUMNS),
                }
            )
            metrics = {}
            for model_name, model_result in payload["models"].items():
                for phase in ("validation", "test"):
                    block = model_result[phase]
                    for key in (
                        "pr_auc",
                        "precision_at_10pct",
                        "recall_at_10pct",
                    ):
                        if key in block:
                            metrics[f"{model_name}_{phase}_{key}"] = float(
                                block[key]
                            )
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "selected_model": payload["selected_model"],
                    "target": config.TARGET,
                    "acceptance_passed": str(
                        payload["acceptance"]["passed"]
                    ),
                }
            )
            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(model_path))
        print(f"MLflow: run enregistré ({config.MLFLOW_TRACKING_URI})")
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        print(f"MLflow indisponible, journalisation ignorée: {exc}")


def run(
    data_dir: str | Path = config.DATA_DIR,
    models_dir: str | Path = config.MODELS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    n_boot: int = config.BOOTSTRAP_ITERATIONS,
) -> dict:
    """Pipeline complet : données -> variables -> découpage -> modèles -> artefacts."""
    data_dir = Path(data_dir)
    models_dir = Path(models_dir)
    results_dir = Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement et jointure des données Olist...")
    dataset = build_orders_dataset(data_dir)
    print(f"Commandes livrées avec articles et dates: {len(dataset)}")
    print(f"Taux de retard global: {dataset[config.TARGET].mean():.4%}")

    print("Construction des variables (sans fuite)...")
    features_df = build_features(dataset, data_dir=data_dir)
    raw_train, raw_test = temporal_split(features_df)
    raw_train_core, raw_validation = temporal_split(
        raw_train, train_fraction=1.0 - config.VALIDATION_FRACTION
    )

    print(
        "Découpage temporel: "
        f"train={len(raw_train)} (dont validation={len(raw_validation)}), "
        f"test={len(raw_test)}"
    )
    _print_split_summary("Train-core", raw_train_core)
    _print_split_summary("Validation", raw_validation)
    _print_split_summary("Test", raw_test)

    # --- Phase 1 : sélection du modèle sur la validation (sans toucher au test)
    vocab_core = build_category_vocab(raw_train_core["category"])
    train_core = _with_vocab(raw_train_core, vocab_core)
    validation = _with_vocab(raw_validation, vocab_core)

    x_train_core = train_core[FEATURE_COLUMNS]
    y_train_core = train_core[config.TARGET].to_numpy(dtype=int)
    x_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[config.TARGET].to_numpy(dtype=int)

    print("\n--- Sélection sur validation ---")
    validation_metrics: dict[str, dict] = {}
    for name, factory in CANDIDATES.items():
        if factory is None:
            metrics = _baseline_metrics(y_validation)
        else:
            model = factory()
            model.fit(x_train_core, y_train_core)
            scores = model.predict_proba(x_validation)[:, 1]
            metrics = evaluate_scores(y_validation, scores)
        validation_metrics[name] = metrics
        print(
            f"{name}: PR-AUC={metrics['pr_auc']:.4f} | "
            f"precision@10%={metrics['precision_at_10pct']:.4f} | "
            f"recall@10%={metrics['recall_at_10pct']:.4f}"
        )

    best_name = max(
        SELECTABLE_MODELS,
        key=lambda name: validation_metrics[name]["pr_auc"],
    )
    print(f"Modèle sélectionné sur validation: {best_name}")

    # --- Phase 2 : réentraînement sur tout le train, évaluation unique sur test
    vocab_full = build_category_vocab(raw_train["category"])
    train_full = _with_vocab(raw_train, vocab_full)
    test = _with_vocab(raw_test, vocab_full)

    x_train_full = train_full[FEATURE_COLUMNS]
    y_train_full = train_full[config.TARGET].to_numpy(dtype=int)
    x_test = test[FEATURE_COLUMNS]
    y_test = test[config.TARGET].to_numpy(dtype=int)

    print("\n--- Évaluation finale sur test ---")
    test_results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline | None] = {}
    for name, factory in CANDIDATES.items():
        if factory is None:
            test_results[name] = _baseline_test_result(y_test, n_boot=n_boot)
            fitted_models[name] = None
        else:
            model = factory()
            model.fit(x_train_full, y_train_full)
            scores = model.predict_proba(x_test)[:, 1]
            metrics = evaluate_scores(y_test, scores)
            ci = bootstrap_ci(y_test, scores, n_boot=n_boot)
            test_results[name] = {"test": metrics, "ci_95": ci}
            fitted_models[name] = model
        metrics = test_results[name]["test"]
        print(
            f"{name}: PR-AUC={metrics['pr_auc']:.4f} | "
            f"precision@10%={metrics['precision_at_10pct']:.4f} | "
            f"recall@10%={metrics['recall_at_10pct']:.4f}"
        )

    models_payload = {
        name: {
            "validation": validation_metrics[name],
            "test": test_results[name]["test"],
            "ci_95": test_results[name]["ci_95"],
        }
        for name in CANDIDATES
    }

    test_late_rate = float(y_test.mean())
    required_precision = config.ACCEPTANCE_MULTIPLIER * test_late_rate
    selected_test = test_results[best_name]["test"]
    best_precision = selected_test["precision_at_10pct"]

    acceptance = {
        "criterion": (
            f"precision_at_10pct >= {config.ACCEPTANCE_MULTIPLIER:g} x "
            f"test late rate"
        ),
        "test_late_rate": test_late_rate,
        "required_precision_at_10pct": float(required_precision),
        "selected_model": best_name,
        "selected_precision_at_10pct": float(best_precision),
        "passed": bool(best_precision >= required_precision),
    }

    payload = {
        "project": "Projet 7 - Prédiction de retard de livraison",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "Olist Brazilian E-Commerce (Kaggle olistbr/brazilian-ecommerce)",
            "orders": int(len(features_df)),
            "late_rate": float(features_df[config.TARGET].mean()),
            "purchase_min": str(features_df["purchase_ts"].min()),
            "purchase_max": str(features_df["purchase_ts"].max()),
        },
        "split": {
            "type": "temporal",
            "train_fraction": config.TRAIN_FRACTION,
            "validation_fraction_of_train": config.VALIDATION_FRACTION,
            "train": _split_info(raw_train),
            "train_core": _split_info(raw_train_core),
            "validation": _split_info(raw_validation),
            "test": _split_info(raw_test),
        },
        "model_selection": {
            "metric": "pr_auc",
            "on": "validation",
            "selected_model": best_name,
            "protocol": (
                "Split temporel 80/20 ; dans le train, les 20 % les plus "
                "récents servent de validation pour choisir le modèle. "
                "Réentraînement sur tout le train puis évaluation unique sur "
                "le test."
            ),
        },
        "features": FEATURE_COLUMNS,
        "top_fraction": config.TOP_FRACTION,
        "category_vocab": vocab_full,
        "bootstrap_confidence": config.BOOTSTRAP_CONFIDENCE,
        "bootstrap_iterations": int(n_boot),
        "models": models_payload,
        "acceptance": acceptance,
        "selected_model": best_name,
    }

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(_to_builtin(payload), handle, indent=2, ensure_ascii=False)

    sample = _sample_orders(test, n=5)
    sample_path = results_dir / "sample_orders.json"
    with open(sample_path, "w", encoding="utf-8") as handle:
        json.dump(sample, handle, indent=2, ensure_ascii=False)

    assert fitted_models[best_name] is not None
    model_path = models_dir / "model.joblib"
    bundle = {
        "model": fitted_models[best_name],
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "category_vocab": vocab_full,
        "top_fraction": config.TOP_FRACTION,
        "target": config.TARGET,
        "random_state": config.RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "validation_metrics": validation_metrics[best_name],
        "test_metrics": selected_test,
    }
    joblib.dump(bundle, model_path)

    print(f"\nModèle final: {best_name} (réentraîné sur tout le train)")
    print(
        f"Critère d'acceptation: precision@10%={best_precision:.4f} >= "
        f"{required_precision:.4f} (2 x {test_late_rate:.4f}) -> "
        f"{'OUI' if acceptance['passed'] else 'NON'}"
    )
    print(f"Métriques: {metrics_path}")
    print(f"Échantillon: {sample_path}")
    print(f"Modèle: {model_path}")

    _log_to_mlflow(payload, model_path, metrics_path)
    return _to_builtin(payload)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
