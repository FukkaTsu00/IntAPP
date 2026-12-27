"""Entraînement des baselines et modèles candidats, évaluation temporelle.

Protocole sans fuite (labels comme variables) :
1. Découpage temporel global : 80 % des commandes les plus anciennes (train)
   et 20 % les plus récentes (test).
2. Dans le train, les 20 % les plus récentes (par date d'achat) servent de
   validation. Un modèle candidat n'apprend qu'avec les commandes du train-core
   dont la date de livraison estimée est antérieure au jour du premier achat de
   validation. Ce filtre ne dépend que de la date promise (connue à l'achat) :
   une commande dont le jour promis est passé a une issue connue, livrée à
   l'heure ou non, ce qui évite d'écarter les retards livrés tardivement.
3. La validation ne note les candidats que sur les commandes dont la date
   estimée précède le jour du début du test : au moment de choisir le modèle,
   seuls les labels déjà observables sont utilisés. Le modèle retenu maximise
   la PR-AUC de cette validation disponible.
4. Le modèle choisi est réentraîné sur tout le train dont la date estimée
   précède le jour du début du test, puis évalué sur le test. Le test n'évalue
   que ce modèle final et les baselines (toujours à l'heure, règle du délai
   promis) ; les autres candidats ML ne touchent pas au test.
5. La métrique opérationnelle est calculée jour par jour (top 10 % de chaque
   journée d'achat) en plus de l'agrégat global. Les essais sont enregistrés
   dans MLflow si la dépendance est disponible.

Le jeu de test a été consulté lors de plusieurs itérations de correction du
projet : ce n'est plus un holdout vierge, les scores de test sont donc
exploratoires et ne servent pas à resélectionner le modèle.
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
from .data import (
    build_orders_dataset,
    filter_outcomes_known_before,
    temporal_split,
)
from .evaluate import bootstrap_ci, daily_capacity, evaluate_scores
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


# Baselines non entraînés.
BASELINES = {
    "a_always_on_time": None,
    "e_rule_promised_days": "rule",
}

# Modèles candidats sélectionnables sur la validation.
CANDIDATES = {
    "b_small_logistic": build_small_logistic,
    "c_logistic_full": build_full_logistic,
    "d_hist_gradient_boosting": build_hist_gradient_boosting,
}

ALL_MODELS = {**BASELINES, **CANDIDATES}
SELECTABLE_MODELS = list(CANDIDATES)


def rule_promised_days_scores(df: pd.DataFrame) -> np.ndarray:
    """Baseline (e) : règle simple « délai promis le plus court = plus risqué ».

    Score = -`promised_days` (plus le délai promis est court, plus le score est
    élevé). Aucun apprentissage : la règle est fixée a priori. Les valeurs
    manquantes éventuelles sont remplacées par la médiane du lot.
    """
    promised = pd.to_numeric(df["promised_days"], errors="coerce")
    fill = float(promised.median()) if promised.notna().any() else 0.0
    return (-promised.fillna(fill)).to_numpy(dtype=float)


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


def _baseline_metrics(y_true, dates=None) -> dict:
    """(a) Toujours prédire « à l'heure » : aucune alerte émise."""
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    late_rate = float(y_true.mean()) if n else 0.0
    k = max(1, int(np.ceil(n * config.TOP_FRACTION))) if n else 0
    total_positives = int(y_true.sum())
    result = {
        "n": int(n),
        "late_rate": late_rate,
        "pr_auc": late_rate,
        "roc_auc": 0.5,
        "precision_at_10pct": 0.0,
        "recall_at_10pct": 0.0,
        "k": int(k),
        "hits": 0,
        "total_positives": total_positives,
        "precision_lift": 0.0,
        "note": (
            "Prédiction constante « à l'heure » : aucune alerte émise ; "
            "PR-AUC = taux de retard (hasard)."
        ),
    }
    if dates is not None:
        capacity = daily_capacity(dates)
        result.update(
            {
                "daily_precision_at_10pct": 0.0,
                "daily_recall_at_10pct": 0.0,
                "daily_k": capacity["k"],
                "daily_hits": 0,
                "daily_days": capacity["days"],
                "daily_alert_rate": capacity["alert_rate"],
            }
        )
    return result


def _baseline_test_result(y_true, dates, n_boot: int) -> dict:
    zero_scores = np.zeros(len(y_true), dtype=float)
    ci = bootstrap_ci(y_true, zero_scores, n_boot=n_boot, dates=dates)
    zero_keys = ["precision_at_10pct", "recall_at_10pct"]
    if dates is not None:
        zero_keys += ["daily_precision_at_10pct", "daily_recall_at_10pct"]
    for key in zero_keys:
        ci[key] = {"ci_low": 0.0, "ci_high": 0.0, "bootstrap_mean": 0.0}
    return {"test": _baseline_metrics(y_true, dates=dates), "ci_95": ci}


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
                    "validation_cutoff": payload["split"]["validation_start"],
                    "test_cutoff": payload["split"]["test_start"],
                }
            )
            metrics = {}
            metric_keys = (
                "pr_auc",
                "precision_at_10pct",
                "recall_at_10pct",
                "daily_precision_at_10pct",
                "daily_recall_at_10pct",
            )
            for model_name, model_result in payload["models"].items():
                for phase in ("validation", "test"):
                    block = model_result.get(phase)
                    if not block:
                        continue
                    for key in metric_keys:
                        if key in block:
                            metrics[f"{model_name}_{phase}_{key}"] = float(
                                block[key]
                            )
            metrics["required_daily_precision_at_10pct"] = float(
                payload["acceptance"]["required_precision_at_10pct"]
            )
            metrics["selected_daily_precision_at_10pct"] = float(
                payload["acceptance"]["selected_precision_at_10pct"]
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
    # L'horodatage de disponibilité de l'issue sert à l'historique vendeur
    # causal ; il n'entre jamais dans X. La date estimée sert uniquement à
    # purger les labels (critère indépendant de l'issue).
    dataset = build_orders_dataset(data_dir, include_outcome_time=True)
    print(f"Commandes livrées avec articles et dates: {len(dataset)}")
    print(f"Taux de retard global: {dataset[config.TARGET].mean():.4%}")

    print("Construction des variables (sans fuite)...")
    features_df = build_features(dataset, data_dir=data_dir)
    outcome_times = dataset.set_index("order_id")["outcome_available_ts"]
    estimated_times = dataset.set_index("order_id")[
        "order_estimated_delivery_date"
    ]
    features_df = features_df.copy()
    features_df["outcome_available_ts"] = features_df["order_id"].map(
        outcome_times
    )
    features_df["order_estimated_delivery_date"] = features_df["order_id"].map(
        estimated_times
    )

    raw_train, raw_test = temporal_split(features_df)
    raw_train_core, raw_validation = temporal_split(
        raw_train, train_fraction=1.0 - config.VALIDATION_FRACTION
    )
    validation_start = raw_validation["purchase_ts"].min()
    test_start = raw_test["purchase_ts"].min()

    # Purge temporelle des labels : on n'apprend et ne sélectionne qu'avec des
    # dates estimées écoulées au début de la période évaluée. Ce critère ne
    # regarde pas la date de livraison réelle : les retards non encore livrés
    # au cutoff restent dans l'échantillon.
    train_core_rows = filter_outcomes_known_before(
        raw_train_core, validation_start
    )
    validation_rows = filter_outcomes_known_before(
        raw_validation, test_start
    )
    train_full_rows = filter_outcomes_known_before(raw_train, test_start)

    print(
        "Découpage temporel: "
        f"train={len(raw_train)} (dont validation={len(raw_validation)}), "
        f"test={len(raw_test)}"
    )
    print(
        "Disponibilité des issues: "
        f"train-core utilisé={len(train_core_rows)}/{len(raw_train_core)}, "
        f"validation mature au test={len(validation_rows)}/{len(raw_validation)}, "
        f"train complet utilisé={len(train_full_rows)}/{len(raw_train)}"
    )
    _print_split_summary("Train-core (labels connus avant validation)", train_core_rows)
    _print_split_summary("Validation (labels connus avant test)", validation_rows)
    _print_split_summary("Train complet (labels connus avant test)", train_full_rows)
    _print_split_summary("Test", raw_test)

    # --- Phase 1 : sélection du modèle sur la validation mature
    vocab_core = build_category_vocab(train_core_rows["category"])
    train_core = _with_vocab(train_core_rows, vocab_core)
    validation = _with_vocab(validation_rows, vocab_core)

    x_train_core = train_core[FEATURE_COLUMNS]
    y_train_core = train_core[config.TARGET].to_numpy(dtype=int)
    x_validation = validation[FEATURE_COLUMNS]
    y_validation = validation[config.TARGET].to_numpy(dtype=int)
    dates_validation = validation["purchase_ts"]

    print("\n--- Sélection sur validation mature ---")
    validation_metrics: dict[str, dict] = {}
    for name, factory in ALL_MODELS.items():
        if name in BASELINES:
            if name == "a_always_on_time":
                metrics = _baseline_metrics(y_validation, dates=dates_validation)
            else:
                scores = rule_promised_days_scores(validation)
                metrics = evaluate_scores(
                    y_validation,
                    scores,
                    dates=dates_validation,
                )
        else:
            model = factory()
            model.fit(x_train_core, y_train_core)
            scores = model.predict_proba(x_validation)[:, 1]
            metrics = evaluate_scores(
                y_validation,
                scores,
                dates=dates_validation,
            )
        validation_metrics[name] = metrics
        print(
            f"{name}: PR-AUC={metrics['pr_auc']:.4f} | "
            f"precision@10%={metrics['precision_at_10pct']:.4f} | "
            f"precision quotidienne@10%="
            f"{metrics['daily_precision_at_10pct']:.4f} | "
            f"rappel quotidien@10%="
            f"{metrics['daily_recall_at_10pct']:.4f}"
        )

    best_name = max(
        SELECTABLE_MODELS,
        key=lambda name: validation_metrics[name]["pr_auc"],
    )
    print(f"Modèle sélectionné sur validation: {best_name}")

    # --- Phase 2 : réentraînement sur tout le train mature, test une fois
    vocab_full = build_category_vocab(train_full_rows["category"])
    train_full = _with_vocab(train_full_rows, vocab_full)
    test = _with_vocab(raw_test, vocab_full)

    x_train_full = train_full[FEATURE_COLUMNS]
    y_train_full = train_full[config.TARGET].to_numpy(dtype=int)
    x_test = test[FEATURE_COLUMNS]
    y_test = test[config.TARGET].to_numpy(dtype=int)
    dates_test = test["purchase_ts"]

    print("\n--- Évaluation finale sur test (modèle retenu + baselines) ---")
    selected_model = CANDIDATES[best_name]()
    selected_model.fit(x_train_full, y_train_full)
    selected_scores = selected_model.predict_proba(x_test)[:, 1]
    selected_test = evaluate_scores(
        y_test,
        selected_scores,
        dates=dates_test,
    )
    selected_ci = bootstrap_ci(
        y_test,
        selected_scores,
        n_boot=n_boot,
        dates=dates_test,
    )
    test_results: dict[str, dict] = {
        best_name: {"test": selected_test, "ci_95": selected_ci}
    }

    # Baselines évaluées sur le test (aucun apprentissage, aucune sélection).
    test_results["a_always_on_time"] = _baseline_test_result(
        y_test, dates=dates_test, n_boot=n_boot
    )
    rule_scores = rule_promised_days_scores(test)
    rule_test = evaluate_scores(y_test, rule_scores, dates=dates_test)
    test_results["e_rule_promised_days"] = {
        "test": rule_test,
        "ci_95": bootstrap_ci(
            y_test,
            rule_scores,
            n_boot=n_boot,
            dates=dates_test,
        ),
    }

    for name in (best_name, "a_always_on_time", "e_rule_promised_days"):
        metrics = test_results[name]["test"]
        print(
            f"{name}: PR-AUC={metrics['pr_auc']:.4f} | "
            f"precision@10%={metrics['precision_at_10pct']:.4f} | "
            f"precision quotidienne@10%="
            f"{metrics['daily_precision_at_10pct']:.4f} | "
            f"rappel quotidien@10%="
            f"{metrics['daily_recall_at_10pct']:.4f}"
        )

    models_payload: dict[str, dict] = {}
    for name in ALL_MODELS:
        entry: dict = {
            "validation": validation_metrics[name],
            "is_baseline": name in BASELINES,
        }
        if name in test_results:
            entry["test"] = test_results[name]["test"]
            entry["ci_95"] = test_results[name]["ci_95"]
        models_payload[name] = entry

    test_late_rate = float(y_test.mean())
    required_precision = config.ACCEPTANCE_MULTIPLIER * test_late_rate
    selected_daily_precision = float(
        selected_test["daily_precision_at_10pct"]
    )
    selected_pooled_precision = float(selected_test["precision_at_10pct"])
    daily_ci = selected_ci.get("daily_precision_at_10pct", {})

    acceptance = {
        "criterion": (
            "daily_precision_at_10pct >= "
            f"{config.ACCEPTANCE_MULTIPLIER:g} x test late rate"
        ),
        "criterion_origin": (
            "fixé dans le code du projet (config.py) au moment de "
            "l'implémentation, non pré-enregistré avant l'expérimentation"
        ),
        "test_late_rate": test_late_rate,
        "required_precision_at_10pct": float(required_precision),
        "selected_model": best_name,
        "selected_precision_at_10pct": selected_daily_precision,
        "selected_daily_precision_at_10pct": selected_daily_precision,
        "selected_pooled_precision_at_10pct": selected_pooled_precision,
        "selected_daily_precision_at_10pct_ci95": daily_ci,
        "ci_low_above_required": bool(
            daily_ci.get("ci_low") is not None
            and daily_ci["ci_low"] >= required_precision
        ),
        "pooled_point_estimate_passed": bool(
            selected_pooled_precision >= required_precision
        ),
        "passed": bool(selected_daily_precision >= required_precision),
        "rule_baseline": {
            "name": "e_rule_promised_days",
            "daily_precision_at_10pct": float(
                rule_test["daily_precision_at_10pct"]
            ),
            "pooled_precision_at_10pct": float(
                rule_test["precision_at_10pct"]
            ),
            "passed": bool(
                rule_test["daily_precision_at_10pct"] >= required_precision
            ),
        },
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
            "validation_start": str(validation_start),
            "test_start": str(test_start),
            "purge_rule": (
                "un label n'est utilisé pour entraîner/sélectionner que si la "
                "date de livraison estimée précède le jour calendaire du début "
                "de la période évaluée ; filtre indépendant de l'issue"
            ),
            "purge_criterion": (
                "order_estimated_delivery_date.dt.normalize() < cutoff.dt.normalize()"
            ),
            "train": _split_info(raw_train),
            "train_core": _split_info(raw_train_core),
            "train_core_known_before_validation": _split_info(
                train_core_rows
            ),
            "validation": _split_info(raw_validation),
            "validation_known_before_test": _split_info(validation_rows),
            "train_known_before_test": _split_info(train_full_rows),
            "test": _split_info(raw_test),
        },
        "model_selection": {
            "metric": "pr_auc",
            "on": "validation_known_before_test",
            "selected_model": best_name,
            "protocol": (
                "Découpage temporel 80/20 ; dans le train, les 20 % les plus "
                "récents par achat servent de validation. Purge des labels par "
                "date de livraison estimée (indépendante de l'issue). Sélection "
                "sur PR-AUC de validation disponible ; réentraînement sur tout "
                "le train purgé ; test réservé au modèle retenu et aux baselines."
            ),
        },
        "evaluation_caveats": {
            "test_reused": True,
            "note": (
                "Le jeu de test a été consulté lors de plusieurs itérations de "
                "correction ; les métriques de test sont exploratoires et ne "
                "doivent pas servir à resélectionner le modèle."
            ),
        },
        "features": FEATURE_COLUMNS,
        "selected_model_features": (
            SMALL_FEATURES if best_name == "b_small_logistic" else FEATURE_COLUMNS
        ),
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

    model_path = models_dir / "model.joblib"
    bundle = {
        "model": selected_model,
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
        "test_metrics_ci95": selected_ci,
    }
    joblib.dump(bundle, model_path)

    print(f"\nModèle final: {best_name} (réentraîné sur le train mature)")
    print(
        f"Critère d'acceptation quotidien: "
        f"daily_precision@10%={selected_daily_precision:.4f} >= "
        f"{required_precision:.4f} -> "
        f"{'OUI' if acceptance['passed'] else 'NON'}"
    )
    print(
        f"Précision@10% agrégée (indicative): {selected_pooled_precision:.4f} "
        f"| IC 95 % quotidien: {daily_ci}"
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
