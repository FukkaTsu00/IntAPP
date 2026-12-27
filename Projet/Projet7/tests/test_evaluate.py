import numpy as np
import pandas as pd
import pytest

from retard.evaluate import (
    bootstrap_ci,
    daily_capacity,
    daily_top_k_metrics,
    evaluate_scores,
    top_k_metrics,
)


def test_top_k_metrics_known_values():
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    metrics = top_k_metrics(y_true, y_score, fraction=0.2)
    assert metrics["k"] == 2
    assert metrics["hits"] == 2
    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0


def test_evaluate_scores_perfect_ranking():
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    y_score = np.array([0.1] * 9 + [0.9])
    metrics = evaluate_scores(y_true, y_score)
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision_at_10pct"] == 1.0
    assert metrics["recall_at_10pct"] == 1.0
    assert metrics["k"] == 1
    assert metrics["precision_lift"] == 10.0


def test_evaluate_scores_constant_prediction():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 0])
    metrics = evaluate_scores(y_true, np.zeros(len(y_true)))
    assert abs(metrics["pr_auc"] - 0.3) < 1e-9
    assert metrics["roc_auc"] == 0.5


def test_bootstrap_ci_returns_ranges():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=3, freq="D").repeat(100)
    y_true = rng.integers(0, 2, size=300)
    y_score = y_true + rng.normal(0, 0.5, size=300)
    ci = bootstrap_ci(y_true, y_score, n_boot=40, seed=1, dates=dates)
    assert ci["valid_boot"] > 0
    for key in (
        "pr_auc",
        "precision_at_10pct",
        "recall_at_10pct",
        "daily_precision_at_10pct",
        "daily_recall_at_10pct",
    ):
        assert ci[key]["ci_low"] <= ci[key]["ci_high"]


def test_daily_top_k_differs_from_pooled_global_top_k():
    # Jour 1 : uniquement des négatifs très bien notés. Jour 2 : un positif.
    # Le top 10 % global (1 ligne) prend un négatif du jour 1 -> 0 détection.
    # La politique quotidienne (1 alerte par jour) attrape le positif du jour 2.
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    y_score = np.array([0.99, 0.98, 0.2, 0.1, 0.0, 0.3, 0.2, 0.1, 0.0, 0.95])
    dates = pd.to_datetime(
        ["2020-01-01"] * 5 + ["2020-01-02"] * 5
    )
    pooled = evaluate_scores(y_true, y_score, dates=dates)
    daily = daily_top_k_metrics(y_true, y_score, dates)
    assert pooled["precision_at_10pct"] == 0.0
    assert daily["days"] == 2
    assert daily["k"] == 2
    assert daily["hits"] == 1
    assert daily["precision_at_k"] == 0.5
    assert daily["recall_at_k"] == 1.0
    assert pooled["daily_precision_at_10pct"] == 0.5
    assert pooled["daily_recall_at_10pct"] == 1.0
    assert pooled["daily_k"] == 2


def test_daily_metrics_require_valid_dates():
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.1, 0.9, 0.2, 0.8])
    dates = pd.to_datetime(["2020-01-01", None, "2020-01-02", "2020-01-02"])
    with pytest.raises(ValueError, match="date"):
        evaluate_scores(y_true, y_score, dates=dates)


def test_daily_capacity_uses_at_least_one_alert_per_day():
    dates = pd.to_datetime(
        ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02", "2020-01-02"]
    )
    cap = daily_capacity(dates, fraction=0.1)
    # 2 jours : ceil(0.1*2)=1 et ceil(0.1*3)=1 -> 2 alertes.
    assert cap == {"days": 2, "k": 2, "alert_rate": 0.4}
