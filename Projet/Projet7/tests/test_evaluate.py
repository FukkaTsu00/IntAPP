import numpy as np

from retard.evaluate import bootstrap_ci, evaluate_scores, top_k_metrics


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
    y_true = rng.integers(0, 2, size=300)
    y_score = y_true + rng.normal(0, 0.5, size=300)
    ci = bootstrap_ci(y_true, y_score, n_boot=40, seed=1)
    assert ci["valid_boot"] > 0
    for key in ("pr_auc", "precision_at_10pct", "recall_at_10pct"):
        assert ci[key]["ci_low"] <= ci[key]["ci_high"]
