"""Évaluation : PR-AUC, précision@10 %, rappel@10 % et intervalle bootstrap."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config


def _pct_label(fraction: float) -> str:
    return f"{int(round(fraction * 100))}pct"


def top_k_metrics(
    y_true, y_score, fraction: float = config.TOP_FRACTION
) -> dict:
    """Précision et rappel sur les k = ceil(fraction * n) scores les plus élevés."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true est vide.")
    if len(y_score) != n:
        raise ValueError("y_true et y_score n'ont pas la même longueur.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction doit être dans (0, 1].")

    k = max(1, int(np.ceil(n * fraction)))
    # Tri stable : à scores égaux, l'ordre d'entrée tranche (documenté).
    order = np.argsort(-y_score, kind="mergesort")[:k]
    hits = int(y_true[order].sum())
    total_positives = int(y_true.sum())
    precision = hits / k
    recall = hits / total_positives if total_positives > 0 else 0.0
    return {
        "k": int(k),
        "hits": hits,
        "total_positives": total_positives,
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
    }


def evaluate_scores(
    y_true, y_score, fraction: float = config.TOP_FRACTION
) -> dict:
    """Métriques complètes sur un jeu (test) pour un vecteur de scores."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) == 0:
        raise ValueError("y_true est vide.")
    total_positives = int(y_true.sum())
    base_rate = float(y_true.mean())
    pr_auc = (
        float(average_precision_score(y_true, y_score))
        if total_positives > 0
        else 0.0
    )
    roc_auc = (
        float(roc_auc_score(y_true, y_score))
        if 0 < total_positives < len(y_true)
        else 0.5
    )
    top = top_k_metrics(y_true, y_score, fraction=fraction)
    precision = top["precision_at_k"]
    label = _pct_label(fraction)
    return {
        "n": int(len(y_true)),
        "late_rate": base_rate,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        f"precision_at_{label}": precision,
        f"recall_at_{label}": top["recall_at_k"],
        "k": top["k"],
        "hits": top["hits"],
        "total_positives": total_positives,
        "precision_lift": float(precision / base_rate) if base_rate > 0 else 0.0,
    }


def bootstrap_ci(
    y_true,
    y_score,
    fraction: float = config.TOP_FRACTION,
    n_boot: int = config.BOOTSTRAP_ITERATIONS,
    seed: int = config.RANDOM_STATE,
    confidence: float = config.BOOTSTRAP_CONFIDENCE,
) -> dict:
    """IC bootstrap (percentiles) pour PR-AUC, précision@10 % et rappel@10 %."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true est vide.")

    label = _pct_label(fraction)
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "pr_auc": [],
        f"precision_at_{label}": [],
        f"recall_at_{label}": [],
    }
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        values["pr_auc"].append(float(average_precision_score(yt, ys)))
        top = top_k_metrics(yt, ys, fraction=fraction)
        values[f"precision_at_{label}"].append(top["precision_at_k"])
        values[f"recall_at_{label}"].append(top["recall_at_k"])

    alpha = (1.0 - confidence) / 2.0
    out: dict = {}
    for name, samples in values.items():
        if samples:
            low, high = np.quantile(samples, [alpha, 1.0 - alpha])
            out[name] = {
                "ci_low": float(low),
                "ci_high": float(high),
                "bootstrap_mean": float(np.mean(samples)),
            }
        else:
            out[name] = {
                "ci_low": None,
                "ci_high": None,
                "bootstrap_mean": None,
            }
    out["n_boot"] = int(n_boot)
    out["valid_boot"] = int(len(values["pr_auc"]))
    out["confidence"] = float(confidence)
    return out
