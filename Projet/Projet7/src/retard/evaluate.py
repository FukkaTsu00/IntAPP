"""Évaluation : PR-AUC, précision/rappel@10 % global et quotidien, bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config


def _pct_label(fraction: float) -> str:
    return f"{int(round(fraction * 100))}pct"


def _normalized_dates(dates) -> np.ndarray:
    values = pd.to_datetime(pd.Series(dates), errors="coerce")
    if values.isna().any():
        raise ValueError("dates contient une date manquante ou invalide.")
    return values.dt.normalize().to_numpy(dtype="datetime64[ns]")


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


def daily_capacity(
    dates, fraction: float = config.TOP_FRACTION
) -> dict:
    """Nombre d'alertes si la capacité `fraction` est appliquée chaque jour.

    Utile pour les baselines qui n'émettent aucune alerte : la capacité
    quotidienne reste la même (au moins une alerte par jour).
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction doit être dans (0, 1].")
    day_values = _normalized_dates(dates)
    if len(day_values) == 0:
        raise ValueError("dates est vide.")
    _, counts = np.unique(day_values, return_counts=True)
    ks = np.maximum(1, np.ceil(counts * fraction).astype(int))
    total_k = int(ks.sum())
    return {
        "days": int(len(counts)),
        "k": total_k,
        "alert_rate": float(total_k / len(day_values)),
    }


def daily_top_k_metrics(
    y_true, y_score, dates, fraction: float = config.TOP_FRACTION
) -> dict:
    """Précision/rappel@k opérationnels en appliquant le top k **chaque jour**.

    Une journée correspond à une date d'achat (jour calendaire). Pour chaque
    jour, k_j = ceil(fraction * n_j) commandes les plus risquées sont alertées
    (au moins une). Les totaux sont agrégés micro (somme des alertes et des
    retards détectés), ce qui correspond à la charge quotidienne réelle.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true est vide.")
    if len(y_score) != n:
        raise ValueError("y_true et y_score n'ont pas la même longueur.")
    if len(dates) != n:
        raise ValueError("dates et y_true n'ont pas la même longueur.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction doit être dans (0, 1].")

    day_values = _normalized_dates(dates)
    total_hits = 0
    total_k = 0
    total_positives = 0
    days = 0
    for day in pd.unique(day_values):
        mask = day_values == day
        top = top_k_metrics(y_true[mask], y_score[mask], fraction=fraction)
        total_hits += top["hits"]
        total_k += top["k"]
        total_positives += top["total_positives"]
        days += 1

    return {
        "n": int(n),
        "days": int(days),
        "k": int(total_k),
        "hits": int(total_hits),
        "total_positives": int(total_positives),
        "precision_at_k": float(total_hits / total_k) if total_k else 0.0,
        "recall_at_k": (
            float(total_hits / total_positives) if total_positives else 0.0
        ),
        "alert_rate": float(total_k / n) if n else 0.0,
    }


def evaluate_scores(
    y_true,
    y_score,
    fraction: float = config.TOP_FRACTION,
    dates=None,
) -> dict:
    """Métriques complètes sur un jeu (test) pour un vecteur de scores.

    Si `dates` est fourni (dates d'achat), ajoute les métriques quotidiennes
    `daily_precision_at_*`, `daily_recall_at_*` et `daily_k` : le top 10 % est
    appliqué jour par jour, comme la politique d'alerte en production.
    """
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
    result = {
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
    if dates is not None:
        daily = daily_top_k_metrics(y_true, y_score, dates, fraction=fraction)
        result[f"daily_precision_at_{label}"] = daily["precision_at_k"]
        result[f"daily_recall_at_{label}"] = daily["recall_at_k"]
        result["daily_k"] = daily["k"]
        result["daily_hits"] = daily["hits"]
        result["daily_days"] = daily["days"]
        result["daily_alert_rate"] = daily["alert_rate"]
    return result


def bootstrap_ci(
    y_true,
    y_score,
    fraction: float = config.TOP_FRACTION,
    n_boot: int = config.BOOTSTRAP_ITERATIONS,
    seed: int = config.RANDOM_STATE,
    confidence: float = config.BOOTSTRAP_CONFIDENCE,
    dates=None,
) -> dict:
    """IC bootstrap (percentiles) pour PR-AUC, précision@10 % et rappel@10 %.

    Les métriques globales sont bootstrapées par lignes. Si `dates` est fourni,
    les métriques quotidiennes sont bootstrapées par grappes de journées
    (tirages avec remise des jours entiers), conformément à la politique
    d'alerte quotidienne.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true est vide.")

    label = _pct_label(fraction)
    daily_precision_key = f"daily_precision_at_{label}"
    daily_recall_key = f"daily_recall_at_{label}"
    day_groups: list[np.ndarray] | None = None
    if dates is not None:
        if len(dates) != n:
            raise ValueError("dates et y_true n'ont pas la même longueur.")
        day_values = _normalized_dates(dates)
        codes, _ = pd.factorize(day_values, sort=True)
        day_groups = [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]

    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "pr_auc": [],
        f"precision_at_{label}": [],
        f"recall_at_{label}": [],
    }
    if day_groups is not None:
        values[daily_precision_key] = []
        values[daily_recall_key] = []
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

        if day_groups is not None:
            sampled_days = rng.integers(0, len(day_groups), size=len(day_groups))
            hits = k = positives = 0
            for day_idx in sampled_days:
                rows = day_groups[int(day_idx)]
                top_day = top_k_metrics(
                    y_true[rows], y_score[rows], fraction=fraction
                )
                hits += top_day["hits"]
                k += top_day["k"]
                positives += top_day["total_positives"]
            if positives > 0 and k > 0:
                values[daily_precision_key].append(hits / k)
                values[daily_recall_key].append(hits / positives)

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
