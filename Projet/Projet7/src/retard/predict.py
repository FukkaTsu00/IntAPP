"""Interface de prédiction consommée par l'API et l'interface.

Contrat avec le côté modèle :
- un fichier `models/model.joblib` contenant un dictionnaire :
    {
      "model": estimateur sklearn exposant predict_proba(X) -> array (n, 2),
      "model_name": "nom lisible",
      "feature_columns": [les 11 colonnes du contrat, dans l'ordre attendu],
      "top_fraction": 0.10 (optionnel),
    }
- l'estimateur reçoit un DataFrame pandas avec les colonnes du contrat
  (types numériques + `category` en texte) et renvoie P(retard=1) en colonne 1.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config
from .contract import FEATURE_COLUMNS, normalize_category_value


class Predictor:
    """Charge le bundle du modèle et prédit la probabilité de retard."""

    def __init__(self, bundle: dict[str, Any], path: str | Path | None = None):
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError("Bundle de modèle invalide : clé 'model' manquante.")
        self.bundle = bundle
        self.path = Path(path) if path is not None else None
        self.model = bundle["model"]
        self.model_name = str(bundle.get("model_name", "unknown"))
        self.feature_columns = list(
            bundle.get("feature_columns", FEATURE_COLUMNS)
        )
        self.category_vocab = set(bundle.get("category_vocab", []))
        missing = [c for c in FEATURE_COLUMNS if c not in self.feature_columns]
        if missing:
            raise ValueError(
                f"Bundle invalide : colonnes du contrat manquantes {missing}"
            )
        self.top_fraction = float(
            bundle.get("top_fraction", config.TOP_FRACTION)
        )
        if not 0.0 < self.top_fraction <= 1.0:
            raise ValueError("top_fraction doit être dans (0, 1].")

    @classmethod
    def load(cls, path: str | Path = config.MODEL_PATH) -> "Predictor":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {path}. "
                "Le côté modèle doit fournir models/model.joblib."
            )
        return cls(joblib.load(path), path=path)

    def _prepare_row(self, order: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(order, dict):
            raise TypeError("Une commande doit être un dictionnaire.")
        missing = [col for col in FEATURE_COLUMNS if col not in order]
        if missing:
            raise ValueError(f"Champs manquants dans la commande : {missing}")

        row: dict[str, Any] = {}
        for col in self.feature_columns:
            value = order[col]
            if col == "category":
                category = normalize_category_value(value)
                if self.category_vocab and category not in self.category_vocab:
                    category = "autre"
                row[col] = category
            else:
                try:
                    numeric = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Valeur numérique invalide pour '{col}' : {value!r}"
                    ) from exc
                if not math.isfinite(numeric):
                    raise ValueError(
                        f"Valeur non finie pour '{col}' : {value!r}"
                    )
                row[col] = numeric
        return row

    def _frame(self, orders: list[dict[str, Any]]) -> pd.DataFrame:
        rows = [self._prepare_row(order) for order in orders]
        return pd.DataFrame(rows, columns=self.feature_columns)

    def predict(self, order: dict[str, Any]) -> float:
        """Probabilité de retard (entre 0 et 1) pour une commande du contrat."""
        frame = self._frame([order])
        probability = self.model.predict_proba(frame)[0, 1]
        return float(probability)

    def predict_batch(self, orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Classe les commandes par risque décroissant.

        Retourne une liste triée ; chaque élément contient `index` (position
        dans `orders`), `rank` (1 = plus risqué), `probability` et `alert`
        (True pour les `top_fraction` commandes les plus risquées).
        """
        if not isinstance(orders, (list, tuple)):
            raise TypeError("orders doit être une liste de dictionnaires.")
        if len(orders) == 0:
            return []

        frame = self._frame(list(orders))
        probabilities = self.model.predict_proba(frame)[:, 1]
        n = len(probabilities)
        k = max(1, int(np.ceil(n * self.top_fraction)))
        order_index = np.argsort(-probabilities, kind="mergesort")
        ranked = []
        for rank, idx in enumerate(order_index, start=1):
            ranked.append(
                {
                    "index": int(idx),
                    "rank": int(rank),
                    "probability": float(probabilities[idx]),
                    "alert": bool(rank <= k),
                }
            )
        return ranked
