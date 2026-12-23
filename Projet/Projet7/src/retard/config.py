"""Chemins et constantes partagés de l'application."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EXAMPLES_DIR = PROJECT_ROOT / "examples"

MODEL_PATH = MODELS_DIR / "model.joblib"
SAMPLE_ORDERS_PATH = RESULTS_DIR / "sample_orders.json"
EXAMPLE_ORDERS_PATH = EXAMPLES_DIR / "sample_orders.json"

# Part des commandes les plus risquées à signaler (règle métier : capacité 10 %).
TOP_FRACTION = 0.10
