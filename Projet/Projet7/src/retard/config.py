"""Configuration partagée du projet 7 (prédiction de retard de livraison)."""

from __future__ import annotations

from pathlib import Path

# Racine du dossier Projet7 (src/retard/config.py -> parents[2] = Projet7)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EXAMPLES_DIR = PROJECT_ROOT / "examples"

# Fichiers Olist utilisés (les avis et paiements sont volontairement exclus).
ORDERS_FILE = "olist_orders_dataset.csv"
ITEMS_FILE = "olist_order_items_dataset.csv"
PRODUCTS_FILE = "olist_products_dataset.csv"
CUSTOMERS_FILE = "olist_customers_dataset.csv"
SELLERS_FILE = "olist_sellers_dataset.csv"
GEOLOCATION_FILE = "olist_geolocation_dataset.csv"
CATEGORY_TRANSLATION_FILE = "product_category_name_translation.csv"

# Cible : retard = 1 si la livraison réelle dépasse la date estimée (comparaison par jour).
TARGET = "retard"

# Reproductibilité et découpage temporel (80 % ancien / 20 % récent).
RANDOM_STATE = 42
TRAIN_FRACTION = 0.8

# La partie la plus récente du train sert de validation pour choisir le modèle
# (le test n'est utilisé qu'une seule fois, après la sélection).
VALIDATION_FRACTION = 0.2

# Politique opérationnelle : alerter sur les 10 % de commandes les plus risquées.
TOP_FRACTION = 0.10

# Critère d'acceptation opérationnel : précision quotidienne@10 % (top 10 %
# appliqué chaque jour) >= 2 x taux de retard du test. L'agrégat global est
# conservé comme métrique secondaire, pas comme critère.
ACCEPTANCE_MULTIPLIER = 2.0

# Catégories conservées telles quelles ; les autres deviennent "autre".
TOP_CATEGORIES = 30

# Intervalle de confiance bootstrap.
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_CONFIDENCE = 0.95

# Artefacts produits par l'entraînement.
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.json"
SAMPLE_PATH = RESULTS_DIR / "sample_orders.json"
SAMPLE_ORDERS_PATH = SAMPLE_PATH
EXAMPLE_ORDERS_PATH = EXAMPLES_DIR / "sample_orders.json"

# Assistant procédures (bonus RAG) : corpus local et LLM local Ollama.
PROCEDURES_DIR = PROJECT_ROOT / "docs" / "procedures"
RAG_TOP_K = 3
RAG_EMBED_MODEL = "bge-m3:latest"
RAG_LLM_MODEL = "qwen2.5:1.5b"
RAG_OLLAMA_URL = "http://localhost:11434"
RAG_TIMEOUT_SECONDS = 120

# Suivi MLflow (base SQLite + artefacts locaux dans le dossier du projet).
MLFLOW_EXPERIMENT = "retard-livraison"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# Colonnes interdites comme variables (fuite de données) - jamais dans X.
LEAKAGE_COLUMNS = (
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_status",
    "order_approved_at",
    "review_score",
    "review_comment_message",
    "payment_type",
    "payment_value",
    "payment_installments",
)
