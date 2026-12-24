# Projet 7 — Prédiction de retard de livraison (Olist)

Prédire, **à la validation de la commande** (avant remise au transporteur), la
probabilité que la livraison dépasse la date estimée. Le responsable des
expéditions classe les commandes en attente par risque et traite en priorité
les 10 % les plus risquées.

Étude de conception : [`etude_conception_projet7_retard_livraison.md`](etude_conception_projet7_retard_livraison.md)
Fiche modèle : [`docs/model_card.md`](docs/model_card.md)

## Résultats (jeu de test temporel, 19 294 commandes)

| Modèle | PR-AUC | Précision@10 % | Rappel@10 % | ROC-AUC |
|---|---:|---:|---:|---:|
| a_always_on_time (baseline) | 0,0349 | 0,0000 | 0,0000 | 0,5000 |
| **b_small_logistic (retenu)** | **0,0807** | **0,0772** | **0,2211** | **0,7402** |
| c_logistic_full | 0,0684 | 0,0725 | 0,2077 | 0,6960 |
| d_hist_gradient_boosting | 0,0750 | 0,0762 | 0,2181 | 0,6721 |

- Split temporel 80/20 (77 176 train / 19 294 test), validation sur les 20 %
  les plus récents du train, réentraînement sur tout le train et **évaluation
  unique** sur le test.
- Critère d'acceptation : précision@10 % ≥ 2 × taux de retard du test
  (2 × 0,0349 = 0,0699). Obtenu : 0,0772 → **critère rempli**.
- Détail des variables, garanties anti-fuite, IC bootstrap et limites :
  [`docs/model_card.md`](docs/model_card.md).

## Architecture

```
CSV Olist (DVC) → construction des variables → entraînement + validation
    → models/model.joblib + results/metrics.json (MLflow)
    → API FastAPI (X-API-Key) → interface Streamlit
    → bonus : assistant procédures RAG (Ollama local + sources)
```

- **Côté modèle** : `src/retard/data.py`, `features.py`, `evaluate.py`,
  `train.py`. Aucune colonne de livraison réelle, de transporteur, de statut,
  d'avis ou de paiement n'entre dans `X` ; l'historique vendeur n'utilise que
  les commandes strictement antérieures.
- **Côté application** : contrat d'entrée/sortie (`contract.py`, `predict.py`),
  API (`api/`), interface (`ui/app.py`), tests, Docker.
- **Bonus RAG** : `src/retard/rag.py`, corpus `docs/procedures/`, onglet dédié
  dans Streamlit et route `POST /v1/assistant`. Recherche hybride embeddings
  Ollama locaux (`bge-m3`) + TF-IDF (repli TF-IDF pur si Ollama est absent),
  génération par LLM local (`qwen2.5:1.5b`) avec repli extractif. **L'URL
  Ollama doit être locale**
  (`localhost`, `127.0.0.1`, `::1` ou `host.docker.internal`) : aucune
  question ni aucun extrait ne sort de la machine.

## Contrat entre les deux côtés

- **Entrée** : une commande avec les 11 champs connus à la validation :
  `promised_days`, `purchase_weekday`, `purchase_month`, `distance_km`,
  `weight_g`, `volume_cm3`, `price`, `freight_value`, `category`,
  `seller_past_orders`, `seller_past_late_rate`.
- **Sortie** : probabilité de retard dans `[0, 1]` ; en lot, liste triée par
  risque avec `index`, `rank`, `probability`, `alert` (top 10 %).
- **Artefact modèle** : `models/model.joblib` (non versionné), dictionnaire :

```python
{
    "model": estimateur_sklearn,          # expose predict_proba(X) -> (n, 2)
    "model_name": "b_small_logistic",
    "feature_columns": [...],             # les 11 colonnes du contrat
    "category_vocab": [...],              # catégories apprises sur le train
    "top_fraction": 0.10,
}
```

`Predictor` (`src/retard/predict.py`) construit un DataFrame pandas avec les
colonnes du contrat et appelle `predict_proba` ; toute la préparation
(imputation, standardisation, encodage one-hot) est dans le pipeline sklearn.

## Installation et tests

Prérequis : [`uv`](https://docs.astral.sh/uv/) (Python 3.14 géré par uv).

```powershell
cd Projet/Projet7
uv sync
uv run pytest -q
```

Résultat attendu : **58 tests passent** (contrat, données, variables,
évaluation, entraînement sur petit jeu synthétique, prédiction, API, sécurité,
interface, RAG). La CI GitHub `Projet7 CI` exécute `uv sync --frozen` puis
`uv run pytest -q` sur chaque modification de `Projet/Projet7/**`.

Groupes de dépendances optionnels :

- `dev` (par défaut) : tests (`pytest`, `httpx`) ;
- `mlops` : `mlflow` et `dvc` pour l'entraînement suivi et versionné :
  `uv sync --group mlops`.

## Données et entraînement

Les 9 CSV Olist sont attendus dans `data/` (tgz Kaggle
`olistbr/brazilian-ecommerce`) :

```
olist_orders_dataset.csv          olist_order_items_dataset.csv
olist_products_dataset.csv        olist_customers_dataset.csv
olist_sellers_dataset.csv         olist_geolocation_dataset.csv
product_category_name_translation.csv
olist_order_payments_dataset.csv  olist_order_reviews_dataset.csv
```

Les deux derniers fichiers sont versionnés par DVC mais **ne sont pas lus**
par le pipeline (exclusion volontaire des paiements et des avis). Les fichiers
CSV bruts ne sont pas commités dans Git ; leurs pointeurs `data/*.csv.dvc`,
`dvc.yaml` et `dvc.lock` le sont. Sur un clone neuf sans cache DVC local,
télécharger les CSV depuis Kaggle et les placer dans `data/`, ou configurer un
remote DVC puis `uv run dvc pull`.

```powershell
uv sync --group mlops
uv run dvc repro                 # relance le pipeline (variables, modèles, métriques)
uv run dvc metrics show          # métriques suivies
uv run python -m retard.train    # équivalent direct sans DVC
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Artefacts générés : `models/model.joblib`, `results/metrics.json`,
`results/sample_orders.json` ; suivi MLflow local dans `mlflow.db` et
`mlruns/` (ignorés par Git). Sans `mlflow` installé, l'entraînement fonctionne
et ignore simplement la journalisation.

## Lancer l'API

```powershell
Copy-Item .env.example .env  # optionnel : RETARD_API_KEY
uv run uvicorn retard.api.main:app --port 8000
```

| Méthode | Route | Auth | Rôle |
|---|---|---|---|
| GET | `/health` | non | État du service et du modèle |
| POST | `/v1/predict` | `X-API-Key` | probabilité d'une commande |
| POST | `/v1/predict/batch` | `X-API-Key` | commandes classées par risque + alertes |
| POST | `/v1/assistant` | `X-API-Key` | réponse sourcée sur les procédures (RAG) |

Documentation interactive : http://localhost:8000/docs. Clé par défaut de dev :
`dev-secret-key` (à remplacer via `RETARD_API_KEY`).

## Lancer l'interface

```powershell
uv run streamlit run ui/app.py
```

Deux onglets :

1. **Prédiction des commandes** : dépôt d'un **CSV** (une ligne par commande,
   séparateur virgule ou point-virgule, colonnes du contrat ; `order_id` et
   colonnes en trop ignorés) ou JSON en mode avancé, classement par risque,
   alertes top 10 %, export CSV.
2. **Assistant procédures (RAG)** : question en langage naturel, réponse
   sourcée avec extraits des documents de `docs/procedures/`. Utilise Ollama
   local si disponible (`ollama pull bge-m3`, `ollama pull qwen2.5:1.5b`),
   sinon repli TF-IDF + réponse extractive. Variables optionnelles :
   `RETARD_OLLAMA_URL` (locale uniquement), `RETARD_RAG_EMBED_MODEL`,
   `RETARD_RAG_LLM_MODEL`. Évaluation rapide : `uv run python
   scripts/eval_rag.py` → 6/6 sources attendues en top-1 avec Ollama local
   (`results/rag_eval.json`).

Des commandes d'exemple sont fournies dans `examples/sample_orders.json` et
`results/sample_orders.json`.

## Docker

```powershell
docker compose up --build
```

API sur `:8000`, UI sur `:8501`. Les volumes montent `./models` (doit contenir
`model.joblib`, non versionné) et `./results`. L'URL Ollama des conteneurs
pointe sur `http://host.docker.internal:11434` (Ollama local sur la machine
hôte) ; sans Ollama, l'assistant se rabat sur la recherche TF-IDF et une
réponse extractive.

## Structure

```
Projet7/
├── etude_conception_projet7_retard_livraison.md
├── pyproject.toml / uv.lock / .python-version
├── data/                        # CSV Olist (gitignorés) + pointeurs *.csv.dvc
├── docs/
│   ├── model_card.md            # fiche modèle complétée (métriques réelles)
│   └── procedures/*.md          # corpus RAG des procédures logistiques
├── src/retard/
│   ├── config.py                # chemins, paramètres, cible, RAG, MLflow
│   ├── contract.py              # 11 champs, bornes, normalisation
│   ├── data.py                  # chargement, jointures, cible, split temporel
│   ├── features.py              # variables sans fuite + historique vendeur
│   ├── evaluate.py              # PR-AUC, précision/rappel@10 %, bootstrap
│   ├── train.py                 # candidats, validation, test unique, MLflow
│   ├── predict.py               # chargement du bundle et prédiction
│   ├── rag.py                   # assistant procédures (embeddings + LLM local)
│   └── api/                     # FastAPI (schémas, sécurité, routes)
├── ui/app.py                    # Streamlit (prédiction + assistant RAG)
├── examples/sample_orders.json  # 5 commandes d'exemple
├── results/                     # metrics.json, sample_orders.json, rag_eval.json
├── scripts/eval_rag.py          # évaluation rapide du RAG (6 questions)
├── models/                      # model.joblib (gitignoré)
├── dvc.yaml / dvc.lock / .dvc/  # pipeline et cache DVC local
├── tests/                       # 58 tests pytest
├── Dockerfile / compose.yaml / .env.example
└── README.md
```

## Limites connues

- Olist est une marketplace brésilienne (2016–2018) : le modèle ne se
  transfère pas tel quel à un autre entrepôt ou pays ; une dérive du taux de
  retard est observable sur la période test.
- La précision@10 % reste modeste (7,7 %) et le rappel limité (22 %) :
  l'alerte sert à prioriser un contrôle humain, pas à décider seule.
- Commande multi-articles : montants agrégés, vendeur et catégorie du premier
  article retenus (choix déterministe documenté).
- L'assistant RAG répond uniquement à partir du corpus local
  `docs/procedures/` ; hors de ce corpus, il indique qu'il ne sait pas.
- Sans Ollama local, l'assistant fonctionne en mode extractif (pas de
  reformulation générative) ; la qualité de génération dépend du modèle local
  installé.
