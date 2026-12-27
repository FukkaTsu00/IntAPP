# Projet 7 — Prédiction de retard de livraison (Olist)

Prédire, **à la validation de la commande** (avant remise au transporteur), la
probabilité que la livraison dépasse la date estimée. Le responsable des
expéditions classe les commandes en attente par risque et traite en priorité
les 10 % les plus risquées.

Étude de conception : [`etude_conception_projet7_retard_livraison.md`](etude_conception_projet7_retard_livraison.md)
Fiche modèle : [`docs/model_card.md`](docs/model_card.md)

## Résultats (protocole temporel purgé, test réservé au modèle retenu + baselines)

Le taux de retard du test est de **3,4933 %** (674 retards / 19 294 commandes),
soit un seuil d'acceptation de **0,0699** (2 × 3,4933 %).

| Modèle | Validation mature PR-AUC | Validation précision quotidienne@10 % | Test PR-AUC | Test précision quotidienne@10 % | Test rappel quotidien@10 % |
|---|---:|---:|---:|---:|---:|
| `a_always_on_time` (baseline, 0 alerte) | 0,0390 | 0,0000 | 0,0349 | 0,0000 | 0,0000 |
| `e_rule_promised_days` (baseline règle) | 0,0362 | 0,0263 | 0,1203 | 0,0805 | 0,2359 |
| `b_small_logistic` (**retenu**, 4 variables / 11) | **0,1027** | **0,1096** | 0,0767 | 0,0542 | 0,1588 |
| `c_logistic_full` | 0,0720 | 0,0935 | non évalué | non évalué | non évalué |
| `d_hist_gradient_boosting` | 0,0698 | 0,1015 | non évalué | non évalué | non évalué |

- **Découpage** : 80/20 temporel par date d'achat (77 176 train / 19 294 test).
  Dans le train, les 20 % les plus récents servent de validation. Les labels
  sont purgés par `outcome_available_ts < début de la période évaluée` :
  57 641 lignes de train-core (sur 61 740) pour entraîner les candidats,
  13 400 lignes de validation matures (sur 15 436) pour sélectionner, et
  75 128 lignes de train (sur 77 176) pour réentraîner le modèle final.
- **Sélection** : `b_small_logistic` maximise la PR-AUC de validation mature
  (0,1027). Les candidats non retenus ne sont pas évalués sur le test.
- **Critère d'acceptation (quotidien)** : précision quotidienne@10 % ≥ 2 ×
  taux de retard du test. Obtenu pour le modèle retenu : **0,0542** (107 alertes
  correctes / 1 975 alertes) contre **0,0699** requis → **critère NON rempli**.
  L'agrégat global (pooled) donne 0,0674 (130 / 1 930), également sous le seuil.
  L'IC bootstrap 95 % par jour de la précision quotidienne est
  **[0,0434 ; 0,0654]**, entièrement sous le seuil.
- **Baseline règle** : la règle simple « délai promis le plus court = plus
  risqué » (score = −`promised_days`, sans apprentissage) est faible en
  validation (PR-AUC 0,0362) mais obtient sur le test une précision
  quotidienne@10 % de 0,0805 (159 / 1 975) et pooled 0,1430 (276 / 1 930).
  Elle passe le seuil sur ce test alors que le modèle sélectionné échoue : le
  protocole de sélection ne peut pas choisir la règle sur la seule validation.
  C'est un signal de dérive temporelle à investiguer avant tout déploiement.
- **Variables utilisées** : le modèle retenu n'utilise que 4 des 11 champs du
  contrat (`promised_days`, `distance_km`, `weight_g`, `freight_value`) ; les
  7 autres (`purchase_weekday`, `purchase_month`, `volume_cm3`, `price`,
  `category`, `seller_past_orders`, `seller_past_late_rate`) sont inutilisés
  par ce candidat. Les modèles `c` et `d` les exploitent mais font moins bien
  en validation.
- Détail du protocole, IC bootstrap et limites : [`docs/model_card.md`](docs/model_card.md).

## Architecture

```
CSV Olist (DVC) → construction des variables → entraînement + validation
    → models/model.joblib + results/metrics.json (MLflow)
    → API FastAPI (X-API-Key) → interface Streamlit
    → bonus : assistant procédures RAG (Ollama local + sources)
```

- **Côté modèle** : `src/retard/data.py`, `features.py`, `evaluate.py`,
  `train.py`. Aucune colonne de livraison réelle, de transporteur, de statut,
  d'avis ou de paiement n'entre dans `X`. L'historique vendeur est causal :
  `seller_past_orders` compte les achats strictement antérieurs et
  `seller_past_late_rate` ne regarde que les issues **déjà connues** avant
  l'achat courant (`outcome_available_ts < purchase_ts`), jamais les commandes
  encore en transit. Les labels d'entraînement sont purgés de la même façon
  avant chaque période évaluée.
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

Le modèle retenu `b_small_logistic` n'exploite que 4 des 11 colonnes du
contrat (`promised_days`, `distance_km`, `weight_g`, `freight_value`) ; les 7
autres restent acceptées par l'API/UI mais ont un coefficient nul dans ce
candidat.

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

Résultat attendu : **64 tests passent** (contrat, données, variables,
évaluation quotidienne/agrégée, entraînement sur petit jeu synthétique,
prédiction, API, sécurité, interface, RAG). La CI GitHub `Projet7 CI`
exécute `uv sync --frozen` puis `uv run pytest -q` sur chaque modification de
`Projet/Projet7/**`. Aucun statut de CI n'est revendiqué dans ce fichier :
vérifier l'onglet Actions du dépôt pour le commit courant.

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
│   ├── data.py                  # chargement, jointures, cible, split temporel, purge des labels
│   ├── features.py              # variables sans fuite + historique vendeur causal (issues connues)
│   ├── evaluate.py              # PR-AUC, précision/rappel@10 % global et quotidien, bootstrap par jour
│   ├── train.py                 # candidats + règle baseline, validation mature, test réservé
│   ├── predict.py               # chargement du bundle et prédiction
│   ├── rag.py                   # assistant procédures (embeddings + LLM local)
│   └── api/                     # FastAPI (schémas, sécurité, routes)
├── ui/app.py                    # Streamlit (prédiction + assistant RAG)
├── examples/sample_orders.json  # 5 commandes d'exemple
├── results/                     # metrics.json, sample_orders.json, rag_eval.json
├── scripts/eval_rag.py          # évaluation rapide du RAG (6 questions)
├── models/                      # model.joblib (gitignoré)
├── dvc.yaml / dvc.lock / .dvc/  # pipeline et cache DVC local
├── tests/                       # 64 tests pytest
├── Dockerfile / compose.yaml / .env.example
└── README.md
```

## Limites connues

- Olist est une marketplace brésilienne (2016–2018) : le modèle ne se
  transfère pas tel quel à un autre entrepôt ou pays ; une dérive du taux de
  retard est observable sur la période test.
- **Critère d'acceptation non rempli** après correction de la fuite et
  évaluation quotidienne : précision quotidienne@10 % de 5,4 % contre 7,0 %
  requis (IC 95 % [4,3 % ; 6,5 %]). Le modèle ne doit pas être déployé tel
  quel ; il est conservé comme artefact d'étude reproductible.
- Le baseline règle (`-promised_days`) fait mieux que le modèle sur ce test
  (précision quotidienne@10 % 8,1 %, pooled 14,3 %) mais s'effondre en
  validation : le signal du délai promis change de sens entre périodes, ce qui
  interdit de le déployer sans validation glissante récente.
- Le modèle retenu n'utilise que 4 des 11 variables du contrat ; les 7 autres
  sont ignorées par `b_small_logistic` (les candidats `c` et `d` les testent
  mais ont une PR-AUC de validation plus faible).
- Commande multi-articles : montants agrégés, vendeur et catégorie du premier
  article retenus (choix déterministe documenté).
- Seules les commandes livrées sont modélisées ; les annulées ou sans date de
  livraison sont hors périmètre.
- L'assistant RAG répond uniquement à partir du corpus local
  `docs/procedures/` ; hors de ce corpus, il indique qu'il ne sait pas.
- Sans Ollama local, l'assistant fonctionne en mode extractif (pas de
  reformulation générative) ; la qualité de génération dépend du modèle local
  installé.
