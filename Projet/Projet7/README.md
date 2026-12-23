# Projet 7 — Prédiction de retard de livraison (côté application)

Prédire, **à la validation de la commande** (avant remise au transporteur), la
probabilité que la livraison dépasse la date estimée. Le responsable des
expéditions classe les commandes en attente par risque et traite en priorité
les 10 % les plus risquées.

Étude de conception : [`etude_conception_projet7_retard_livraison.md`](etude_conception_projet7_retard_livraison.md)

## Répartition du travail

- **Côté modèle (binôme)** : données Olist, cible `retard`, variables sans
  fuite, découpage temporel, entraînement/évaluation, `models/model.joblib`,
  `results/metrics.json`.
- **Côté application (ce dépôt)** : contrat d'entrée, API FastAPI, interface
  Streamlit, tests, Docker, documentation.

## Contrat entre les deux côtés

- **Entrée** : une commande avec les 11 champs connus à la validation :
  `promised_days`, `purchase_weekday`, `purchase_month`, `distance_km`,
  `weight_g`, `volume_cm3`, `price`, `freight_value`, `category`,
  `seller_past_orders`, `seller_past_late_rate`.
- **Sortie** : probabilité de retard dans `[0, 1]` ; en lot, liste triée par
  risque avec `index`, `rank`, `probability`, `alert` (top 10 %).
- **Artefact modèle** : `models/model.joblib` (non versionné), contenant un
  dictionnaire :

```python
{
    "model": estimateur_sklearn,          # expose predict_proba(X) -> (n, 2)
    "model_name": "nom lisible",
    "feature_columns": [...],             # les 11 colonnes du contrat
    "top_fraction": 0.10,                 # optionnel
}
```

`Predictor` (`src/retard/predict.py`) construit un DataFrame pandas avec les
colonnes du contrat et appelle `predict_proba` ; toute la préparation
(encodage de `category`, etc.) doit être dans l'estimateur (pipeline sklearn).
Tant que `models/model.joblib` n'existe pas, `/health` indique
`model_loaded: false` et les routes de prédiction renvoient `503`.

## Installation et tests

Prérequis : [`uv`](https://docs.astral.sh/uv/) (Python 3.14 géré par uv).

```powershell
cd Projet/Projet7
uv sync
uv run pytest -q
```

## Lancer l'API

```powershell
Copy-Item .env.example .env  # optionnel : RETARD_API_KEY
uv run uvicorn retard.api.main:app --port 8000
```

| Méthode | Route | Auth | Rôle |
|---|---|---|---|
| GET | `/health` | non | état du service et du modèle |
| POST | `/v1/predict` | `X-API-Key` | probabilité d'une commande |
| POST | `/v1/predict/batch` | `X-API-Key` | commandes classées par risque + alertes |

Documentation interactive : http://localhost:8000/docs. Clé par défaut de dev :
`dev-secret-key` (à remplacer via `RETARD_API_KEY`).

## Lancer l'interface

```powershell
uv run streamlit run ui/app.py
```

L'interface accepte un **CSV** (une ligne par commande, séparateur virgule ou
point-virgule, colonnes du contrat ; un modèle téléchargeable est proposé) ou
du JSON en mode avancé, puis affiche le classement par risque, les alertes
top 10 % et un export CSV des résultats. Des commandes d'exemple sont dans
`examples/sample_orders.json`.

## Docker

```powershell
docker compose up --build
```

API sur `:8000`, UI sur `:8501`. Le volume `./models` doit contenir
`model.joblib` une fois fourni par le côté modèle.

## Structure

```
Projet7/
├── etude_conception_projet7_retard_livraison.md
├── pyproject.toml / uv.lock / .python-version
├── data/                               # CSV Olist (côté modèle, gitignoré)
├── src/retard/
│   ├── config.py                       # chemins et top_fraction
│   ├── contract.py                     # 11 champs, bornes, normalisation
│   ├── predict.py                      # chargement du bundle et prédiction
│   └── api/                            # FastAPI (schémas, sécurité, routes)
├── ui/app.py                           # Streamlit (CSV/JSON, alertes)
├── examples/sample_orders.json         # 5 commandes d'exemple
├── tests/                              # pytest (contrat, prédiction, API, UI)
├── docs/ci_workflow.yml                # workflow GitHub Actions (à copier)
├── docs/model_card.md                  # fiche modèle (à compléter côté modèle)
├── Dockerfile / compose.yaml / .env.example
└── README.md / AGENTS.md
```

## Limites connues

- L'application est prête ; les prédictions réelles dépendent du
  `models/model.joblib` fourni par le côté modèle.
- Les commandes d'exemple de `examples/` ne servent qu'à la démonstration de
  l'interface (pas à l'entraînement).
- Olist est une marketplace brésilienne (2016–2018) : le modèle ne se
  transfère pas tel quel à un autre entrepôt.
