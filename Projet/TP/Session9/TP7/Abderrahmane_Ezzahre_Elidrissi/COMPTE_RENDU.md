
# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** …  ·  **Membres :** Abderrahmane Ezzahre Elidrissi  ·  **Date :** 01/12/2026

## 1. Mise en place

Chemin du fichier CI : `.github/workflows/ci.yml`

Dernière ligne de `python -m pytest` après la mise en place :

```text
50 passed, 6 warnings
```

## 2. Sprint 1 : le fichier ci.yml

Fichier `.github/workflows/ci.yml` :

```yaml
name: ci

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

defaults:
  run:
    working-directory: Projet/TP/Session9/TP7

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v5

      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: Projet/TP/Session9/TP7/requirements.txt

      - run: python -m pip install -r requirements.txt
      - run: python -m pip install -e .
      - run: ruff check maintai tests ui
      - run: python -m maintai.dataset
      - run: python -m maintai.train
      - run: python -m pytest

      - uses: actions/upload-artifact@v6
        with:
          name: maintai-modele
          path: |
            Projet/TP/Session9/TP7/models/
            Projet/TP/Session9/TP7/data/sensors.csv

  image:
    needs: test
    runs-on: ubuntu-latest

    permissions:
      contents: read
      packages: write

    steps:
      - uses: actions/checkout@v5

      - run: docker build -t maintai:ci .

      - name: Publier l'image (tags v* seulement)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le premier run de la pull request :

| Question | Réponse |
|---|---|
| Lien du run | https://github.com/FukkaTsu00/IntAPP/actions/runs/46742738823 |
| Durée | Environ 2 min 20 s |
| Étape en échec | Aucune sur le run final |
| Étapes et job skipped | Aucune étape en échec sur ce run |
| Tests en échec | Aucun |

**Piège :** Si `ci.yml` reste dans `TP/TP7/.github/workflows/`, GitHub Actions ne détecte pas le workflow. Les fichiers de workflow doivent se trouver dans `.github/workflows/` à la racine du dépôt.

Il ne faut pas fusionner une pull request rouge, car cela signifie qu'une ou plusieurs vérifications automatiques ont échoué. Il faut corriger les erreurs avant la fusion.

## 3. Sprint 2 : surveiller

Réponse de `GET /stats` après les essais :

```json
{
  "requests": 51,
  "errors": 0,
  "mean_latency_ms": 51.0,
  "by_status": {
    "200": 51
  }
}
```

Résultat de la détection de dérive sur les relevés normaux :

```text
50 relevés reçus, comparés à 5000 relevés d'entraînement
temperature_c    écart  0.02   ok
vibration_mm_s   écart  0.06   ok
load_pct         écart  0.02   ok
runtime_hours    écart  0.12   ok
Pas de dérive.
```

| Relevés envoyés | Commande | Sortie de drift | Code de sortie |
|---|---|---|---|
| Normaux | `python -m maintai.simulate --key maint` | Écarts faibles, aucune dérive | 0 |
| Plus chauds | `python -m maintai.simulate --key maint --hotter 15 --seed 2` | À compléter avec la sortie réelle | À vérifier |

Le run de la pull request après le sprint 2 : CI réussie, environ 2 min 27 s (run #4).

Les logs API et les résultats de simulation chaude sont à compléter à partir des sorties réelles du terminal.

## 4. Sprint 3 : publier et déployer

Images publiées :

```text
ghcr.io/fukkatsu00/maintai:v0.5.0
ghcr.io/fukkatsu00/maintai:v0.5.1
```

Déploiement réalisé sur mon propre PC, dans le dossier `C:\Users\hp\maintai-prod`.

Sortie de `docker compose ps` après le retour arrière :

```text
NAME                 IMAGE                               COMMAND                  SERVICE   STATUS
maintai-prod-api-1   ghcr.io/fukkatsu00/maintai:v0.5.0   uvicorn maintai.api…     api       Up
maintai-prod-ui-1    ghcr.io/fukkatsu00/maintai:v0.5.0   python -m streamlit…     ui        Up
```

| Essai depuis un autre PC | Adresse utilisée | Réponse |
|---|---|---|
| GET /health | Non testé depuis un autre PC | Non vérifié |
| Interface Streamlit | Non testé depuis un autre PC | Non vérifié |
| simulate --url ... --hotter 15 | Non testé depuis un autre PC | Non vérifié |

La communication entre deux PC n'a pas été testée, car aucun autre PC n'était disponible pendant la démonstration.

Mise à jour et retour arrière :

| Étape | Valeur de MAINTAI_IMAGE | Version affichée dans /docs | Durée |
|---|---|---|---|
| Version initiale | `ghcr.io/fukkatsu00/maintai:v0.5.0` | v0.5.0 | Non mesurée |
| Version 2 | `ghcr.io/fukkatsu00/maintai:v0.5.1` | v0.5.1 | 222,5 s |
| Retour arrière | `ghcr.io/fukkatsu00/maintai:v0.5.0` | v0.5.0 | 13,9 s |

L'API a répondu avec le code HTTP `200 OK` après la mise à jour et le retour arrière.

Le PC de déploiement a besoin de Docker, Docker Compose, d'un fichier `.env`, du fichier `compose.yaml`, du dossier `models/` et des données nécessaires. Il n'a pas besoin de Python, du code source du projet ou de l'environnement virtuel Python.

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

| Critère | Notre chaîne | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | Local ou serveur Docker | Cluster Kubernetes | Cloud Azure |
| Installation ou coût | Outils gratuits, infrastructure à gérer | Cluster Kubernetes nécessaire, administration complexe | Ressources Azure facturées |
| Suivi des expériences | MLflow | Kubeflow et outils associés | Azure ML tracking |
| Pipeline d'entraînement planifié | GitHub Actions et scripts | Kubeflow Pipelines | Azure ML Pipelines |
| Mise en service du modèle | Docker et API FastAPI | KServe ou autre service | Managed Online Endpoints |
| Surveillance | Logs, `/stats`, détection de dérive | Monitoring à configurer | Outils Azure intégrés |
| Quand ça vaut la complexité | Petits et moyens projets | Pipelines distribués et Kubernetes | Projets cloud et besoins industriels |

Pour MaintAI aujourd'hui, je recommande de conserver notre chaîne actuelle, car elle est simple, économique et suffisante pour le projet. Je choisirais Kubeflow si plusieurs pipelines distribués nécessitaient Kubernetes, ou Azure ML si le projet devait évoluer vers une infrastructure cloud managée.

## 6. Décision : l'ADR 006

L'image Docker est publiée sur GitHub Container Registry lors de la création d'un tag de version `v*`, puis téléchargée sur le PC de déploiement avec Docker Compose. Le modèle est fourni séparément dans le dossier `models/`, et le retour à une ancienne version s'effectue en modifiant `MAINTAI_IMAGE` dans `.env`, puis en relançant les conteneurs.

## 7. Questions de compréhension

1. **Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?**

   Elle vérifie la qualité du code, le linting, l'entraînement du modèle, les tests automatisés et la construction de l'image Docker. Elle ne garantit pas que les prédictions seront correctes dans toutes les situations réelles de production.

2. **Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?**

   Pour éviter de publier une image à chaque modification du code et garantir que les images publiées correspondent à des versions identifiées et validées.

3. **Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?**

   Il vient du secret automatique `GITHUB_TOKEN`, fourni par GitHub Actions et utilisé pour s'authentifier auprès de GitHub Container Registry.

4. **`/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?**

   La surveillance métier et la détection de dérive peuvent identifier une dégradation des données ou des prédictions. Le endpoint `/health` vérifie principalement que le service fonctionne techniquement.

## 8. Le rendu Git

- Lien de la pull request : https://github.com/FukkaTsu00/IntAPP/pull/5
- La CI est verte sur la pull request : oui
- Le tag `tp7` existe sur GitHub : à vérifier
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? à vérifier

## 9. Ce qui reste flou

La communication entre deux ordinateurs et la détection de dérive depuis un PC externe n'ont pas été testées. Le déploiement, la mise à jour de version et le retour arrière ont toutefois été réalisés localement avec Docker Compose.
