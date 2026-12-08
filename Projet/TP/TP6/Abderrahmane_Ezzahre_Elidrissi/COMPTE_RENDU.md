# Compte rendu · TP6 : conteneuriser MaintAI (Docker, Docker Compose)

**Groupe :** G2 · **Membres :** Abderrahmane Ezzahre Elidrissi · **Date :** 24/11/2026

---

## 1. Mise en place (dans `TP/TP6`)

Sortie de `docker run hello-world` :

```text
Hello from Docker!
This message shows that your installation appears to be working correctly.
```

Sortie de `docker version` :

```text
Client:
 Version: 29.8.2
 API version: 1.56
 OS/Arch: windows/amd64
 Context: desktop-linux

Server: Docker Desktop 4.94.0 (241994)
 Engine:
  Version: 29.8.2
  API version: 1.56
  OS/Arch: linux/amd64
```

Dernière ligne de `python -m pytest` après la mise en place :

```text
5 failed, 33 passed, 4 warnings in 40.86s
```

---

## 2. Image et conteneur (pendant le premier build)

**1. Quelle différence entre une image et un conteneur ?**

Une image est un modèle figé contenant le système de base, Python, les bibliothèques et le code nécessaires à l'application. Un conteneur est une instance exécutable et isolée de cette image, avec ses propres processus et son environnement réseau.

**2. Pourquoi `COPY requirements-docker.txt` est-il placé avant `COPY maintai` ?**

Docker met en cache chaque couche construite et réutilise les couches qui n'ont pas changé. Placer `requirements-docker.txt` et l'installation des dépendances avant la copie du code évite de retélécharger et réinstaller les bibliothèques à chaque modification du code Python.

**3. Pourquoi `requirements-docker.txt` contient-il `scikit-learn==1.8.0` et pas `scikit-learn>=1.5` ?**

Pour garantir la reproductibilité de l'environnement et éviter les problèmes de compatibilité entre la version de scikit-learn utilisée pour entraîner le modèle et celle utilisée dans le conteneur.

**4. Pourquoi ni `mlflow`, ni `dvc`, ni `pytest` dans l'image ?**

Ce sont des outils utilisés pour le développement, le suivi des expériences, la gestion des données ou les tests, mais ils ne sont pas nécessaires pour exécuter l'application en production. Les exclure permet également de réduire la taille de l'image et le temps de build.

---

## 3. Sprint 1 : le Dockerfile

Notre `Dockerfile` :

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY maintai ./maintai
COPY ui ./ui

ENV MAINTAI_MODELS_DIR=/app/models
ENV MAINTAI_DATA_PATH=/app/data/sensors.csv

EXPOSE 8000

CMD ["uvicorn", "maintai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

| Build | Durée | Taille de l'image |
|---|---:|---:|
| Premier build | 151,4 s | 1,13 GB |
| Après modification de `maintai/predict.py` | 0,7 s | 1,13 GB |

**Que signifie `CACHED` dans le journal du second build ?**

`CACHED` signifie que Docker a réutilisé une couche déjà construite sans réexécuter l'instruction correspondante. Comme `requirements-docker.txt` n'a pas changé, Docker n'a pas réinstallé les dépendances. Il a uniquement reconstruit les couches à partir de la première modification du code, ce qui a réduit le temps de build de 151,4 secondes à seulement 0,7 seconde.

---

## 4. Sprint 1 : lancer un conteneur

Notre commande `docker run` :

```powershell
[COLLER ICI LA COMMANDE DOCKER RUN RÉELLEMENT UTILISÉE]
```

| Essai | Réponse |
|---|---|
| `GET /health` | 200 OK |
| `POST /v1/predict` sans clé | 401 Unauthorized |
| `POST /v1/predict` avec la clé | 200 OK |

**Piège 1. Sans l'option `-v ...models...`, que répondent `/health` et `/v1/predict` ? Pourquoi ?**

`GET /health` répond avec `model_loaded: false`. La route `POST /v1/predict` ne peut alors pas effectuer la prédiction car le modèle n'est pas disponible dans le conteneur.

Le dossier `models/` n'étant pas intégré dans l'image, le montage du volume est nécessaire pour rendre le modèle accessible depuis `/app/models`.

**Piège 2. Avec `--host 127.0.0.1`, que disent `docker logs test` et `http://localhost:8002/health` ? Pourquoi ?**

Les logs indiquent que Uvicorn démarre correctement mais écoute sur `127.0.0.1:8000`. L'appel à `http://localhost:8002/health` depuis le PC échoue car `127.0.0.1` désigne uniquement l'interface locale du conteneur.

Il faut utiliser `--host 0.0.0.0` afin que le serveur écoute sur toutes les interfaces réseau et puisse être atteint via le port publié par Docker.

---

## 5. Sprint 2 : Docker Compose

Notre `compose.yaml` :

```yaml
services:
  api:
    build: .
    image: maintai:0.4.0
    env_file: .env
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models:ro

  ui:
    image: maintai:0.4.0
    command:
      - python
      - -m
      - streamlit
      - run
      - ui/app.py
      - --server.address=0.0.0.0
      - --server.port=8501
      - --server.headless=true
    environment:
      MAINTAI_API_URL: http://api:8000
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data:ro
    depends_on:
      - api
```

Sortie de `docker compose ps` :

```text
NAME        IMAGE           COMMAND                  SERVICE   CREATED         STATUS         PORTS
tp6-api-1   maintai:0.4.0   "uvicorn maintai.api…"   api       6 seconds ago   Up 4 seconds   0.0.0.0:8000->8000/tcp
tp6-ui-1    maintai:0.4.0   "python -m streamlit…"   ui        6 seconds ago   Up 4 seconds   0.0.0.0:8501->8501/tcp
```

**Quelle URL affiche la barre latérale de l'interface ? D'où vient-elle ?**

La barre latérale affiche `http://api:8000`.

Cette URL provient de la variable d'environnement `MAINTAI_API_URL`, définie dans `compose.yaml` et récupérée par l'application Streamlit avec `os.getenv()`.

**Résultat des deux commandes `docker compose exec ui ...` avec `api` puis avec `localhost`. Pourquoi la seconde échoue-t-elle ?**

```text
[COLLER ICI LES SORTIES RÉELLES DES DEUX COMMANDES]
```

La commande utilisant `api` fonctionne car Docker Compose fournit une résolution DNS interne permettant au conteneur `ui` de contacter le service `api` avec son nom.

À l'inverse, `localhost` désigne le conteneur `ui` lui-même et non le conteneur `api`. Comme aucun serveur API n'écoute sur le port 8000 du conteneur `ui`, la connexion échoue.

Dernière ligne de `python -m pytest` à la fin du sprint 2 :

```text
38 passed, 4 warnings in 47.91s
```

---

## 6. Décision : l'ADR 005

Nous avons choisi de n'intégrer dans l'image Docker que le système, les bibliothèques nécessaires à l'exécution et le code applicatif, tout en excluant les fichiers inutiles et sensibles grâce à `.dockerignore`.

Le modèle et les données sont ajoutés au lancement grâce à des volumes en lecture seule, tandis que la clé API est transmise séparément avec les variables d'environnement. Cette séparation permet de modifier le modèle ou les données sans reconstruire l'image et évite d'intégrer les secrets dans celle-ci.

---

## 7. Questions de compréhension

**1. Qu'est-ce qui entre dans l'image, et qu'est-ce qui arrive au lancement ? Donnez le moyen pour chaque élément.**

- **Dans l'image**, lors du `docker build` :
  - Python 3.11 et le système de base grâce à `FROM python:3.11-slim`.
  - Les bibliothèques grâce à `COPY requirements-docker.txt` puis `RUN pip install`.
  - Le code de l'API et de l'interface grâce à `COPY maintai ./maintai` et `COPY ui ./ui`.

- **Au lancement du conteneur**, grâce à Docker Compose :
  - Le modèle grâce au volume `./models:/app/models:ro`.
  - Les données grâce au volume `./data:/app/data:ro`.
  - La clé API grâce à `env_file: .env`.
  - L'URL de l'API grâce à `environment` dans `compose.yaml`.

**2. Pourquoi la clé API n'est-elle jamais dans l'image ?**

Pour des raisons de sécurité. Une image Docker peut être partagée ou inspectée ; intégrer un secret dans l'image risquerait donc de l'exposer. La clé est injectée uniquement au lancement avec `.env`, ce qui permet également de changer de clé sans reconstruire l'image.

**3. Livrer un modèle (TP4, TP5) : qu'est-ce que Docker ajoute à la liste ?**

Docker ajoute un environnement d'exécution reproductible contenant le système de base, la version de Python et les dépendances nécessaires. Cela facilite le déploiement du modèle et de l'application sur différentes machines sans devoir installer manuellement toutes les dépendances dans un environnement virtuel.

---

## 8. Le rendu Git

- **Lien de la pull request :** [À compléter]
- **Le tag `tp6` existe sur GitHub :** [Oui / Non]
- **`git status` avant le commit :** `.env`, `models/` ou `data/*.csv` apparaissaient-ils ? [Oui / Non]

---

## 9. Ce qui reste flou

La différence entre une image Docker et un conteneur est maintenant claire. Je souhaite approfondir la gestion des volumes, le fonctionnement du réseau entre les conteneurs et le déploiement d'une application complète avec Docker Compose.