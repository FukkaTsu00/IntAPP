# ADR 005 : Séparation de l'image Docker et des ressources externes

Date : 24/11/2026 · Auteurs : Alaaeddine Bakkar

## Contexte

L'image Docker `maintai:0.4.0` doit pouvoir être construite et déployée sans exposer la clé API ni obliger à reconstruire l'image à chaque modification du modèle ou des données. Il faut donc décider quels éléments doivent être intégrés dans l'image lors du `docker build` et lesquels doivent être fournis au lancement du conteneur.

## Options étudiées

1. **Tout embarquer dans l'image (code, modèle, données et configuration)** :
   - **Avantages** : le conteneur serait autonome et pourrait être lancé sans volumes externes.
   - **Inconvénients** : la clé API serait intégrée dans l'image et pourrait être exposée ; chaque modification du modèle ou des données nécessiterait un nouveau build ; les fichiers et outils de développement augmenteraient inutilement la taille de l'image.

2. **Embarquer uniquement le runtime, les dépendances et le code, puis fournir le modèle, les données et les secrets au lancement** :
   - **Avantages** : aucun secret n'est stocké dans l'image ; le modèle et les données peuvent être mis à jour sans reconstruire l'image ; les volumes en lecture seule permettent de limiter les modifications depuis le conteneur ; les fichiers inutiles sont exclus grâce à `.dockerignore`.
   - **Inconvénients** : le lancement nécessite de configurer les volumes et les variables d'environnement ; sans le volume du modèle, l'API ne peut pas effectuer de prédiction.

## Décision

Nous retenons l'**option 2** : l'image Docker contient Python 3.11, les dépendances nécessaires à l'exécution et le code de l'application (`maintai/` et `ui/`). Le modèle, les données et la clé API sont fournis au lancement avec des volumes et des variables d'environnement.

Cette solution répond aux contraintes de sécurité et permet de séparer le cycle de vie du code de celui du modèle et des données.

## Conséquences

- **Ce que cela facilite** : le déploiement reproductible de l'application, la mise à jour du modèle sans reconstruire l'image et la réduction du temps de build grâce au cache Docker.
- **Ce que cela rend plus difficile** : un `docker run` sans les volumes et les variables d'environnement nécessaires ne permet pas d'avoir une application complètement opérationnelle.
- **Ce qu'il faudra surveiller** : la présence du modèle et des données sur la machine hôte, la compatibilité de `scikit-learn==1.8.0` avec le modèle entraîné, ainsi que l'absence de `.env`, `models/` et `data/*.csv` dans Git.