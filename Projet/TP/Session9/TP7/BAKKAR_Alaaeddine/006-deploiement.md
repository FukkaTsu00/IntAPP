# ADR 006 : Choix de la stratégie de déploiement de MaintAI

Date : 01/12/2026 · Auteurs : Équipe MaintAI

## Contexte

Le projet MaintAI doit disposer d'un processus de déploiement reproductible, avec une possibilité de mise à jour et de retour à une version précédente. La solution doit rester simple à mettre en place et adaptée aux ressources disponibles dans le cadre du TP.

## Options étudiées

1. **Déploiement manuel** : simple à démarrer, mais les étapes sont répétitives et les mises à jour peuvent être difficiles à reproduire.
2. **Docker Compose avec images GHCR et GitHub Actions** : permet de centraliser les services, automatiser les tests et la construction des images, mais nécessite une configuration initiale.
3. **Kubernetes** : offre une orchestration avancée et une meilleure gestion à grande échelle, mais ajoute une complexité inutile pour les besoins actuels du projet.

## Décision

Nous avons choisi Docker Compose, associé à GitHub Actions pour l'intégration continue et GitHub Container Registry (GHCR) pour le stockage des images Docker. Cette solution répond aux besoins du projet tout en permettant de versionner les images, de déployer une nouvelle version et de revenir à une version précédente.

## Conséquences

- Le déploiement de l'API et de l'interface Streamlit est centralisé avec Docker Compose.
- Les tests, le linting et la construction de l'image sont automatisés par GitHub Actions.
- Les images sont publiées sur GHCR avec des tags de version.
- Le rollback est facilité par le changement du tag dans le fichier `.env`.
- La configuration et les données persistantes doivent être sauvegardées et surveillées.
- Le déploiement Kubernetes pourra être envisagé si les besoins de montée en charge deviennent plus importants.
