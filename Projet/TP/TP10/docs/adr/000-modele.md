# ADR 000 : régression logistique pour la prédiction de panne

Date : 22/12/2026 · Auteurs : Alaaeddine BAKKAR

## Contexte
MaintAI doit donner, pour un relevé de capteurs (température, vibration, charge, heures), une probabilité de panne exploitable par un chef d'atelier. Le modèle doit être fiable sur 5 000 relevés tabulaires, mais aussi explicable : on doit pouvoir dire pourquoi une machine est signalée.

## Options étudiées
1. Règle à seuil (par exemple « alerte si vibration > 5 mm/s ») : simple et lisible, mais elle ignore les interactions entre variables et ne donne pas de probabilité.
2. Forêt aléatoire / arbres boostés : souvent plus précis sur des relations non linéaires, mais moins transparents ; les explications exactes par variable demandent TreeSHAP.
3. Régression logistique sur variables standardisées : probabilité bien définie, coefficients interprétables, et valeurs SHAP exactes sans bibliothèque (contribution = coefficient × valeur standardisée).

## Décision
Option 3, la régression logistique. Sur ce jeu de données synthétique, les relations sont essentiellement additives et l'explicabilité exacte est une exigence du projet (route `/v1/explain`). Le modèle est en outre rapide à entraîner et à calibrer.

## Conséquences
- Facilite : explications exactes, seuil réglable par le coût (ADR 009), tests de comportement simples (monotonie, invariance).
- Rend plus difficile : la capture d'interactions complexes (chaleur + charge par exemple), qui nécessiterait des variables croisées ou un modèle à arbres.
- À surveiller : la qualité de la calibration, et le rappel au seuil retenu après chaque réentraînement.
