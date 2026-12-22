# Fiche du modèle : MaintAI, prédiction de panne

Version : 1.0.0 · Date : 22/12/2026 · Équipe : MaintAI (G2)

## Ce que fait le modèle
Le modèle reçoit un relevé de capteurs d'une machine (température, vibration, charge,
heures de fonctionnement) et rend une probabilité de panne ainsi qu'une alerte lorsque
cette probabilité dépasse le seuil choisi. C'est une régression logistique sur des
variables standardisées. Le chef d'atelier décide ensuite de la suite (inspection,
arrêt, maintenance) : le modèle ne déclenche aucune action seul.

## Données
Données synthétiques générées par `maintai.dataset` (aucune donnée réelle de machine).
5 000 relevés, découpés en 4 000 pour l'entraînement et 1 000 pour le test.
Les quatre variables : temperature_c (°C), vibration_mm_s (mm/s), load_pct (% de charge),
runtime_hours (heures cumulées). La cible failure (panne) concerne environ 13,6 % du jeu de test.

## Performances
Au seuil 0,15, sur le jeu de test :
- rappel 0,875 · précision 0,500 · F1 0,636 · exactitude 0,864
Méthode « jamais de panne » : exactitude 0,864, rappel 0,0.
L'exactitude est identique, mais le modèle attrape 119 des 136 pannes contre aucune.

## Seuil d'alerte
Seuil utilisé : 0,15

Il a été choisi par le coût (ADR 009), avec une panne ratée à 10 000 DH et une fausse
alerte à 1 500 DH : c'est le seuil le moins cher (348 500 DH pour 1 000 relevés, contre
433 000 DH à 0,30 et 459 500 DH au seuil du meilleur F1). Il produit environ 119 alertes
pour 1 000 relevés et laisse passer 17 pannes sur 136.

## Ce qui compte pour le modèle
Coefficients (effet d'un écart-type) : vibration_mm_s 2,164 > temperature_c 1,370 >
load_pct 1,248 > runtime_hours 0,718. L'importance par permutation donne le même ordre
(0,519 / 0,171 / 0,162 / 0,055). Pour une alerte, `/v1/explain` détaille la contribution
de chaque variable au logit (base + contributions = logit, exact pour ce modèle) : on voit
pourquoi telle machine est signalée.

## Limites
- Les données sont synthétiques : les performances ne se transposent pas telles quelles à de vraies machines.
- Seuls quatre capteurs sont utilisés : ni l'âge de la machine, ni son historique de pannes, ni les conditions d'atelier.
- La régression logistique est monotone et sans interactions : elle ne capture pas les effets combinés (par exemple chaleur + charge).
- Les valeurs hors des plages d'entraînement ne sont pas garanties : l'explication décrit le modèle, pas la cause physique de la panne.
- Le seuil dépend des coûts retenus (10 000 / 1 500 DH) : un autre atelier devrait les recalculer.

## Usage prévu
Servir à prioriser les inspections et à expliquer une alerte au chef d'atelier. Il ne doit
pas servir à arr