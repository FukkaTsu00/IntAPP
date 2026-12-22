# ADR 009 : seuil d'alerte choisi par le coût

Date : 22/12/2026 · Auteurs : Alaaeddine BAKKAR

## Contexte
Le modèle produit une probabilité de panne et le seuil qui déclenche l'alerte avait
été choisi à l'œil (0,3). Or rater une panne coûte beaucoup plus cher qu'une fausse
alerte : le seuil doit refléter ces coûts. Coûts retenus : panne ratée 10 000 DH,
fausse alerte 1 500 DH.

## Options étudiées
Sur le jeu de test (1 000 relevés) :
1. Seuil 0,30 : rappel 0,750, précision 0,622, coût 433 000 DH.
2. Meilleur F1 (0,35) : rappel 0,721, précision 0,649, coût 459 500 DH.
3. Le moins cher (0,15) : rappel 0,875, précision 0,500, coût 348 500 DH ;
   proche du seuil théorique 1500 / 11500 ≈ 0,130.

## Décision
Seuil 0,15 : c'est le moins cher des trois, et il ne laisse passer que 17 pannes
sur 136 au lieu de 34 à 0,3. Le seuil du meilleur F1 n'est pas retenu : le F1 compte
les deux erreurs à parts égales alors qu'une panne ratée coûte ~6,7 fois plus.

## Conséquences
Pour l'atelier : plus d'alertes (~119 au lieu de 62 pour 1 000 relevés, ≈ 12/jour),
mais deux fois moins de pannes ratées. À surveiller : le coût réel d'une panne et
d'une alerte, et la calibration du modèle (le seuil théorique 0,13 suppose des
probabilités justes).