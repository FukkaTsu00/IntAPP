# ADR 007 : Taille des morceaux pour la recherche par le sens

Date : 08/12/2026 · Auteurs : Alaaeddine BAKKAR

## Contexte
MaintAI retrouve le passage d'une procédure par similarité d'embedding. La taille des morceaux change la précision de la recherche, et en séance 11 le LLM lira les morceaux trouvés : plus ils sont gros, plus le prompt est long, donc lent sur un portable sans carte graphique.

## Options étudiées
Mesures sur 15 questions de test (une question = 6,7 points) :

| Taille, chevauchement | Morceaux | Index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 30, 10 | 118 | 65 | 0.53 (8/15) | 0.80 (12/15) |
| 60, 15 | 55 | 53 | 0.60 (9/15) | 0.87 (13/15) |
| 150, 30 | 22 | 47 | 0.67 (10/15) | 0.87 (13/15) |

1. **30 mots, chevauchement 10** : contexte minimal dans le prompt (environ 90 mots pour 3 morceaux), mais c'est le moins bon sur hit@1 et hit@3. Les morceaux trop courts perdent leur contexte et l'embedding ne voit qu'un fragment.
2. **60 mots, chevauchement 15** : même hit@3 que 150 mots (13/15), hit@1 inférieur d'une question. Environ 180 mots de contexte pour 3 morceaux.
3. **150 mots, chevauchement 30** : meilleur hit@1 (10/15). Environ 450 mots de contexte pour 3 morceaux, et plusieurs sujets mélangés dans un même vecteur, ce qui dilue les petits faits (chiffons d'huile, courroie du compresseur C1 ratés).

## Décision
Morceaux de **60 mots, chevauchement 15**. La raison principale est la contrainte de séance 11 : à hit@3 égal, un prompt de 180 mots est environ 2,5 fois plus court qu'un prompt de 450 mots, ce qui compte pour un modèle de 1,5 milliard de paramètres sur CPU. On écarte 30 mots, moins bon sur les deux mesures.

## Conséquences
- Facilite : un prompt court et rapide en séance 11, un index de taille raisonnable (55 morceaux).
- Coût assumé : une question de moins sur hit@1 que 150 mots (9/15 contre 10/15). L'écart est mince : avec 15 questions, il peut être dû au hasard.
- À surveiller : si le LLM ne lit que le premier morceau, hit@1 compte davantage et 150 mots deviendrait plus intéressant.
- À faire : réévaluer avec plus de 15 questions avant de généraliser, et vérifier la cause des questions ratées avec `--question`.