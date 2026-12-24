# Procédure – Priorisation quotidienne des commandes

## Principe général

Chaque jour, le responsable des expéditions applique la procédure à la liste des commandes en attente, c'est-à-dire validées mais pas encore remises au transporteur. Le système calcule pour chaque commande une probabilité de retard de livraison, puis classe les commandes de la plus risquée à la moins risquée. Les commandes à risque sont donc celles dont la probabilité de retard est la plus élevée.

## Seuil d'alerte de 10 %

Les 10 % de commandes les plus risquées reçoivent une alerte. Le nombre de commandes alertées vaut l'arrondi supérieur de 10 % de l'effectif traité : par exemple, 2 alertes pour 11 commandes et 1 alerte pour 10 commandes. Les commandes hors de ce seuil restent dans la file normale.

## Rôle du responsable des expéditions

Le système classe et signale les risques, il ne décide pas à la place du responsable. Celui-ci reste le décideur : il peut traiter une alerte en priorité, la regrouper avec d'autres commandes du même vendeur ou justifier de ne pas agir. Une alerte est une priorité de contrôle, pas une certitude de retard.

## Traçabilité de la journée

Le responsable exporte le classement au format CSV depuis l'interface après chaque traitement. Ce fichier conserve le rang, la probabilité, l'indicateur d'alerte et les variables de la commande. Il sert de trace pour expliquer les décisions prises pendant la journée.
