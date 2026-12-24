# Procédure – Limites du modèle et surveillance

## Domaine d'application

Le modèle est entraîné sur les commandes livrées de la marketplace brésilienne Olist entre septembre 2016 et août 2018. Il ne se transfère pas tel quel à un entrepôt marocain ni à une autre période : les délais, transporteurs et zones géographiques diffèrent. Toute réutilisation doit d'abord être réévaluée sur des données locales.

## Indicateurs à suivre

La métrique principale est la PR-AUC, adaptée aux retards rares. L'accuracy est trompeuse car prédire toujours « à l'heure » donne un score élevé sans détecter aucun retard. La métrique opérationnelle est la précision et le rappel sur les 10 % de commandes les plus risquées. Le critère d'acceptation est une précision@10 % au moins égale à deux fois le taux de retard du jeu de test.

## Dérive temporelle

Le taux de retard baisse fortement entre le début et la fin de la période Olist. Une dérive de la distribution des commandes ou du taux de retard peut dégrader les performances. Le responsable des expéditions surveille chaque mois la précision des alertes et conserve un échantillon de commandes pour vérifier les alertes émises.

## Réentraînement

Un réentraînement doit être envisagé si le taux de retard observé s'écarte durablement de la période de référence ou si la précision des alertes passe sous le seuil d'acceptation. Le protocole de validation temporelle et l'évaluation unique sur le test doivent être conservés pour comparer les versions.
