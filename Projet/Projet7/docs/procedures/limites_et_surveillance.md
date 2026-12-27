# Procédure – Limites du modèle et surveillance

## Domaine d'application

Le modèle est entraîné sur les commandes livrées de la marketplace brésilienne Olist entre septembre 2016 et août 2018. Il ne se transfère pas tel quel à un entrepôt marocain ni à une autre période : les délais, transporteurs et zones géographiques diffèrent. Toute réutilisation doit d'abord être réévaluée sur des données locales.

## Indicateurs à suivre

La métrique principale de classement est la PR-AUC, adaptée aux retards rares. L'accuracy est trompeuse car prédire toujours « à l'heure » donne un score élevé sans détecter aucun retard. La métrique opérationnelle est la précision et le rappel sur les 10 % de commandes les plus risquées, calculés jour par jour : chaque jour, les 10 % les plus risqués de la journée reçoivent une alerte, ce qui reflète la capacité réelle de l'équipe. Le critère d'acceptation est une précision quotidienne@10 % au moins égale à deux fois le taux de retard du jeu de test. Dans le projet actuel, ce critère n'est pas rempli sur le test et le modèle n'est pas validé pour un déploiement tel quel.

## Dérive temporelle

Le taux de retard baisse fortement entre le début et la fin de la période Olist, et le signal du délai promis reste inversé entre validation et test après correction de la purge (le jeu de test a été consulté à plusieurs reprises : métriques exploratoires). Une dérive de la distribution des commandes ou du taux de retard peut dégrader les performances. Le responsable des expéditions surveille chaque mois la précision quotidienne des alertes et conserve un échantillon de commandes pour vérifier les alertes émises.

## Réentraînement

Un réentraînement doit être envisagé si le taux de retard observé s'écarte durablement de la période de référence ou si la précision quotidienne des alertes passe sous le seuil d'acceptation. Le protocole de validation temporelle purgée par date de livraison estimée (filtre indépendant de l'issue) et l'évaluation du test réservée au modèle retenu et aux baselines doivent être conservés pour comparer les versions.
