# Procédure – Vendeurs, délais et qualité des variables

## Historique vendeur

Pour chaque commande, l'historique du vendeur est calculé uniquement avec des informations connues avant l'achat de la commande courante. Le nombre de commandes passées compte les achats strictement antérieurs du même vendeur ; les commandes du même vendeur achetées au même horodatage exact sont exclues. Le taux de retard passé ne compte que les commandes du vendeur dont l'issue était déjà connue avant l'achat courant : pour une commande à l'heure, sa livraison effective doit précéder l'achat courant ; pour une commande en retard, l'issue est connue dès le lendemain de sa date de livraison estimée, sans attendre la livraison réelle. Une commande antérieure dont l'issue n'est pas encore connue est exclue du taux, car son retard ou son respect du délai n'est pas encore observable à la décision. Si aucune issue n'est encore connue, le taux vaut zéro.

## Variables autorisées

Le modèle utilise uniquement des informations disponibles à la validation de la commande : délai promis, jour et mois d'achat, distance vendeur-client, poids et volume du colis, prix, frais de port, catégorie traduite, nombre de commandes passées du vendeur et taux de retard passé du vendeur.

## Variables interdites

La date de livraison réelle sert à construire la cible et, pour une commande à l'heure, l'horodatage de disponibilité de l'issue ; pour un retard, l'issue est réputée connue le lendemain de la date estimée. La date de remise au transporteur, la date de livraison réelle, le statut final, les avis clients et les données de paiement ne doivent jamais entrer directement dans les variables du modèle. Le nombre de commandes passées d'un vendeur ne dépend pas de l'issue.

## Contrôle d'un vendeur à risque

Un taux élevé de retards passés pour un vendeur déclenche un contrôle qualité par le responsable des expéditions. Si un vendeur semble allonger systématiquement ses délais promis pour réduire son risque apparent, l'équipe vérifie la cohérence de ses dates promises et peut temporairement renforcer ses contrôles.
