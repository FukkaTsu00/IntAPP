# Procédure – Vendeurs, délais et qualité des variables

## Historique vendeur

Pour chaque commande, l'historique du vendeur est calculé uniquement sur les commandes strictement antérieures à la date d'achat de la commande courante. Les commandes du même vendeur achetées au même horodatage exact sont exclues de son historique, car leur issue n'est pas connue avant la décision. Les variables concernées sont le nombre de commandes passées du vendeur et le taux de retard parmi ces commandes passées.

## Variables autorisées

Le modèle utilise uniquement des informations disponibles à la validation de la commande : délai promis, jour et mois d'achat, distance vendeur-client, poids et volume du colis, prix, frais de port, catégorie traduite, nombre de commandes passées du vendeur et taux de retard passé du vendeur.

## Variables interdites

Les dates de livraison réelle, de remise au transporteur et d'approbation du paiement, le statut final de la commande, les avis clients et les données de paiement ne doivent jamais entrer dans les variables du modèle. Elles ne sont utilisées que pour construire la cible de retard ou sont totalement écartées.

## Contrôle d'un vendeur à risque

Un taux élevé de retards passés pour un vendeur déclenche un contrôle qualité par le responsable des expéditions. Si un vendeur semble allonger systématiquement ses délais promis pour réduire son risque apparent, l'équipe vérifie la cohérence de ses dates promises et peut temporairement renforcer ses contrôles.
