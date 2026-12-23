# Fiche modèle — Prédiction de retard de livraison (Projet 7)

> À compléter par le côté modèle après entraînement. Cette fiche décrit le
> contrat attendu par l'application.

## Contrat

- **Entrée** : les 11 champs de `src/retard/contract.py`, connus à la validation
  de la commande (avant remise au transporteur).
- **Sortie** : probabilité de retard `[0, 1]` ; en lot, classement par risque
  avec alerte sur les 10 % les plus risqués.
- **Bundle** : `models/model.joblib` (dictionnaire `model`, `model_name`,
  `feature_columns`, `top_fraction`). L'estimateur reçoit un DataFrame pandas
  brut et expose `predict_proba`.

## À renseigner par le côté modèle

- Source et licence des données (Olist, CC BY-NC-SA 4.0), volume, taux de
  retard global.
- Variables construites et garanties anti-fuite (historique vendeur passé).
- Découpage temporel (tailles et dates train/validation/test).
- Métriques : PR-AUC, précision@10 %, rappel@10 %, IC bootstrap, comparaison
  des baselines (toujours à l'heure, petite logistique, logistique complète,
  gradient boosting).
- Critère d'acceptation (précision@10 % ≥ 2 × taux de retard du test).
- Limites, dérive temporelle, éthique et confidentialité.
