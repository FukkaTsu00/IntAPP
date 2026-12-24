# Fiche modèle – Prédiction de retard de livraison (Projet 7)

## 1. Vue d'ensemble

- **Cas d'usage** : à la validation d'une commande (avant remise au transporteur),
  estimer la probabilité que la livraison dépasse la date estimée promise au
  client. Le responsable des expéditions utilise le classement pour traiter en
  priorité les 10 % de commandes les plus risquées.
- **Modèle retenu** : `b_small_logistic`, régression logistique standardisée
  sur quatre variables (`promised_days`, `distance_km`, `weight_g`,
  `freight_value`).
- **Artefact** : `models/model.joblib`, bundle contenant l'estimateur pipeline
  sklearn, `model_name`, `feature_columns`, `category_vocab`, `top_fraction`,
  les métriques de validation/test et les métadonnées de version.
- **Interface** : `Predictor` (`src/retard/predict.py`) transmet un DataFrame
  pandas brut à `predict_proba` ; l'imputation, la standardisation et
  l'encodage one-hot sont inclus dans le pipeline.

## 2. Données

- **Source** : Brazilian E-Commerce Public Dataset by Olist (Kaggle
  `olistbr/brazilian-ecommerce`), licence CC BY-NC-SA 4.0.
- **Périmètre** : commandes livrées (`order_status == delivered`) avec date
  d'achat, date de livraison réelle et date de livraison estimée renseignées.
- **Volume** : 96 470 commandes, du 2016-09-15 12:16:38 au 2018-08-29 15:00:37.
- **Taux de retard global** : 6,7731 %.
- **Cible** : `retard = 1` si la date de livraison réelle (jour calendaire)
  dépasse strictement la date estimée (jour calendaire), sinon `0`.

## 3. Variables et prévention des fuites

Variables d'entrée du contrat (11 champs, connus à la validation) :

| Variable | Construction |
|---|---|
| `promised_days` | nombre de jours entre l'achat et la date estimée (comparaison par jour) |
| `purchase_weekday` | jour de la semaine de l'achat (0 = lundi) |
| `purchase_month` | mois de l'achat (1–12) |
| `distance_km` | distance haversine entre le centroïde postal du vendeur et celui du client (repli sur la médiane de l'État, puis du jeu) |
| `weight_g` | somme des poids des articles de la commande |
| `volume_cm3` | somme des volumes (longueur × hauteur × largeur) des articles |
| `price` | somme des prix des articles |
| `freight_value` | somme des frais de port des articles |
| `category` | catégorie traduite en anglais du premier article (plus petit `order_item_id`), limitée aux 30 catégories les plus fréquentes du train ; les autres deviennent `autre` |
| `seller_past_orders` | nombre de commandes du même vendeur strictement antérieures (horodatage strictement plus petit) |
| `seller_past_late_rate` | proportion de retards parmi ces commandes antérieures (0 si aucun antécédent) |

Garanties anti-fuite :

- `order_delivered_customer_date` et `order_delivered_carrier_date` servent
  uniquement à construire la cible puis sont écartées de `X`.
- `order_status`, `order_approved_at`, les avis (`review_*`) et les paiements
  (`payment_*`) ne sont jamais chargés comme variables.
- L'historique vendeur utilise `searchsorted(side="left")` : la commande
  courante et toutes les commandes du même horodatage exact sont exclues.
- Le vocabulaire des catégories est appris uniquement sur la partie
  d'entraînement concernée (train-core pour la validation, train complet pour
  le test).
- Une commande Olist peut contenir plusieurs articles et plusieurs vendeurs :
  les montants sont agrégés par commande et le vendeur/catégorie du premier
  article est retenu, choix déterministe documenté comme limite.

## 4. Découpage temporel et protocole d'évaluation

Découpage chronologique 80/20 : les commandes les plus anciennes forment le
train, les 20 % les plus récentes le test. Dans le train, les 20 % les plus
récentes servent de validation pour sélectionner le modèle ; le modèle choisi
est réentraîné sur tout le train puis évalué **une seule fois** sur le test.

| Partie | Effectif | Taux de retard | Période d'achat |
|---|---:|---:|---|
| Train complet | 77 176 | 7,5930 % | 2016-09-15 12:16:38 → 2018-05-26 18:16:57 |
| Train-core (60 % du total) | 61 740 | 7,8199 % | 2016-09-15 12:16:38 → 2018-03-20 09:15:24 |
| Validation (20 % du train) | 15 436 | 6,6857 % | 2018-03-20 09:16:16 → 2018-05-26 18:16:57 |
| Test (20 % le plus récent) | 19 294 | 3,4933 % | 2018-05-26 18:18:03 → 2018-08-29 15:00:37 |

Le taux de retard baisse fortement sur la période test, ce qui rend la
comparaison à la baseline « toujours à l'heure » et le critère d'acceptation
particulièrement stricts.

## 5. Modèles candidats

- **a_always_on_time** : baseline constante « à l'heure » (aucune alerte).
- **b_small_logistic** : régression logistique standardisée sur
  `promised_days`, `distance_km`, `weight_g`, `freight_value`.
- **c_logistic_full** : régression logistique sur les 10 variables numériques
  et la catégorie encodée en one-hot.
- **d_hist_gradient_boosting** : `HistGradientBoostingClassifier` sur les
  variables numériques et la catégorie one-hot (early stopping interne).

## 6. Résultats

Métriques sur le test (k = 1 930 commandes alertées, soit 10 % de 19 294) :

| Modèle | PR-AUC | Précision@10 % | Rappel@10 % | ROC-AUC | Alertes correctes / k |
|---|---:|---:|---:|---:|---:|
| a_always_on_time | 0,0349 | 0,0000 | 0,0000 | 0,5000 | 0 / 1 930 |
| **b_small_logistic** (retenu) | **0,0807** | **0,0772** | **0,2211** | **0,7402** | **149 / 1 930** |
| c_logistic_full | 0,0684 | 0,0725 | 0,2077 | 0,6960 | 140 / 1 930 |
| d_hist_gradient_boosting | 0,0750 | 0,0762 | 0,2181 | 0,6721 | 147 / 1 930 |

Métriques de validation (utilisées pour la sélection, avant réentraînement) :

| Modèle | PR-AUC | Précision@10 % | Rappel@10 % |
|---|---:|---:|---:|
| a_always_on_time | 0,0669 | 0,0000 | 0,0000 |
| **b_small_logistic** | **0,1558** | **0,1891** | **0,2829** |
| c_logistic_full | 0,1312 | 0,1729 | 0,2587 |
| d_hist_gradient_boosting | 0,1407 | 0,1697 | 0,2539 |

Intervalles de confiance bootstrap à 95 % (1 000 itérations) pour le modèle
retenu sur le test :

| Métrique | Estimation | IC 95 % |
|---|---:|---:|
| PR-AUC | 0,0807 | [0,0703 ; 0,0940] |
| Précision@10 % | 0,0772 | [0,0642 ; 0,0886] |
| Rappel@10 % | 0,2211 | [0,1880 ; 0,2496] |

- **Sélection** : `b_small_logistic` maximise la PR-AUC de validation (0,1558).
- **Critère d'acceptation** : précision@10 % ≥ 2 × taux de retard du test =
  2 × 0,034933 = 0,069866. Obtenu : 0,077202 → **critère rempli**, avec une
  marge de +0,0073 point (lift ≈ 2,21 par rapport au hasard).
- **Lecture** : parmi les 1 930 commandes alertées, 149 sont effectivement en
  retard (7,7 %), contre 3,5 % en moyenne ; le modèle omet 525 retards sur
  674. Ces rappels modestes traduisent la difficulté de la tâche et la baisse
  du taux de retard sur la période récente.

## 7. Reproductibilité et suivi

- Graine fixe `RANDOM_STATE = 42`, `scikit-learn 1.10.0`, Python ≥ 3.11
  (`.python-version` = 3.14).
- Commande d'entraînement : `uv run python -m retard.train` depuis
  `Projet/Projet7`.
- Artefacts produits : `models/model.joblib`, `results/metrics.json`,
  `results/sample_orders.json`.
- Suivi des essais : journalisation MLflow locale dans `mlflow.db` et `mlruns/`
  (groupe de dépendances `mlops`, ignorés par Git) ; si `mlflow` n'est pas
  installé, l'entraînement continue sans journalisation.
- Versionnement des données et du pipeline : DVC (`data/*.csv.dvc`,
  `dvc.yaml`, `dvc.lock`) ; cache local `.dvc/cache` non versionné, aucun
  remote configuré.

## 8. Limites, éthique et confidentialité

- Données brésiliennes 2016–2018 : le modèle ne se transfère pas tel quel à un
  autre pays, un autre entrepôt ou une autre période. Une baisse du taux de
  retard ou un changement de transporteur peut dégrader les performances.
- Pas de prédiction de la durée exacte du retard, pas de météo ni de trafic,
  pas d'optimisation de tournées.
- Les données sont anonymisées mais conservent des identifiants et une
  localisation approximative (préfixe postal). Les identifiants sont exclus
  des variables ; la localisation ne sert qu'au calcul de distance.
- Le système alerte et classe ; il ne décide pas à la place du responsable
  des expéditions. Un vendeur pourrait allonger ses délais promis pour
  paraître moins risqué : un contrôle qualité humain reste nécessaire.
- L'API est protégée par `X-API-Key`. Le traitement ML et l'assistant RAG
  (Ollama local uniquement) ne transmettent aucune donnée à un service
  externe.

## 9. Suivi en production recommandé

Surveiller chaque mois le taux de retard observé, la précision@10 % des
alertes et la dérive des variables (délai promis, distance, catégories,
historique vendeur). Envisager un réentraînement si la précision passe sous le
seuil d'acceptation ou si la distribution des commandes s'écarte de la période
de référence.
