# Fiche modèle – Prédiction de retard de livraison (Projet 7)

## 1. Vue d'ensemble

- **Cas d'usage** : à la validation d'une commande (avant remise au transporteur),
  estimer le risque que la livraison dépasse la date estimée promise au client.
  Le responsable des expéditions utilise le classement pour traiter en priorité
  les commandes les plus risquées, dans la limite de sa capacité (top 10 % par
  journée d'achat en production).
- **Modèle retenu** : `b_small_logistic`, régression logistique standardisée
  sur **4 des 11 variables du contrat** : `promised_days`, `distance_km`,
  `weight_g`, `freight_value`.
- **Variables du contrat non utilisées par le modèle retenu (7)** :
  `purchase_weekday`, `purchase_month`, `volume_cm3`, `price`, `category`,
  `seller_past_orders`, `seller_past_late_rate`. Les candidats `c` et `d` les
  exploitent mais ont une PR-AUC de validation plus faible (voir § 6).
- **Artefact** : `models/model.joblib` (non versionné), bundle contenant le
  pipeline sklearn, `model_name`, `feature_columns`, `category_vocab`,
  `top_fraction`, les métriques de validation/test et les métadonnées de
  version.
- **Interface** : `Predictor` (`src/retard/predict.py`) transmet un DataFrame
  pandas brut à `predict_proba` ; imputation, standardisation et encodage
  one-hot sont inclus dans le pipeline.

## 2. Données

- **Source** : Brazilian E-Commerce Public Dataset by Olist (Kaggle
  `olistbr/brazilian-ecommerce`, licence CC BY-NC-SA 4.0).
- **Périmètre** : commandes **livrées** (`order_status == delivered`) avec date
  d'achat, date de livraison réelle et date de livraison estimée renseignées.
  Les commandes annulées, indisponibles ou sans date de livraison sont hors
  périmètre.
- **Volume** : 96 470 commandes, du 2016-09-15 12:16:38 au 2018-08-29 15:00:37.
- **Taux de retard global** : 6,7731 %.
- **Cible** : `retard = 1` si la date de livraison réelle (jour calendaire)
  dépasse strictement la date estimée (jour calendaire), sinon `0`.

## 3. Variables et prévention de la fuite de cible

Variables d'entrée du contrat (11 champs, connus à la validation de la commande) :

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
| `seller_past_orders` | nombre de commandes du même vendeur **achetées strictement avant** la commande courante (charge connue, indépendante de l'issue) |
| `seller_past_late_rate` | proportion de retards parmi les commandes du même vendeur dont **l'issue était connue strictement avant l'achat courant** (`outcome_available_ts < purchase_ts`) : livraison réelle pour une commande à l'heure, jour suivant la date estimée pour une commande en retard (le retard est constaté sans attendre la livraison effective) ; 0,0 si aucune issue n'est encore connue |

Garanties anti-fuite mises en œuvre :

- `order_delivered_customer_date` sert à construire la cible et, pour les
  commandes à l'heure, l'horodatage interne de disponibilité de l'issue
  (`outcome_available_ts`). Pour une commande en retard, cet horodatage est le
  début du jour suivant la date de livraison estimée. `outcome_available_ts`
  sert uniquement à l'historique vendeur causal ; il n'entre jamais dans `X`
  ni dans le bundle de prédiction.
- `order_delivered_carrier_date`, `order_status`, `order_approved_at`, les avis
  (`review_*`) et les paiements (`payment_*`) ne sont pas chargés comme
  variables.
- **Historique vendeur causal** : `searchsorted(side="left")` exclut la
  commande courante, les achats au même horodatage exact et toute issue connue
  au même instant. Une commande à l'heure n'entre dans
  `seller_past_late_rate` qu'une fois sa livraison effective antérieure à
  l'achat évalué ; un retard y entre dès le lendemain de sa date estimée.
- **Purge des labels** : un label n'est utilisé pour entraîner ou sélectionner
  que si sa **date de livraison estimée** (jour calendaire, connue dès l'achat)
  est strictement antérieure au jour du début de la période évaluée. Le filtre
  ne dépend ni de la date de livraison réelle ni de l'issue : un retard non
  encore livré au cutoff mais dont la date estimée est écoulée reste dans
  l'échantillon (`filter_outcomes_known_before` filtre sur
  `order_estimated_delivery_date`).
- Le vocabulaire des catégories est appris uniquement sur les lignes
  d'entraînement utilisées (train-core mature pour la validation, train mature
  pour le test).
- Les centroïdes géographiques sont des médianes non supervisées de la table
  `geolocation` (aucune cible) ; ils servent uniquement à calculer la distance.
- Une commande Olist peut contenir plusieurs articles et plusieurs vendeurs :
  les montants sont agrégés par commande, le vendeur et la catégorie du premier
  article sont retenus (choix déterministe documenté comme limite).

## 4. Découpage temporel, purge des labels et protocole d'évaluation

1. Découpage chronologique global par date d'achat : 80 % les plus anciens
   (train) / 20 % les plus récents (test).
2. Dans le train, les 20 % les plus récents (par date d'achat) forment la
   validation. Un candidat n'apprend qu'avec les lignes du train-core dont la
   **date de livraison estimée** précède le jour calendaire du **premier achat
   de validation**. Ce filtre ne dépend pas de l'issue.
3. La validation ne note les candidats que sur les lignes de validation dont la
   **date estimée** précède le jour calendaire du **début du test**. Une
   commande dont le délai promis est écoulé a une issue connue, qu'elle ait été
   livrée à l'heure ou non ; le filtre n'utilise jamais la date de livraison
   réelle. Les commandes dont la date estimée n'est pas encore atteinte au
   cutoff sont exclues des deux périodes (d'où 10 397 lignes de validation sur
   15 436).
4. Le modèle retenu maximise la PR-AUC de cette validation mature. Il est
   réentraîné sur tout le train dont la **date estimée** précède le jour du
   début du test. Le test n'évalue que ce modèle final et les baselines non
   entraînées (toujours à l'heure, règle du délai promis) ; les autres
   candidats ML ne sont pas évalués sur le test.
5. La métrique opérationnelle principale est calculée **jour par jour** : pour
   chaque jour calendaire d'achat, les `ceil(10 % × n_j)` commandes les plus
   risquées sont alertées, puis les résultats sont agrégés (micro). L'agrégat
   global « top 10 % toutes périodes confondues » est conservé comme métrique
   secondaire, car il ne reflète pas la capacité quotidienne réelle.
6. Le jeu de test a été consulté lors de plusieurs itérations de correction :
   ce n'est plus un holdout vierge et les métriques de test sont exploratoires.

| Partie | Effectif | Taux de retard | Période d'achat |
|---|---:|---:|---|
| Train brut | 77 176 | 7,5930 % | 2016-09-15 12:16:38 → 2018-05-26 18:16:57 |
| Train-core brut | 61 740 | 7,8199 % | 2016-09-15 12:16:38 → 2018-03-20 09:15:24 |
| Train-core utilisé (date estimée avant validation) | 56 090 | 6,2168 % | 2016-09-15 12:16:38 → 2018-03-07 23:40:22 |
| Validation brute | 15 436 | 6,6857 % | 2018-03-20 09:16:16 → 2018-05-26 18:16:57 |
| Validation mature (date estimée avant test) | 10 397 | 5,9440 % | 2018-03-20 09:16:16 → 2018-05-17 22:30:34 |
| Train complet utilisé (date estimée avant test) | 72 135 | 7,5497 % | 2016-09-15 12:16:38 → 2018-05-17 22:30:34 |
| Test | 19 294 | 3,4933 % | 2018-05-26 18:18:03 → 2018-08-29 15:00:37 |

La baisse du taux de retard entre le train et le test et la purge par date
estimée (les commandes dont le délai promis n'était pas encore écoulé au cutoff
sont exclues, indépendamment de l'issue) sont des limites importantes : les
périodes ne sont pas échangeables.

## 5. Modèles et baselines

- **`a_always_on_time`** : baseline constante « à l'heure », aucune alerte.
- **`e_rule_promised_days`** : baseline règle simple, sans apprentissage :
  score = −`promised_days` (délai promis le plus court = risque le plus élevé).
- **`b_small_logistic`** : régression logistique standardisée sur les 4
  variables `promised_days`, `distance_km`, `weight_g`, `freight_value`.
- **`c_logistic_full`** : régression logistique sur les 10 variables numériques
  et `category` encodée en one-hot.
- **`d_hist_gradient_boosting`** : `HistGradientBoostingClassifier` sur les
  variables numériques et `category` one-hot (early stopping interne).

## 6. Résultats

### Validation mature (10 397 commandes, taux de retard 5,9440 %, 59 jours)

| Modèle | PR-AUC | Précision@10 % globale | Précision quotidienne@10 % | Rappel quotidien@10 % |
|---|---:|---:|---:|---:|
| `a_always_on_time` | 0,0594 | 0,0000 | 0,0000 | 0,0000 |
| `e_rule_promised_days` | 0,0520 | 0,0413 | 0,0328 | 0,0566 |
| **`b_small_logistic`** (retenu) | **0,1602** | **0,1904** | **0,1811** | **0,3123** |
| `c_logistic_full` | 0,1169 | 0,1471 | 0,1417 | 0,2443 |
| `d_hist_gradient_boosting` | 0,1108 | 0,1385 | 0,1285 | 0,2217 |

Sélection : `b_small_logistic` maximise la PR-AUC de validation mature
(0,1602). Les candidats `c` et `d` utilisent plus de variables mais
généralisent moins bien sur cette validation.

### Test (19 294 commandes, 674 retards, taux 3,4933 %, 96 jours)

Seuls le modèle retenu et les baselines non entraînées sont évalués sur le test.

| Modèle | PR-AUC | Précision@10 % globale | Précision quotidienne@10 % | Rappel quotidien@10 % | Alertes correctes / capacité quotidienne |
|---|---:|---:|---:|---:|---:|
| `a_always_on_time` | 0,0349 | 0,0000 | 0,0000 | 0,0000 | 0 / 1 975 |
| `e_rule_promised_days` | **0,1203** | **0,1430** | **0,0805** | **0,2359** | 159 / 1 975 |
| `b_small_logistic` (retenu) | 0,0768 | 0,0674 | 0,0542 | 0,1588 | 107 / 1 975 |

- Capacité quotidienne : 1 975 alertes sur 96 jours (10,25 % des commandes, car
  chaque jour a au moins une alerte) ; le top 10 % global porte sur 1 930
  commandes. Le rappel global du modèle retenu est 0,1929 (130 / 674).
- **Critère d'acceptation** : précision **quotidienne**@10 % ≥ 2 × taux de
  retard du test = 2 × 0,034933 = **0,069866**. Obtenu : **0,054177**
  (107 / 1 975) → **critère NON rempli**. L'agrégat global vaut 0,067358
  (130 / 1 930), lui aussi sous le seuil.
- Origine du critère : fixé dans `config.py` au moment de l'implémentation,
  **non pré-enregistré** avant l'expérimentation ; aucun archivage ne permet
  de prouver une définition antérieure aux résultats.
- **La règle simple passe le seuil sur le test** (0,0805 ≥ 0,0699, pooled
  0,1430) mais reste sous le hasard en validation après correction de la purge
  (PR-AUC 0,0520 sous 0,0594 ; précision quotidienne 0,0328). L'inversion du
  signal entre délai promis et retard entre validation et test est donc
  toujours observée après la correction : c'est une dérive majeure, pas une
  preuve que la règle est meilleure.
- **Test réutilisé** : le jeu de test a été inspecté au cours de plusieurs
  itérations de correction ; ces métriques sont exploratoires et ne doivent pas
  servir à resélectionner le modèle.

Intervalles de confiance bootstrap à 95 % (1 000 itérations ; par jours entiers
pour les métriques quotidiennes) sur le test :

| Modèle | Métrique | Estimation | IC 95 % |
|---|---|---:|---|
| `b_small_logistic` | PR-AUC | 0,0768 | [0,0677 ; 0,0901] |
| `b_small_logistic` | Précision@10 % globale | 0,0674 | [0,0565 ; 0,0798] |
| `b_small_logistic` | Précision quotidienne@10 % | 0,0542 | [0,0434 ; 0,0654] |
| `b_small_logistic` | Rappel quotidien@10 % | 0,1588 | [0,1221 ; 0,2054] |
| `e_rule_promised_days` | Précision quotidienne@10 % | 0,0805 | [0,0534 ; 0,1116] |
| `e_rule_promised_days` | Précision@10 % globale | 0,1430 | [0,1295 ; 0,1622] |

L'IC de la précision quotidienne du modèle retenu est entièrement sous le
seuil de 0,0699 ; même l'IC de la règle simple descend sous ce seuil
(0,0534). Les performances ne sont donc pas établies de façon robuste.

### Lecture

Le modèle retenu est modeste : il détecte 107 retards sur 674 avec 1 975
alertes, et ne satisfait pas le critère d'acceptation opérationnel. La règle
simple, pourtant faible en validation, fait mieux sur ce test en raison d'une
dérive temporelle du signal `promised_days`. **Le modèle ne doit pas être
déployé pour décider seul** ; il sert d'artefact d'étude reproductible et de
base pour un futur protocole de validation glissante / réentraînement.

**Pourquoi 18,1 % de précision quotidienne en validation mais 5,4 % sur le
test ?** Le taux de retard baisse de 5,9 % à 3,5 %, mais cela n'explique pas
tout : le lift par rapport au taux de base chute aussi d'environ 3×
(0,1811 / 0,0594) à 1,6× (0,0542 / 0,0349). Le modèle généralise mal à la
période ultérieure. Nous soupçonnons une dérive temporelle mais n'en avons pas
identifié la cause ; aucune analyse par semaine, région ou délai promis n'a été
menée sur ce point.

## 7. Reproductibilité, tests et suivi

- Graine fixe `RANDOM_STATE = 42`, `scikit-learn 1.10.0`, Python ≥ 3.11
  (`.python-version` = 3.14).
- Entraînement : `uv run python -m retard.train` depuis `Projet/Projet7`.
- Artefacts générés : `models/model.joblib`, `results/metrics.json`,
  `results/sample_orders.json`.
- Tests : `uv run pytest -q` → **70 tests**. La CI GitHub `Projet7 CI` existe
  et exécute `uv sync --frozen` puis `uv run pytest -q` ; son état se consulte
  sur la page Actions du commit, il n'est pas recopié ici.
- Suivi MLflow local dans `mlflow.db` et `mlruns/` (groupe `mlops`, ignorés par
  Git). Sans `mlflow`, l'entraînement continue sans journalisation.
- Versionnement des données/pipeline : DVC (`data/*.csv.dvc`, `dvc.yaml`,
  `dvc.lock`) ; cache local `.dvc/cache` non versionné, **aucun remote DVC
  configuré**.

## 8. Limites, éthique et confidentialité

- Données brésiliennes 2016–2018 : le modèle ne se transfère pas tel quel à un
  autre pays, un autre entrepôt ou une autre période. La dérive observée entre
  validation et test est un risque majeur de déploiement.
- Seules les commandes livrées sont modélisées ; les annulées ou sans date de
  livraison sont hors périmètre, ce qui biaise le risque absolu.
- Le modèle retenu ignore 7 des 11 variables du contrat ; l'historique vendeur
  corrigé et la catégorie n'apportent pas de gain sur la validation mature pour
  les candidats testés.
- Pas de prédiction de la durée exacte du retard, pas de météo ni de trafic,
  pas d'optimisation de tournées.
- Les données sont anonymisées mais conservent des identifiants et une
  localisation approximative (préfixe postal). Les identifiants sont exclus des
  variables ; la localisation ne sert qu'au calcul de distance.
- Le système alerte et classe ; il ne décide pas à la place du responsable des
  expéditions. Un vendeur pourrait allonger ses délais promis pour paraître
  moins risqué : un contrôle qualité humain reste nécessaire.
- L'API est protégée par `X-API-Key` ; `RETARD_API_KEY` doit être définie et
  non vide, sans clé par défaut (l'API refuse de démarrer sinon ; `.env.example`
  laisse la valeur vide). Le traitement ML et l'assistant RAG (Ollama local
  uniquement) ne transmettent aucune donnée à un service externe.

## 9. Suivi en production recommandé

Surveiller chaque mois le taux de retard observé, la précision **quotidienne**
@10 % des alertes et la dérive des variables (délai promis, distance,
catégories, historique vendeur). Avant toute mise en production, mettre en
place une validation glissante récente et un réentraînement périodique, et
réévaluer le critère d'acceptation avec un pré-enregistrement explicite.
