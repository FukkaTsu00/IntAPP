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
| `seller_past_late_rate` | proportion de retards parmi les commandes du même vendeur dont **l'issue était connue strictement avant l'achat courant**, c'est-à-dire livrées avant cet instant (`outcome_available_ts < purchase_ts`) ; les commandes encore en transit sont exclues ; 0,0 si aucune issue n'est encore connue |

Garanties anti-fuite mises en œuvre :

- `order_delivered_customer_date` sert à construire la cible et un horodatage
  interne de disponibilité de l'issue (`outcome_available_ts`), utilisé
  uniquement pour l'historique vendeur et la purge des labels. Il n'entre
  jamais dans `X` ni dans le bundle de prédiction.
- `order_delivered_carrier_date`, `order_status`, `order_approved_at`, les avis
  (`review_*`) et les paiements (`payment_*`) ne sont pas chargés comme
  variables.
- **Historique vendeur causal** : `searchsorted(side="left")` exclut la
  commande courante, les achats au même horodatage exact et toute livraison
  survenue au même instant. Un retard n'entre dans `seller_past_late_rate`
  qu'une fois la livraison effectivement observée avant l'achat évalué.
- **Purge des labels** : un label n'est utilisé pour entraîner ou sélectionner
  que si son issue était disponible avant le début de la période évaluée
  (`filter_outcomes_known_before`).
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
   validation. Un candidat n'apprend qu'avec les lignes du train-core dont
   l'issue était connue avant le **premier achat de validation**.
3. La validation ne note les candidats que sur les lignes achetées pendant la
   validation dont l'issue était connue avant le **début du test**. Cela évite
   de sélectionner un modèle à partir de résultats qui n'existeraient pas
   encore au moment du choix. Les commandes encore en transit au début du test
   sont donc censurées de la validation (d'où un taux de retard mature plus
   faible que le taux brut de la validation).
4. Le modèle retenu maximise la PR-AUC de cette validation mature. Il est
   réentraîné sur tout le train dont l'issue était connue avant le début du
   test. Le test n'évalue que ce modèle final et les baselines non entraînées
   (toujours à l'heure, règle du délai promis) ; les autres candidats ML ne
   sont pas évalués sur le test.
5. La métrique opérationnelle principale est calculée **jour par jour** : pour
   chaque jour calendaire d'achat, les `ceil(10 % × n_j)` commandes les plus
   risquées sont alertées, puis les résultats sont agrégés (micro). L'agrégat
   global « top 10 % toutes périodes confondues » est conservé comme métrique
   secondaire, car il ne reflète pas la capacité quotidienne réelle.

| Partie | Effectif | Taux de retard | Période d'achat |
|---|---:|---:|---|
| Train brut | 77 176 | 7,5930 % | 2016-09-15 12:16:38 → 2018-05-26 18:16:57 |
| Train-core brut | 61 740 | 7,8199 % | 2016-09-15 12:16:38 → 2018-03-20 09:15:24 |
| Train-core utilisé (labels connus avant validation) | 57 641 | 5,3816 % | 2016-09-15 12:16:38 → 2018-03-16 20:40:54 |
| Validation brute | 15 436 | 6,6857 % | 2018-03-20 09:16:16 → 2018-05-26 18:16:57 |
| Validation mature au début du test | 13 400 | 3,9030 % | 2018-03-20 09:16:16 → 2018-05-24 18:56:59 |
| Train complet utilisé (labels connus avant test) | 75 128 | 7,1065 % | 2016-09-15 12:16:38 → 2018-05-24 18:56:59 |
| Test | 19 294 | 3,4933 % | 2018-05-26 18:18:03 → 2018-08-29 15:00:37 |

La baisse du taux de retard entre le train et le test, et la censure des
livraisons encore en transit au début du test, sont des limites importantes :
les périodes ne sont pas échangeables.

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

### Validation mature (13 400 commandes, taux de retard 3,9030 %, 66 jours)

| Modèle | PR-AUC | Précision@10 % globale | Précision quotidienne@10 % | Rappel quotidien@10 % |
|---|---:|---:|---:|---:|
| `a_always_on_time` | 0,0390 | 0,0000 | 0,0000 | 0,0000 |
| `e_rule_promised_days` | 0,0362 | 0,0239 | 0,0263 | 0,0688 |
| **`b_small_logistic`** (retenu) | **0,1027** | **0,1157** | **0,1096** | **0,2868** |
| `c_logistic_full` | 0,0720 | 0,0888 | 0,0935 | 0,2447 |
| `d_hist_gradient_boosting` | 0,0698 | 0,0910 | 0,1015 | 0,2658 |

Sélection : `b_small_logistic` maximise la PR-AUC de validation mature
(0,1027). Les candidates `c` et `d` utilisent plus de variables mais
généralisent moins bien sur cette validation.

### Test (19 294 commandes, 674 retards, taux 3,4933 %, 96 jours)

Seuls le modèle retenu et les baselines non entraînées sont évalués sur le test.

| Modèle | PR-AUC | Précision@10 % globale | Précision quotidienne@10 % | Rappel quotidien@10 % | Alertes correctes / capacité quotidienne |
|---|---:|---:|---:|---:|---:|
| `a_always_on_time` | 0,0349 | 0,0000 | 0,0000 | 0,0000 | 0 / 1 975 |
| `e_rule_promised_days` | 0,1203 | 0,1430 | **0,0805** | **0,2359** | 159 / 1 975 |
| **`b_small_logistic`** (retenu) | **0,0767** | **0,0674** | **0,0542** | **0,1588** | **107 / 1 975** |

- Capacité quotidienne : 1 975 alertes sur 96 jours (10,24 % des commandes, car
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
  0,1430) mais échoue en validation (PR-AUC 0,0362, sous le hasard 0,0390 ;
  précision quotidienne 0,0263). Le signe de la relation entre délai promis et
  retard s'inverse donc entre validation et test : c'est une dérive majeure,
  pas une preuve que la règle est meilleure.

Intervalles de confiance bootstrap à 95 % (1 000 itérations ; par jours entiers
pour les métriques quotidiennes) sur le test :

| Modèle | Métrique | Estimation | IC 95 % |
|---|---|---:|---|
| `b_small_logistic` | PR-AUC | 0,0767 | [0,0676 ; 0,0900] |
| `b_small_logistic` | Précision@10 % globale | 0,0674 | [0,0565 ; 0,0793] |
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

## 7. Reproductibilité, tests et suivi

- Graine fixe `RANDOM_STATE = 42`, `scikit-learn 1.10.0`, Python ≥ 3.11
  (`.python-version` = 3.14).
- Entraînement : `uv run python -m retard.train` depuis `Projet/Projet7`.
- Artefacts générés : `models/model.joblib`, `results/metrics.json`,
  `results/sample_orders.json`.
- Tests : `uv run pytest -q` → **64 tests**. La CI GitHub `Projet7 CI` existe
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
- L'API est protégée par `X-API-Key` (clé de développement à remplacer). Le
  traitement ML et l'assistant RAG (Ollama local uniquement) ne transmettent
  aucune donnée à un service externe.

## 9. Suivi en production recommandé

Surveiller chaque mois le taux de retard observé, la précision **quotidienne**
@10 % des alertes et la dérive des variables (délai promis, distance,
catégories, historique vendeur). Avant toute mise en production, mettre en
place une validation glissante récente et un réentraînement périodique, et
réévaluer le critère d'acceptation avec un pré-enregistrement explicite.
