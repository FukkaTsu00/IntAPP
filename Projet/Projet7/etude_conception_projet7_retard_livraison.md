# Étude de conception – Prédiction de retard de livraison

Groupe : Abderrahmane Ezzahre Elidrissi, Alaaeddine Bakkar, El Mehdi Essakhi, Othmane Ettayam · Version : brouillon · Date : 23/12/2026

## 1. Contexte et utilisateurs

- Organisation ou situation : entrepôt e-commerce qui expédie des commandes avec une date de livraison promise au client.
- Utilisateur principal (un rôle précis) : responsable des expéditions.

## 2. Problème et décision

- Décision que l'utilisateur prend avec le système : quelles commandes traiter en priorité (préparation accélérée, transporteur plus rapide ou client prévenu).
- Moment de la prédiction : à la validation de la commande, avant la remise au transporteur.
- Fréquence : chaque jour, sur les commandes en attente.
- Conséquence d'une erreur, et pour qui :
  - Retard non détecté (faux négatif) : le client est livré en retard sans être prévenu ; l'entreprise risque réclamations et mauvais avis.
  - Fausse alerte (faux positif) : l'entrepôt dépense du temps et des frais de transport inutilement.

## 3. Approche par sous-problème

| Sous-problème | Approche (règles / ML / DL / LLM / RAG) | Pourquoi pas une approche plus simple |
|---|---|---|
| Estimer le risque de retard | ML : régression logistique, puis gradient boosting | Une règle sur le délai promis ignore les interactions (distance, vendeur, poids, période). À confirmer contre la baseline. |
| Choisir les commandes à traiter | Règle : les 10 % les plus risquées (selon la capacité) | La règle suffit, pas besoin de modèle. |
| Répondre aux questions sur les procédures logistiques (bonus) | RAG avec sources | Une recherche par mots-clés échoue si la question est reformulée. À faire seulement après le modèle ML. |

## 4. Données

| Jeu de données | Source et licence | Volume | Données personnelles ? |
|---|---|---|---|
| Brazilian E-Commerce (Olist) | Kaggle `olistbr/brazilian-ecommerce`, CC BY-NC-SA 4.0 | Environ 100 000 commandes, 2016–2018 | Données réelles anonymisées ; identifiants et localisation approximative (ville, préfixe postal) |

- Cible : `retard = 1` si la date de livraison réelle dépasse la date estimée (comparaison par jour).
- Variables autorisées : délai promis, jour et mois d'achat, distance vendeur–client, poids et volume, frais de port, catégorie, historique du vendeur calculé sur les commandes passées dont l'issue était déjà connue avant l'achat courant (livraison réelle pour une commande à l'heure, lendemain de la date estimée pour un retard, jamais les commandes encore en transit).
- Variables interdites (fuite de données) : date de remise au transporteur, date de livraison réelle, avis client, statut final. La date de livraison réelle sert uniquement à construire la cible et, pour les commandes à l'heure, l'horodatage de disponibilité de l'issue (`outcome_available_ts < purchase_ts`) ; pour un retard, l'issue est réputée connue dès le lendemain de la date estimée. Elle n'entre jamais dans X.
- Purge temporelle des labels : un label n'est utilisé pour entraîner ou sélectionner que si sa date de livraison estimée (jour calendaire, connue dès l'achat) précède le jour du début de la période évaluée. Le filtre est indépendant de l'issue et de la date de livraison réelle.
- Limite : Olist est une marketplace brésilienne, pas un entrepôt unique ; seules les commandes livrées sont modélisées.

## 5. Métriques, baseline et critères d'acceptation

- Baselines et résultats (après purge des labels par date de livraison estimée, indépendante de l'issue) :
  - (a) toujours prédire « à l'heure » : aucune alerte ; PR-AUC de validation mature 0,0594, test 0,0349 (équivalent au hasard) et précision@10 % nulle.
  - (e) règle simple du délai promis (score = −`promised_days`, sans apprentissage) : validation mature PR-AUC 0,0520 (sous le hasard 0,0594), précision quotidienne@10 % 0,0328 ; test PR-AUC 0,1203, précision quotidienne@10 % 0,0805 (pooled 0,1430). Le signal du délai promis s'inverse entre validation et test, signe d'une dérive temporelle toujours observée après correction de la purge.
  - (b) régression logistique avec peu de variables (`promised_days`, `distance_km`, `weight_g`, `freight_value`, soit 4 des 11 champs du contrat) : validation mature PR-AUC 0,1602 et précision quotidienne@10 % 0,1811 ; test PR-AUC 0,0768, précision quotidienne@10 % 0,0542 (107 alertes correctes / 1 975) et rappel quotidien@10 % 0,1588. Le modèle retenu par validation est cette petite régression logistique, réentraînée sur le train purgé par date estimée (72 135 lignes). Les autres candidats (logistique complète `c`, gradient boosting `d`, qui utilisent les variables restantes) font moins bien en validation mature (PR-AUC 0,1169 et 0,1108) et ne sont pas évalués sur le test.
  - 7 des 11 champs du contrat (`purchase_weekday`, `purchase_month`, `volume_cm3`, `price`, `category`, `seller_past_orders`, `seller_past_late_rate`) ne sont pas utilisés par le modèle retenu ; ils sont documentés comme non retenus par la sélection, pas comme inutiles en soi.
- Métrique principale et pourquoi : PR-AUC pour le classement, car les retards sont rares. L'accuracy est trompeuse : prédire « jamais de retard » donne déjà un score élevé sans détecter un seul retard. La métrique opérationnelle est la précision et le rappel du top 10 % appliqué **chaque jour** (capacité quotidienne réelle), avec l'agrégat global en secondaire.
- Critères d'acceptation : sur un jeu de test temporel (les 20 % de commandes les plus récentes), la précision quotidienne@10 % est au moins 2 fois le taux de retard du test. Résultat : seuil requis 0,0699 (2 × 0,0349), précision quotidienne obtenue 0,0542 (IC bootstrap 95 % par jour [0,0434 ; 0,0654]) → **critère non rempli**. L'agrégat global (0,0674) est également sous le seuil. La règle simple passe le seuil sur le test (0,0805) mais échoue en validation : le modèle n'est pas validé pour un déploiement tel quel. Le critère a été fixé dans `config.py` lors de l'implémentation, sans pré-enregistrement antérieur. Le jeu de test ayant été consulté lors de plusieurs itérations de correction, les métriques de test sont exploratoires et ne doivent pas guider une resélection du modèle.

## 6. Architecture prévue

Flux : `Données CSV (Olist)` → `Validation et préparation` → `Entraînement (suivi MLflow, données versionnées DVC)` → `Modèle enregistré` → `API FastAPI` → `Interface Streamlit`

1. **Cœur ML :** module Python pour le chargement, les variables, l'entraînement et la prédiction. La même préparation sert à l'entraînement et à l'API.
2. **API :** reçoit une commande, valide les champs (Pydantic), vérifie la clé `X-API-Key`, renvoie la probabilité de retard.
3. **Interface :** liste des commandes en attente, triées par risque.
4. **Bonus RAG :** assistant sur les procédures logistiques, avec sources. Implémenté dans `src/retard/rag.py` : corpus local `docs/procedures/`, recherche hybride embeddings Ollama locaux (`bge-m3`) + TF-IDF (repli TF-IDF pur), génération par LLM local (`qwen2.5:1.5b`) avec repli extractif, sources affichées dans l'interface et exposées par `POST /v1/assistant`. Évaluation rapide : 6 questions de référence, 6/6 sources attendues en top-1 et 1 refus dans `results/rag_eval.json` ; ces indicateurs automatiques ne mesurent pas l'exactitude. La revue manuelle des 6 réponses donne **3/6 réponses correctes** (`results/rag_eval_manuel.md`) : échecs par troncature, affirmation fausse sur l'historique vendeur et refus alors que la réponse existe dans le corpus. Aucune donnée n'est envoyée à l'extérieur (URL Ollama locale obligatoire).

## 7. Choix technologiques

| Besoin | Outil | Justification |
|---|---|---|
| Préparer les données | pandas | Jointure des tables, volume modeste |
| Modéliser | scikit-learn | Baseline et gradient boosting dans une seule bibliothèque |
| Suivre les essais | MLflow | Implémenté : run local enregistré dans `mlflow.db` et `mlruns/` (groupe `mlops`) |
| Versionner les données | DVC | Implémenté : CSV suivis par `data/*.csv.dvc`, pipeline `dvc.yaml` / `dvc.lock`, cache local sans remote |
| Servir le modèle | FastAPI | Validation et documentation automatiques |
| Interface | Streamlit | Rapide à construire en Python |
| Tester | pytest | Vérifier la préparation et l'API |
| Déployer | Docker | Même environnement partout |

## 8. Risques, éthique, confidentialité

1. **Les données contiennent-elles des données personnelles ? Lesquelles ?** Elles sont anonymisées, mais gardent des identifiants clients et une localisation approximative (ville, préfixe postal).
2. **Peut-on s'en passer ou les anonymiser ?** Les identifiants servent seulement aux jointures et sont exclus du modèle. La localisation sert à calculer la distance.
3. **Qui peut être lésé par une erreur ?** Le client (retard non signalé), l'entrepôt (coûts inutiles), un vendeur ou une région jugés « à risque » à tort.
4. **Les données couvrent-elles tous les cas d'usage (lieux, périodes, populations) ?** Non : Brésil seulement, 2016–2018. Les régions et les périodes rares sont moins bien représentées.
5. **Quelle erreur coûte le plus, et à qui ?** Hypothèse : le retard non détecté, qui touche le client puis l'image de l'entreprise. Les coûts réels restent à confirmer ; aucune analyse coût/bénéfice chiffrée n'est fournie.
6. **Qui valide les décisions, et peut les corriger ?** Le responsable des expéditions. Le système classe les commandes, il ne décide pas. Le modèle actuel échouant au critère d'acceptation, aucun déploiement automatique n'est recommandé.
7. **Des données sortent-elles de l'organisation (API externe) ?** Non pour le modèle ML, exécuté en local. Le bonus RAG utilise lui aussi un LLM local (Ollama, URL locale obligatoire) : les questions et les extraits de procédures ne quittent pas la machine.
8. **Comment le système pourrait-il être détourné ?** Un vendeur pourrait annoncer des délais très longs pour paraître moins risqué. Une personne sans autorisation pourrait interroger l'API, d'où la clé `X-API-Key` obligatoire via `RETARD_API_KEY` (aucune clé par défaut, `.env.example` vide, l'API refuse de démarrer sans clé).

## 9. Limites et hors périmètre

- Pas de prédiction de la durée exacte du retard.
- Pas d'optimisation des tournées.
- Pas de météo ni de trafic.
- Données de 2016–2018 au Brésil : le modèle ne se transfère pas tel quel à un entrepôt marocain.
- Dérive temporelle forte et critère d'acceptation non rempli sur le test ; seules les commandes livrées sont modélisées ; le modèle retenu n'utilise que 4 variables du contrat sur 11.
- **Écart validation/test (18,1 % vs 5,4 % de précision quotidienne)** : le taux de retard baisse de 5,9 % à 3,5 %, mais le lift par rapport au taux de base chute aussi d'environ 3× à 1,6× ; le modèle généralise mal à la période ultérieure. Dérive temporelle soupçonnée, cause non identifiée (aucune analyse par semaine, région ou délai promis).
