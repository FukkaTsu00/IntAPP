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
- Variables autorisées : délai promis, jour et mois d'achat, distance vendeur–client, poids et volume, frais de port, catégorie, historique du vendeur calculé sur les commandes passées uniquement.
- Variables interdites (fuite de données) : date de remise au transporteur, date de livraison réelle, avis client, statut final.
- Limite : Olist est une marketplace brésilienne, pas un entrepôt unique.

## 5. Métriques, baseline et critères d'acceptation

- Baseline et son résultat : (a) toujours prédire « à l'heure » ; (b) régression logistique avec peu de variables. Résultat : (a) toujours prédire « à l'heure » donne une précision@10 % nulle et une PR-AUC de 0,0349 sur le test (équivalent au hasard) ; (b) régression logistique avec peu de variables (`promised_days`, `distance_km`, `weight_g`, `freight_value`) obtient une PR-AUC de 0,0807, une précision@10 % de 0,0772 et un rappel@10 % de 0,2211 sur le test. Le modèle retenu par validation est cette petite régression logistique, réentraînée sur tout le train ; les autres candidats (logistique complète, gradient boosting) font moins bien sur le test (PR-AUC 0,0684 et 0,0750).
- Métrique principale et pourquoi : PR-AUC, car les retards sont rares. L'accuracy est trompeuse : prédire « jamais de retard » donne déjà un score élevé sans détecter un seul retard.
- Métrique opérationnelle : précision et rappel sur les 10 % de commandes les plus risquées.
- Critères d'acceptation : sur un jeu de test temporel (les 20 % de commandes les plus récentes), la précision dans les 10 % les plus risqués est au moins 2 fois le taux de retard du jeu de test. Résultat : seuil requis 0,0699 (2 × 0,0349), précision obtenue 0,0772 → critère rempli.

## 6. Architecture prévue

Flux : `Données CSV (Olist)` → `Validation et préparation` → `Entraînement (suivi MLflow, données versionnées DVC)` → `Modèle enregistré` → `API FastAPI` → `Interface Streamlit`

1. **Cœur ML :** module Python pour le chargement, les variables, l'entraînement et la prédiction. La même préparation sert à l'entraînement et à l'API.
2. **API :** reçoit une commande, valide les champs (Pydantic), vérifie la clé `X-API-Key`, renvoie la probabilité de retard.
3. **Interface :** liste des commandes en attente, triées par risque.
4. **Bonus RAG :** assistant sur les procédures logistiques, avec sources. Implémenté dans `src/retard/rag.py` : corpus local `docs/procedures/`, recherche hybride embeddings Ollama locaux (`bge-m3`) + TF-IDF (repli TF-IDF pur), génération par LLM local (`qwen2.5:1.5b`) avec repli extractif, sources affichées dans l'interface et exposées par `POST /v1/assistant`. Évaluation rapide : 6 questions de référence, 6/6 sources attendues en top-1 (`results/rag_eval.json`). Aucune donnée n'est envoyée à l'extérieur (URL Ollama locale obligatoire).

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
5. **Quelle erreur coûte le plus, et à qui ?** Hypothèse : le retard non détecté, qui touche le client puis l'image de l'entreprise. Les coûts réels restent à confirmer.
6. **Qui valide les décisions, et peut les corriger ?** Le responsable des expéditions. Le système classe les commandes, il ne décide pas.
7. **Des données sortent-elles de l'organisation (API externe) ?** Non pour le modèle ML, exécuté en local. Le bonus RAG utilise lui aussi un LLM local (Ollama, URL locale obligatoire) : les questions et les extraits de procédures ne quittent pas la machine.
8. **Comment le système pourrait-il être détourné ?** Un vendeur pourrait annoncer des délais très longs pour paraître moins risqué. Une personne sans autorisation pourrait interroger l'API, d'où la clé.

## 9. Limites et hors périmètre

- Pas de prédiction de la durée exacte du retard.
- Pas d'optimisation des tournées.
- Pas de météo ni de trafic.
- Données de 2016–2018 au Brésil : le modèle ne se transfère pas tel quel à un entrepôt marocain.
