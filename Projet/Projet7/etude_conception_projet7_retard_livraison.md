# ├ëtude de conception ΓÇô Pr├⌐diction de retard de livraison

Groupe : Abderrahmane Ezzahre Elidrissi, Alaaeddine Bakkar, El Mehdi Essakhi, Othmane Ettayam ┬╖ Version : brouillon ┬╖ Date : 23/12/2026

## 1. Contexte et utilisateurs

- Organisation ou situation : entrep├┤t e-commerce qui exp├⌐die des commandes avec une date de livraison promise au client.
- Utilisateur principal (un r├┤le pr├⌐cis) : responsable des exp├⌐ditions.

## 2. Probl├¿me et d├⌐cision

- D├⌐cision que l'utilisateur prend avec le syst├¿me : quelles commandes traiter en priorit├⌐ (pr├⌐paration acc├⌐l├⌐r├⌐e, transporteur plus rapide ou client pr├⌐venu).
- Moment de la pr├⌐diction : ├á la validation de la commande, avant la remise au transporteur.
- Fr├⌐quence : chaque jour, sur les commandes en attente.
- Cons├⌐quence d'une erreur, et pour qui :
  - Retard non d├⌐tect├⌐ (faux n├⌐gatif) : le client est livr├⌐ en retard sans ├¬tre pr├⌐venu ; l'entreprise risque r├⌐clamations et mauvais avis.
  - Fausse alerte (faux positif) : l'entrep├┤t d├⌐pense du temps et des frais de transport inutilement.

## 3. Approche par sous-probl├¿me

| Sous-probl├¿me | Approche (r├¿gles / ML / DL / LLM / RAG) | Pourquoi pas une approche plus simple |
|---|---|---|
| Estimer le risque de retard | ML : r├⌐gression logistique, puis gradient boosting | Une r├¿gle sur le d├⌐lai promis ignore les interactions (distance, vendeur, poids, p├⌐riode). ├Ç confirmer contre la baseline. |
| Choisir les commandes ├á traiter | R├¿gle : les 10 % les plus risqu├⌐es (selon la capacit├⌐) | La r├¿gle suffit, pas besoin de mod├¿le. |
| R├⌐pondre aux questions sur les proc├⌐dures logistiques (bonus) | RAG avec sources | Une recherche par mots-cl├⌐s ├⌐choue si la question est reformul├⌐e. ├Ç faire seulement apr├¿s le mod├¿le ML. |

## 4. Donn├⌐es

| Jeu de donn├⌐es | Source et licence | Volume | Donn├⌐es personnelles ? |
|---|---|---|---|
| Brazilian E-Commerce (Olist) | Kaggle `olistbr/brazilian-ecommerce`, CC BY-NC-SA 4.0 | Environ 100 000 commandes, 2016ΓÇô2018 | Donn├⌐es r├⌐elles anonymis├⌐es ; identifiants et localisation approximative (ville, pr├⌐fixe postal) |

- Cible : `retard = 1` si la date de livraison r├⌐elle d├⌐passe la date estim├⌐e (comparaison par jour).
- Variables autoris├⌐es : d├⌐lai promis, jour et mois d'achat, distance vendeurΓÇôclient, poids et volume, frais de port, cat├⌐gorie, historique du vendeur calcul├⌐ sur les commandes pass├⌐es uniquement.
- Variables interdites (fuite de donn├⌐es) : date de remise au transporteur, date de livraison r├⌐elle, avis client, statut final.
- Limite : Olist est une marketplace br├⌐silienne, pas un entrep├┤t unique.

## 5. M├⌐triques, baseline et crit├¿res d'acceptation

- Baseline et son r├⌐sultat : (a) toujours pr├⌐dire ┬½ ├á l'heure ┬╗ ; (b) r├⌐gression logistique avec peu de variables. R├⌐sultat : [├á mesurer].
- M├⌐trique principale et pourquoi : PR-AUC, car les retards sont rares. L'accuracy est trompeuse : pr├⌐dire ┬½ jamais de retard ┬╗ donne d├⌐j├á un score ├⌐lev├⌐ sans d├⌐tecter un seul retard.
- M├⌐trique op├⌐rationnelle : pr├⌐cision et rappel sur les 10 % de commandes les plus risqu├⌐es.
- Crit├¿res d'acceptation : sur un jeu de test temporel (les 20 % de commandes les plus r├⌐centes), la pr├⌐cision dans les 10 % les plus risqu├⌐s est au moins 2 fois le taux de retard du jeu de test.

## 6. Architecture pr├⌐vue

Flux : `Donn├⌐es CSV (Olist)` ΓåÆ `Validation et pr├⌐paration` ΓåÆ `Entra├«nement (suivi MLflow, donn├⌐es versionn├⌐es DVC)` ΓåÆ `Mod├¿le enregistr├⌐` ΓåÆ `API FastAPI` ΓåÆ `Interface Streamlit`

1. **C┼ôur ML :** module Python pour le chargement, les variables, l'entra├«nement et la pr├⌐diction. La m├¬me pr├⌐paration sert ├á l'entra├«nement et ├á l'API.
2. **API :** re├ºoit une commande, valide les champs (Pydantic), v├⌐rifie la cl├⌐ `X-API-Key`, renvoie la probabilit├⌐ de retard.
3. **Interface :** liste des commandes en attente, tri├⌐es par risque.
4. **Bonus RAG :** assistant sur les proc├⌐dures logistiques, avec sources.

## 7. Choix technologiques

| Besoin | Outil | Justification |
|---|---|---|
| Pr├⌐parer les donn├⌐es | pandas | Jointure des tables, volume modeste |
| Mod├⌐liser | scikit-learn | Baseline et gradient boosting dans une seule biblioth├¿que |
| Suivre les essais | MLflow | Comparer les mod├¿les et garder les param├¿tres |
| Versionner les donn├⌐es | DVC | Reproduire un entra├«nement |
| Servir le mod├¿le | FastAPI | Validation et documentation automatiques |
| Interface | Streamlit | Rapide ├á construire en Python |
| Tester | pytest | V├⌐rifier la pr├⌐paration et l'API |
| D├⌐ployer | Docker | M├¬me environnement partout |

## 8. Risques, ├⌐thique, confidentialit├⌐

1. **Les donn├⌐es contiennent-elles des donn├⌐es personnelles ? Lesquelles ?** Elles sont anonymis├⌐es, mais gardent des identifiants clients et une localisation approximative (ville, pr├⌐fixe postal).
2. **Peut-on s'en passer ou les anonymiser ?** Les identifiants servent seulement aux jointures et sont exclus du mod├¿le. La localisation sert ├á calculer la distance.
3. **Qui peut ├¬tre l├⌐s├⌐ par une erreur ?** Le client (retard non signal├⌐), l'entrep├┤t (co├╗ts inutiles), un vendeur ou une r├⌐gion jug├⌐s ┬½ ├á risque ┬╗ ├á tort.
4. **Les donn├⌐es couvrent-elles tous les cas d'usage (lieux, p├⌐riodes, populations) ?** Non : Br├⌐sil seulement, 2016ΓÇô2018. Les r├⌐gions et les p├⌐riodes rares sont moins bien repr├⌐sent├⌐es.
5. **Quelle erreur co├╗te le plus, et ├á qui ?** Hypoth├¿se : le retard non d├⌐tect├⌐, qui touche le client puis l'image de l'entreprise. Les co├╗ts r├⌐els restent ├á confirmer.
6. **Qui valide les d├⌐cisions, et peut les corriger ?** Le responsable des exp├⌐ditions. Le syst├¿me classe les commandes, il ne d├⌐cide pas.
7. **Des donn├⌐es sortent-elles de l'organisation (API externe) ?** Non pour le mod├¿le ML, ex├⌐cut├⌐ en local. Le bonus RAG devra utiliser un LLM local, sinon les questions et les extraits sortiraient.
8. **Comment le syst├¿me pourrait-il ├¬tre d├⌐tourn├⌐ ?** Un vendeur pourrait annoncer des d├⌐lais tr├¿s longs pour para├«tre moins risqu├⌐. Une personne sans autorisation pourrait interroger l'API, d'o├╣ la cl├⌐.

## 9. Limites et hors p├⌐rim├¿tre

- Pas de pr├⌐diction de la dur├⌐e exacte du retard.
- Pas d'optimisation des tourn├⌐es.
- Pas de m├⌐t├⌐o ni de trafic.
- Donn├⌐es de 2016ΓÇô2018 au Br├⌐sil : le mod├¿le ne se transf├¿re pas tel quel ├á un entrep├┤t marocain.
