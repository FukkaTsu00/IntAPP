# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** G2  ·  **Membres :** Abderrahmane Ezzahre Elidrissi  ·  **Date :** 22/12/2026

---

## 1. Mise en place (dans `TP/TP10`)

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
27 failed, 106 passed, 6 warnings in 53.48s
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction.** Avec une panne ratée à 10 000 DH et une fausse alerte à 1 500 DH, le seuil le moins cher sera-t-il plus haut ou plus bas que 0,3 ? Pourquoi ?

Plus bas que 0,3, autour de 0,15. Une panne ratée coûte 10 000 DH contre 1 500 DH pour une fausse alerte : se tromper d'alerte est environ 6,7 fois moins cher que rater une panne. Le seuil théorique vaut 1500 / (1500 + 10000) ≈ 0,13, donc on alerte dès que la probabilité dépasse ≈ 0,13, bien avant 0,3.

Vos fonctions `matrice_confusion`, `metriques`, `cout`, `meilleur_seuil` et `seuil_theorique` :

```python
def matrice_confusion(y_vrai, proba, seuil: float) -> dict:
    """Les quatre cases : vrais positifs, faux positifs, faux négatifs, vrais négatifs."""
    m = {"vp": 0, "fp": 0, "fn": 0, "vn": 0}
    for y, p in zip(y_vrai, proba, strict=True):
        alerte = p >= seuil
        if y == 1:
            m["vp" if alerte else "fn"] += 1
        else:
            m["fp" if alerte else "vn"] += 1
    return m


def metriques(m: dict) -> dict:
    """Rappel, précision et F1 à partir de la matrice ; 0 quand la division est impossible."""
    vp, fp, fn = m["vp"], m["fp"], m["fn"]
    rappel = vp / (vp + fn) if vp + fn else 0.0
    precision = vp / (vp + fp) if vp + fp else 0.0
    f1 = 2 * rappel * precision / (rappel + precision) if rappel + precision else 0.0
    return {"rappel": round(rappel, 3), "precision": round(precision, 3), "f1": round(f1, 3)}


def cout(m: dict, cout_panne: float, cout_alerte: float) -> float:
    """Une panne ratée coûte cout_panne ; une fausse alerte coûte cout_alerte."""
    return m["fn"] * cout_panne + m["fp"] * cout_alerte


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Le seuil de plus faible coût ; à coût égal, le plus haut (moins d'alertes)."""
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))


def seuil_theorique(cout_panne: float, cout_alerte: float) -> float:
    """Le seuil qui minimise le coût si les probabilités du modèle sont justes (bien calibrées)."""
    return cout_alerte / (cout_panne + cout_alerte)
```

Sortie de `python -m maintai.evaluation` :

```
 seuil   VP   FP   FN   VN  rappel précision     F1   coût (DH)
  0.05  132  229    4  635   0.971     0.366  0.531     383,500
  0.10  125  163   11  701   0.919     0.434  0.590     354,500
  0.15  119  119   17  745   0.875     0.500  0.636     348,500  <- le moins cher
  0.20  114   96   22  768   0.838     0.543  0.659     364,000
  0.25  108   78   28  786   0.794     0.581  0.671     397,000
  0.30  102   62   34  802   0.750     0.622  0.680     433,000
  0.35   98   53   38  811   0.721     0.649  0.683     459,500
  0.40   93   47   43  817   0.684     0.664  0.674     500,500
  0.45   87   37   49  827   0.640     0.702  0.669     545,500
  0.50   78   28   58  836   0.574     0.736  0.645     622,000
  0.55   72   22   64  842   0.529     0.766  0.626     673,000
  0.60   65   18   71  846   0.478     0.783  0.594     737,000
  0.65   62   15   74  849   0.456     0.805  0.582     762,500
  0.70   55   10   81  854   0.404     0.846  0.547     825,000
  0.75   49    5   87  859   0.360     0.907  0.516     877,500
  0.80   37    4   99  860   0.272     0.902  0.418     996,000
  0.85   33    2  103  862   0.243     0.943  0.386   1,033,000
  0.90   22    1  114  863   0.162     0.957  0.277   1,141,500
  0.95   13    0  123  864   0.096     1.000  0.174   1,230,000
Seuil théorique : 0.130 ; seuil mesuré le moins cher : 0.15
```

| | Seuil 0,3 (avant) | Meilleur F1 | Le moins cher |
|---|---|---|---|
| seuil | 0,30 | 0,35 | 0,15 |
| rappel / précision | 0,750 / 0,622 | 0,721 / 0,649 | 0,875 / 0,500 |
| coût pour 1 000 relevés (DH) | 433 000 | 459 500 | 348 500 |

Pourquoi le seuil du meilleur F1 n'est-il pas le moins cher ?

Parce que le F1 traite la panne ratée et la fausse alerte comme deux erreurs de même poids (il compte seulement VP, FP, FN). Or une panne ratée coûte 10 000 DH et une fausse alerte 1 500 DH : à 0,35 le F1 est le meilleur (0,683) mais il reste 38 pannes ratées au lieu de 17 à 0,15, pour seulement 53 fausses alertes au lieu de 119. Le coût total est donc plus élevé (459 500 contre 348 500 DH).

## 3. Sprint 2 : expliquer le modèle

**Prédiction.** En lisant `maintai/dataset.py` (vibration × 0,6, température × 0,08, charge × 0,03, heures × 0,00008, puis pondération par l'écart-type), j'attends l'ordre vibration > température > charge > heures.

Sortie de `python -m maintai.explain` :

```
Coefficients (effet d'un écart-type sur le logit) : {'temperature_c': 1.37, 'vibration_mm_s': 2.164, 'load_pct': 1.248, 'runtime_hours': 0.718}
Importance par permutation (baisse de l'average precision) : {'temperature_c': 0.171, 'vibration_mm_s': 0.519, 'load_pct': 0.162, 'runtime_hours': 0.055}
Relevé : {'temperature_c': 72.5, 'vibration_mm_s': 6.1, 'load_pct': 85.0, 'runtime_hours': 15000}
  base (relevé moyen) : -3.728
  vibration_mm_s   +3.125
  temperature_c    +1.733
  load_pct         +1.313
  runtime_hours    +0.619
  logit = +3.062  ->  probabilité 0.9553
  le modèle donne : 0.9553
```

L'ordre des variables (coefficients, puis permutation) est-il le même ? Est-il celui que vous attendiez en lisant `maintai/dataset.py` ?

Oui : vibration (2,164 ; 0,519) > température (1,370 ; 0,171) > charge (1,248 ; 0,162) > heures (0,718 ; 0,055), pour les coefficients comme pour la permutation. C'est l'ordre attendu : la vibration a le plus fort effet dans la règle de génération et la plus grande dispersion.

Vos fonctions `importance_globale`, `contributions` et la route `/v1/explain` :

```python
def importance_globale(model) -> dict:
    """Le coefficient de chaque variable standardisée : l'effet d'un écart-type sur le logit."""
    coefs = model.named_steps["clf"].coef_[0]
    return {f: round(float(c), 3) for f, c in zip(FEATURES, coefs, strict=True)}


def contributions(model, releve: dict) -> dict:
    """Valeurs SHAP exactes d'un relevé, sur l'échelle du logit."""
    clf = model.named_steps["clf"]
    z = model.named_steps["scale"].transform(pd.DataFrame([releve])[FEATURES])[0]
    valeurs = {f: float(c * v) for f, c, v in zip(FEATURES, clf.coef_[0], z, strict=True)}
    base = float(clf.intercept_[0])
    logit = base + sum(valeurs.values())
    probabilite = 1 / (1 + math.exp(-logit))
    triees = sorted(valeurs.items(), key=lambda item: abs(item[1]), reverse=True)
    return {"base": round(base, 3), "contributions": {f: round(v, 3) for f, v in triees},
            "logit": round(logit, 3), "probabilite": round(probabilite, 4)}


@router.post("/explain", response_model=ExplicationOut)
def explain(reading: SensorReading) -> ExplicationOut:
    """TP10 : la probabilité, et ce que chaque variable y a contribué."""
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python -m maintai.train puis redémarrez l'API",
        )
    return ExplicationOut(**contributions(predictor.model, reading.model_dump()))
```

Un relevé de votre choix envoyé à `/v1/explain` (72,5 °C, 6,1 mm/s, 85 %, 15 000 h), et ce que vous diriez au chef d'équipe en une phrase :

```
{"probabilite": 0.9553, "base": -3.728,
 "contributions": {"vibration_mm_s": 3.125, "temperature_c": 1.733, "load_pct": 1.313, "runtime_hours": 0.619}}
```

« Cette machine est signalée à 95 % : c'est surtout sa vibration (3,1 sur 3,1 du logit), puis sa température et sa charge - à inspecter en priorité les roulements et le serrage. » (La même probabilité que `/v1/predict` : 0,9553, alerte vraie au seuil 0,15.)

## 4. Sprint 3 : tester le comportement, documenter, livrer

Vos tests de `tests/test_comportement.py` :

```python
@pytest.mark.parametrize("variable", FEATURES)
def test_plus_d_usure_fait_monter_le_risque(model, variable):
    use = {**NORMAL, variable: NORMAL[variable] + HAUSSES[variable]}
    assert proba(model, use) > proba(model, NORMAL)


def test_l_ordre_des_champs_ne_change_rien(model):
    inverse = dict(reversed(list(NORMAL.items())))
    assert proba(model, inverse) == pytest.approx(proba(model, NORMAL))


def test_une_machine_tres_usee_declenche_une_alerte(model):
    usee = {"temperature_c": 85.0, "vibration_mm_s": 9.0, "load_pct": 95.0, "runtime_hours": 19000}
    assert proba(model, usee) >= get_settings().threshold
```

Classez les fichiers de `tests/` par niveau (un fichier peut apparaître deux fois) :

| Niveau | Fichiers |
|---|---|
| données (colonnes attendues, fichier refusé, découpage stratifié) | test_data, test_monitoring (9 tests) |
| modèle (meilleur que la baseline, qualité minimale, direction, invariance, explications) | test_train, test_tracking, test_evaluation, test_explain, test_comportement (30 tests) |
| API (une requête HTTP, son code et sa réponse : 200, 401, 403, 422, 503) | test_api, test_security, test_assistant_api, test_explain_api (26 tests) |
| client et interface (le client Python, l'application Streamlit) | test_client, test_ui, test_cli (8 tests) |
| RAG et LLM (recherche, réponses citées, injections, avec un faux LLM) | test_rag, test_answer, test_llm, test_securite_rag (41 tests) |
| livraison (paquet, Docker, CI, fiche du modèle) | test_package, test_docker, test_ci, test_model_card (19 tests) |

La fiche `docs/model_card.md` est remplie (`tests/test_model_card.py` passe) : **oui** - 133 passed au total.

Le tag `v1.0.0` et l'image publiée sur `ghcr.io` (lien) :

Pas encore publié : le tag n'est posé qu'après la fusion de la PR `tp10 → main`. Image attendue : `ghcr.io/fukkatsu00/maintai:v1.0.0`.

## 5. Décision : l'ADR 009 « le seuil par le coût »

Fait : `docs/adr/009-seuil-par-le-cout.md`.

- Coûts retenus : panne ratée 10 000 DH, fausse alerte 1 500 DH.
- Options : 0,30 (ancien seuil, 433 000 DH) ; meilleur F1 0,35 (459 500 DH) ; le moins cher 0,15 (348 500 DH).
- Choix : 0,15, proche du seuil théorique 0,130.
- Pour l'atelier : environ 119 alertes au lieu de 62 pour 1 000 relevés (≈ 12/jour), mais 17 pannes ratées sur 136 au lieu de 34.

## 6. Questions de compréhension

1. **Le modèle a une exactitude de 0,864, exactement comme la méthode qui ne prédit jamais de panne. Est-il inutile ?**
   Non : l'exactitude est trompeuse quand la panne est rare. « Jamais de panne » obtient 0,864 d'exactitude mais 0 de rappel ; le modèle obtient 0,875 de rappel et 0,500 de précision au seuil 0,15, soit 119 pannes attrapées sur 136. C'est le rappel et le coût qui départagent.

2. **Un collègue propose le seuil 0,5 parce que c'est le milieu. Que lui répondez-vous, chiffres à l'appui ?**
   À 0,5 : rappel 0,574, précision 0,736, coût 622 000 DH pour 1 000 relevés, contre 348 500 DH à 0,15. Le « milieu » de [0,1] n'a pas de sens ici : 58 pannes sur 136 passeraient, alors qu'une panne ratée coûte 10 000 DH contre 1 500 DH pour une alerte évitée.

3. **Pour ce modèle, base + contributions = logit. Pourquoi ce calcul exact ne marcherait-il pas tel quel pour une forêt aléatoire ?**
   Parce que ce calcul exploite l'additivité exacte de la régression logistique : contribution = coefficient × valeur standardisée. Une forêt aléatoire est une somme d'arbres avec des seuils et des interactions, ni linéaire ni additive variable par variable. Il faudrait une méthode approchée ou spécifique aux arbres (TreeSHAP, SHAP par échantillonnage, LIME).

4. **Un test de comportement échoue après un nouvel entraînement, alors que tous les tests unitaires passent. Que s'est-il probablement passé ?**
   Le code fonctionne mais le modèle produit a changé : les données ou les hyperparamètres ont changé, et le nouveau modèle ne respecte plus une propriété attendue (monotonie, invariance, qualité minimale au seuil). Les tests unitaires vérifient des fonctions isolées, les tests de comportement vérifient le modèle entraîné lui-même.

## 7. Le rendu Git

- Branche : `tp10`
- Commits : `1868462` (TP10 : seuil par le coût, explications, fiche) et `2d4a1ae` (version 1.0.0)
- Pull request : `tp10 → main` - https://github.com/FukkaTsu00/IntAPP/compare/main...tp10
- État de la CI : à vérifier sur GitHub (local : 133 passed)
- Tag : `v1.0.0` à poser après la fusion de la PR

## 8. Ce qui reste flou

- La calibration réelle du modèle : le seuil théorique (0,130) suppose des probabilités justes, ce qui n'a pas été vérifié par une courbe de calibration.
- La transposition à de vraies données : les coûts (10 000 / 1 500 DH) et les performances sont mesurés sur des données synthétiques.
- L'image `ghcr.io` : elle dépend de la CI du tag, pas encore déclenchée.
