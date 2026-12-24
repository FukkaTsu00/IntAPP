# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** G2  ·  **Membres :** Abderrahmane Ezzahre Elidrissi   ·  **Date :** 08/12/2026

## 1. Mise en place (dans `TP/TP8`)

```
NAME                    ID              SIZE      MODIFIED
qwen2.5:1.5b            65ec06548149    986 MB    34 minutes ago
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    2 hours ago
```

Dernière ligne de `python -m pytest` avant tout code :
16 failed, 57 passed, 4 warnings


## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction.** Sur les 5 messages de messages.txt, combien de réponses du LLM seront valides sans le schéma imposé ? Et avec ?.

```python
class Incident(BaseModel):
    machine: str
    symptome: Literal["surchauffe", "vibration", "bruit", "fuite", "arret", "autre"]
    urgence: int = Field(ge=1, le=3)
    temperature_c: float | None = Field(default=None, ge=-20, le=150)


def extraire_incident(message: str, llm: LLM) -> Incident:
    consigne = (
        "Extrais l'incident de ce message de technicien. Réponds uniquement en JSON "
        f"avec les champs machine, symptome, urgence (1 à 3), temperature_c.\n\n{message}"
    )
    erreur = None
    for _ in range(2):
        invite = consigne if erreur is None else (
            f"{consigne}\n\nRéponse invalide : {erreur}. Corrige-la."
        )
        brut = llm(invite)
        try:
            return Incident.model_validate_json(brut)
        except ValidationError as err:
            erreur = err.errors()[0]["msg"]
    raise ValueError("Le LLM n'a pas produit de JSON valide")
```

Sorties de `python -m maintai.llm "..."` :

```
> python -m maintai.llm "la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin"
{"machine": "la presse 3", "symptome": "vibration", "urgence": 3, "temperature_c": 85.0}
Temps de réponse : 12.2197523 secondes

> python -m maintai.llm "Compresseur C2 : bruit métallique au démarrage, rien d'urgent"
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
Temps de réponse : 9.568132 secondes

```


**Incident valide mais incomplet.** Message : « la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin ».
Réponse : `symptome = "vibration"`, `temperature_c = 85.0`. Pydantic l'accepte : tous les champs respectent le
schéma. Mais le technicien décrit deux symptômes (surchauffe et vibration) et le formulaire n'en accepte qu'un :
le modèle a gardé la vibration et la surchauffe n'apparaît plus que dans la température. Pydantic vérifie la forme
de la réponse, pas sa justesse ni sa complétude.

## 3. Sprint 2 : chercher par le sens

**Prédiction (30 vs 150 mots).** Non écrite avant l'exécution.

```python
def decouper(texte: str, taille: int = 60, chevauchement: int = 15) -> list[str]:
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    mots = texte.split()
    morceaux = []
    pas = taille - chevauchement
    for debut in range(0, len(mots), pas):
        fin = debut + taille
        morceaux.append(" ".join(mots[debut:fin]))
        if fin >= len(mots):
            break
    return morceaux


def chercher(question: str, index: Index, embed: Embedder, k: int = 3) -> list[dict]:
    q = normaliser(embed([question]))[0]
    scores = index.vecteurs @ q
    indices = np.argsort(scores)[::-1][:k]
    return [
        {
            "source": index.morceaux[i]["source"],
            "texte": index.morceaux[i]["texte"],
            "score": round(float(scores[i]), 3),
        }
        for i in indices
    ]
```

Question d'essai :

```
python -m maintai.rag.index --question "Que faire si la vibration dépasse 15 mm/s ?"
0.666  procedure_vibration.md   # Procédure : vibration anormale Cette procédure s'applique à toutes l...
0.635  procedure_vibration.md   et 15 mm/s, la machine reste en service mais une inspection est progra...
0.577  procedure_vibration.md   dans le registre de maintenance. La remise en service n'est autorisée ...
```

Mesures :

```
python -m maintai.rag.index --taille 30 --chevauchement 10
118 morceaux de 30 mots (chevauchement 10), vecteurs de 1024 nombres, 65 s
hit@3 = 0.80 (12/15)    hit@1 = 0.53 (8/15)

python -m maintai.rag.index
55 morceaux de 60 mots (chevauchement 15), vecteurs de 1024 nombres, 53 s
hit@3 = 0.87 (13/15)    hit@1 = 0.60 (9/15)

python -m maintai.rag.index --taille 150 --chevauchement 30
22 morceaux de 150 mots (chevauchement 30), vecteurs de 1024 nombres, 47 s
hit@3 = 0.87 (13/15)    hit@1 = 0.67 (10/15)
```

| Taille, chevauchement | Morceaux | Index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 30, 10 | 118 | 65 | 0.53 (8/15) | 0.80 (12/15) |
| 60, 15 | 55 | 53 | 0.60 (9/15) | 0.87 (13/15) |
| 150, 30 | 22 | 47 | 0.67 (10/15) | 0.87 (13/15) |

Lecture : 30 mots est le moins bon sur les deux mesures. 60 et 150 mots ont le même hit@3 (13/15) ; 150 gagne
une question sur hit@1. Une question vaut 6,7 points : des écarts de 1 à 2 questions sont minces.

**Une question ratée.** « Pourquoi la presse 3 est-elle tombée en panne en 2024 ? » (ratée à k=3 avec 30 mots).
Sortie de la recherche sur l'index 30 mots : non obtenue, la commande n'a rien affiché.
Hypothèse non vérifiée : avec des morceaux de 30 mots, la cause de la panne est séparée du début du rapport.

## 4. Décision : l'ADR 007 « taille des morceaux »

Fichier `docs/adr/007-taille-des-morceaux.md`, créé à partir de `000-modele.md`.

Décision : morceaux de 60 mots, chevauchement 15. 30 mots est le moins bon sur les deux mesures. 60 et 150 ont
le même hit@3 (13/15), et 150 ne gagne qu'une question sur hit@1, écart trop mince pour conclure. En séance 11,
3 morceaux de 150 mots font environ 450 mots de contexte pour le LLM, contre environ 180 à 60 mots : sur un
portable sans carte graphique, un prompt plus court est plus rapide. Ce choix nous coûte une question sur hit@1
par rapport à 150. À revoir si le LLM ne lit que le premier morceau, et à réévaluer avec plus de 15 questions.

## 5. Questions de compréhension

1. `extraire_incident` reçoit le LLM en paramètre pour pouvoir injecter un faux LLM dans les tests. La CI de
   GitHub n'a pas Ollama : sans ce paramètre, les tests appelleraient un serveur inexistant et échoueraient.
2. Non. Le faux LLM est programmé pour échouer puis réussir : le test prouve que le code de relance fonctionne,
   pas que le vrai modèle de 1,5 milliard de paramètres corrige ses erreurs.
3. Chaque modèle d'embedding construit son propre espace de vecteurs. Comparer une question d'un modèle à un
   index d'un autre n'a pas de sens : les cosinus seraient du bruit. Si on change de modèle, on reconstruit l'index.
4. Pas forcément. 0,40 est proche du 0,38 d'un texte sans rapport dans le polycopié, mais le seuil dépend du
   modèle et du corpus. Il faut comparer aux autres scores et vérifier que le morceau contient l'information.

## 6. Le rendu Git

- Branche : tp8 (à confirmer)
- Commits : non faits, aucun dépôt Git détecté à ce jour
- Lien de la pull request : pas encore ouverte
- État de la CI : non lancée

Dernière ligne de `python -m pytest` : `1 failed, 72 passed` (test_ci : le ci.yml racine est encore celui du TP7).

## 7. Ce qui reste flou

- Comment relier un dépôt Git, la structure TP/TP8 et le ci.yml à la racine : j'ai perdu du temps sur les
  chemins (dossiers imbriqués, pas de .git) et je ne sais pas encore si ma pull request sera verte.
- Pourquoi les morceaux de 150 mots donnent un meilleur hit@1 que ceux de 30 mots, alors que je m'attendais
  au contraire : est-ce le contexte, ou l'effet d'un corpus de seulement 15 questions ?
- Comment fixer un seuil de similarité pour savoir qu'un morceau est pertinent, puisqu'un score de 0,40 ne dit
  rien seul.