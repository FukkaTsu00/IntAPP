# ADR 008 : réponses et citations de l'assistant (RAG)

Date : 15/12/2026 · Auteurs : EL MEHDI ES-SAKHI

## Contexte

En séance 11, l'assistant répond aux questions des techniciens à partir des documents de l'atelier indexés en séance 10 (18 documents, morceaux de 150 mots — chevauchement 30, ADR 007 — soit 23 morceaux), avec le LLM `qwen2.5:1.5b` sur un portable sans carte graphique (10 à 40 s par réponse). Le chef d'atelier exige que chaque réponse indique toujours d'où elle vient, et l'assistant doit s'abstenir quand les documents ne contiennent pas la réponse plutôt que d'inventer. Il faut donc décider : combien de morceaux donner au modèle (k), à partir de quel score un morceau mérite d'être lu (seuil), sous quelle forme les citations sont rendues et vérifiées, et que faire quand rien de pertinent n'est trouvé.

## Options étudiées

**Nombre de morceaux (k).**

1. k=1 : consigne courte et rapide, mais tout repose sur le meilleur morceau ; or à hit@1 (ADR 007, 150 mots) le bon document n'est en tête que 10 fois sur 15.
2. k=3 : le défaut du starter ; hit@3 de 13/15 mesuré en séance 10 pour les morceaux de 150 mots, pour environ 450 mots de contexte par question.
3. k≥5 : plus de chances que la réponse soit dans le contexte, mais une consigne plus longue (plus lente sur CPU) et plus de passages voisins qui se mélangent — observé dans notre échantillon : la réponse « vibration » cite aussi `procedure_surchauffe.md` en trop.

**Seuil SCORE_MIN.**

1. Pas de seuil (0) : le LLM est toujours appelé, même pour une question sans rapport ; il peut alors répondre « à côté » à partir de morceaux trop loin.
2. 0,35 (starter) : juste sous la plus faible question « du corpus » des mesures de référence du polycopié (20 questions : meilleurs cosinus 0,415–0,733 dans le corpus contre 0,198–0,616 hors corpus). À 0,45, on perdait 2 bonnes questions.
3. Seuil plus haut : abstentions plus nettes et réponses plus rapides quand rien ne passe, mais abandons de bonnes questions.

Les deux familles de cosinus se chevauchent : **aucun seuil ne sépare le corpus du hors-corpus**. Le seuil écarte seulement les questions sans rapport ; la règle 2 de la consigne (« si la réponse n'y est pas, répondre exactement : Je ne trouve pas… ») fait le reste — imparfaitement (voir Conséquences).

**Format des citations.**

1. Sources en prose libre dans le texte : invérifiables automatiquement, fragiles à relire.
2. Formulaire JSON imposé `Reponse { reponse: str, sources: list[str] }` (schéma transmis au modèle), validé par Pydantic, puis filtré par le code : seules les sources parmi les morceaux réellement donnés au modèle survivent, dédoublonnées dans l'ordre ; s'il n'en reste aucune, la réponse devient « Je ne trouve pas ». Le champ `sources` est **sans valeur par défaut** : avec `= []`, il n'est pas requis dans le schéma, le modèle s'arrêtait après `reponse` et ne citait jamais rien (mesuré, test `test_sources_est_obligatoire_dans_le_schema`).
3. Aucune source : rejeté, le chef d'atelier exige la provenance de chaque réponse.

**Quand rien de pertinent n'est trouvé.**

1. Laisser le LLM répondre au mieux : risque d'invention présentée avec assurance.
2. Abstention en couches, retenue : aucun morceau ≥ seuil → `PAS_TROUVE` **sans appeler le LLM** (réponse en ~3,5 s au lieu de 10–40 s) ; JSON invalide → `PAS_TROUVE` ; aucune source vérifiable → `PAS_TROUVE`. La réponse d'abstention est la chaîne exacte `PAS_TROUVE = "Je ne trouve pas la réponse dans les documents."`

## Décision

k = 3, seuil `SCORE_MIN = 0,35`, morceaux de 150 mots / chevauchement 30 (ADR 007), citations au format JSON imposé `Reponse` avec `sources` obligatoire et vérifié par le code, abstention `PAS_TROUVE` quand rien de pertinent n'est trouvé (avant l'appel au LLM si aucun morceau ne passe le seuil, après validation sinon).

Raison principale : c'est le compromis mesuré entre le hit@3 de la recherche (séance 10), le temps de réponse sur CPU sans carte graphique, et la vérifiabilité des citations par le code plutôt que par la seule consigne. Les conditions de sécurité se composent avec cette décision : les morceaux sont filtrés par rôle **avant** la recherche (`acces: admin` jamais donné à un technicien) et les phrases qui donnent des ordres au modèle sont retirées à l'indexation, donc une citation ne peut provenir que d'un morceau autorisé et nettoyé.

## Conséquences

- Facilite : une source inventée est retirée par le code (testé) ; sans aucun morceau proche, la réponse est rapide et ne coûte aucun appel LLM ; l'API et l'interface affichent la réponse avec ses sources vérifiées.
- Mesures sur notre échantillon manuel (3 questions du corpus, 2 hors corpus, §2 du compte rendu) : 2 réponses justes, 1 abandon (la surchauffe à 85 °C est dans le corpus mais le modèle a répondu « Je ne trouve pas »), 1 abstention correcte hors corpus, et **1 fausse mais citée** : à « durée de vie d'une batterie ? », le modèle répond « une charge complète dure huit heures » en citant `notice_convoyeur.md`, alors que la phrase vient du `manuel_atelier.md` et parle de la durée d'une charge, pas de la vie de la batterie. Une citation qui survit à la vérification prouve que le document a été donné au modèle, pas que la phrase est fidèle ni juste. À titre de comparaison, les mesures de référence du polycopié sur 20 questions donnent 10 justes, 3 fausses citées et 2 abandons sur les 15 du corpus, et 4 « Je ne trouve pas » sur les 5 hors corpus.
- Limites observées à surveiller : source « parasite » quand le modèle répond `PAS_TROUVE` tout en citant un document donné (observé deux fois) — le code vérifie le nom, pas la cohérence texte/source ; ajout non sourcé dans une réponse par ailleurs juste (« les câbles », question du bruit de métal) ; la consigne n'est pas toujours suivie (réponse vibration en 7 phrases malgré « deux phrases au plus »). D'où les couches code autour du modèle, et le fait que MaintAI affiche la réponse sans jamais agir à partir d'elle.
- À réévaluer quand le corpus ou le modèle changeront : k et le seuil doivent être remesurés sur un jeu de questions plus grand (un écart d'une question vaut 7 points sur 15) ; si le modèle d'embedding change, l'index doit être reconstruit (les vecteurs ne sont pas comparables entre modèles) ; envisager d'effacer `sources` quand `reponse == PAS_TROUVE`.
