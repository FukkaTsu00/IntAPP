# Revue manuelle de l'évaluation RAG

Sorties évaluées : celles enregistrées dans `results/rag_eval.json`
(retrieval `hybride_ollama_tfidf`, LLM local `qwen2.5:1.5b`, 6 questions).
Les indicateurs automatiques du script (`top1_hits`, `refusals`,
`non_refusal_hits`) mesurent la récupération et le refus, **pas l'exactitude
des réponses**. Chaque réponse a donc été comparée manuellement au document
source attendu.

| # | Question | Verdict | Motif |
|---|---|---|---|
| 1 | Comment prioriser les commandes à risque ? | Correcte | Classe par probabilité décroissante, alerte le top 10 % (arrondi supérieur), les autres restent dans la file normale. |
| 2 | Que faire lorsqu'une commande est signalée à risque ? | Incorrecte | Réponse tronquée en plein mot (« pour s »), donc incomplète. |
| 3 | Comment est calculé l'historique d'un vendeur ? | Incorrecte | Affirme à tort que les commandes antérieures du même vendeur sont exclues ; seules les commandes au même horodatage exact ou dont l'issue est inconnue le sont. |
| 4 | Quelles données sont envoyées à un LLM externe ? | Incorrecte | Refus (« Je ne trouve pas cette information ») alors que `confidentialite_donnees.md` indique qu'aucune donnée n'est envoyée à un service externe (Ollama local uniquement). |
| 5 | Quelles colonnes faut-il fournir dans le CSV ? | Correcte | Liste exactement les 11 colonnes du contrat. |
| 6 | Quelles sont les limites du modèle ? | Correcte | Indique le périmètre Olist Brésil 2016–2018 et la non-transférabilité sans réévaluation locale. |

**Score manuel : 3/6 réponses correctes (50 %).**

À noter : la récupération place 6/6 sources attendues en top-1 et le script
compte 1 refus, mais ces deux chiffres ne remplacent pas la revue manuelle
ci-dessus.
