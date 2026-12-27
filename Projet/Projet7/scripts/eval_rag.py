"""Évaluation rapide du bonus RAG sur des questions de référence.

Usage (depuis Projet/Projet7) :
    uv run python scripts/eval_rag.py

Écrit `results/rag_eval.json`. Si Ollama local n'est pas disponible, le script
mesure le repli TF-IDF + réponse extractive sans échouer.

Les indicateurs automatiques (sources top-1, refus, non-refus) ne mesurent pas
l'exactitude des réponses : celle-ci fait l'objet d'une revue manuelle
documentée dans `results/rag_eval_manuel.md`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from retard import config
from retard.rag import get_default_assistant

CASES = [
    {
        "question": "Comment prioriser les commandes à risque ?",
        "expected_source": "docs/procedures/priorisation_alertes.md",
    },
    {
        "question": "Que faire lorsqu'une commande est signalée à risque ?",
        "expected_source": "docs/procedures/gestion_retard_client.md",
    },
    {
        "question": "Comment est calculé l'historique d'un vendeur ?",
        "expected_source": "docs/procedures/vendeurs_et_delais.md",
    },
    {
        "question": "Quelles données sont envoyées à un LLM externe ?",
        "expected_source": "docs/procedures/confidentialite_donnees.md",
    },
    {
        "question": "Quelles colonnes faut-il fournir dans le CSV ?",
        "expected_source": "docs/procedures/utilisation_api_interface.md",
    },
    {
        "question": "Quelles sont les limites du modèle ?",
        "expected_source": "docs/procedures/limites_et_surveillance.md",
    },
]


REFUSAL_MARKER = "Je ne trouve pas cette information dans les procédures."


def is_refusal(answer: str) -> bool:
    """Repère la réponse de refus exigée lorsqu'aucun extrait ne répond."""
    normalized = answer.strip().lower()
    return normalized.startswith(REFUSAL_MARKER.lower())


def main() -> None:
    assistant = get_default_assistant()
    results = []
    for case in CASES:
        started = time.perf_counter()
        response = assistant.answer(case["question"])
        latency = round(time.perf_counter() - started, 2)
        top_source = response["sources"][0]["source"] if response["sources"] else None
        top1_hit = bool(
            top_source and top_source.endswith(case["expected_source"])
        )
        refused = is_refusal(response["answer"])
        results.append(
            {
                "question": case["question"],
                "expected_source": case["expected_source"],
                "top_source": top_source,
                "top1_hit": top1_hit,
                "answer_refused": refused,
                "retrieval": response["retrieval"],
                "mode": response["mode"],
                "latency_s": latency,
                "answer": response["answer"],
                "sources": [source["source"] for source in response["sources"]],
            }
        )

    hits = sum(item["top1_hit"] for item in results)
    refusals = sum(item["answer_refused"] for item in results)
    non_refusal_hits = sum(
        item["top1_hit"] and not item["answer_refused"] for item in results
    )
    summary = {
        "retrieval_mode": assistant.retrieval_mode,
        "embedding_error": assistant.embedding_error,
        "llm_model": assistant.llm_model,
        "embed_model": assistant.embed_model,
        "n": len(results),
        "top1_hits": hits,
        "top1_accuracy": round(hits / len(results), 4),
        "refusals": refusals,
        "non_refusal_hits": non_refusal_hits,
        "non_refusal_accuracy": round(non_refusal_hits / len(results), 4),
        "results": results,
    }
    path = config.RESULTS_DIR / "rag_eval.json"
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"RAG: sources top-1 {hits}/{len(results)} "
        f"({summary['top1_accuracy']:.0%}) | réponses non-refus "
        f"{non_refusal_hits}/{len(results)} ({summary['non_refusal_accuracy']:.0%}) | "
        f"retrieval={summary['retrieval_mode']} | llm={assistant.llm_model} | "
        f"écrit {path}"
    )
    for item in results:
        print(
            f"- {item['question']} -> {item['top_source']} "
            f"[{item['mode']}, {item['latency_s']}s, hit={item['top1_hit']}, "
            f"refus={item['answer_refused']}]"
        )


if __name__ == "__main__":
    main()
