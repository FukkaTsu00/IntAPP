"""Évaluation rapide du bonus RAG sur des questions de référence.

Usage (depuis Projet/Projet7) :
    uv run python scripts/eval_rag.py

Écrit `results/rag_eval.json`. Si Ollama local n'est pas disponible, le script
mesure le repli TF-IDF + réponse extractive sans échouer.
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


def main() -> None:
    assistant = get_default_assistant()
    results = []
    for case in CASES:
        started = time.perf_counter()
        response = assistant.answer(case["question"])
        latency = round(time.perf_counter() - started, 2)
        top_source = response["sources"][0]["source"] if response["sources"] else None
        results.append(
            {
                "question": case["question"],
                "expected_source": case["expected_source"],
                "top_source": top_source,
                "top1_hit": bool(
                    top_source and top_source.endswith(case["expected_source"])
                ),
                "retrieval": response["retrieval"],
                "mode": response["mode"],
                "latency_s": latency,
                "answer": response["answer"],
                "sources": [source["source"] for source in response["sources"]],
            }
        )

    hits = sum(item["top1_hit"] for item in results)
    summary = {
        "retrieval_mode": assistant.retrieval_mode,
        "embedding_error": assistant.embedding_error,
        "llm_model": assistant.llm_model,
        "embed_model": assistant.embed_model,
        "n": len(results),
        "top1_hits": hits,
        "top1_accuracy": round(hits / len(results), 4),
        "results": results,
    }
    path = config.RESULTS_DIR / "rag_eval.json"
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"RAG: {hits}/{len(results)} top-1 ({summary['top1_accuracy']:.0%}) | "
        f"retrieval={summary['retrieval_mode']} | llm={assistant.llm_model} | "
        f"écrit {path}"
    )
    for item in results:
        print(
            f"- {item['question']} -> {item['top_source']} "
            f"[{item['mode']}, {item['latency_s']}s, hit={item['top1_hit']}]"
        )


if __name__ == "__main__":
    main()
