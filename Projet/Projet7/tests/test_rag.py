from pathlib import Path

import pytest

from retard.rag import (
    RagAssistant,
    ensure_local_ollama_url,
    load_procedures,
)


def test_ollama_url_must_be_local():
    assert ensure_local_ollama_url("http://localhost:11434/") == (
        "http://localhost:11434"
    )
    assert ensure_local_ollama_url("http://127.0.0.1:11434") == (
        "http://127.0.0.1:11434"
    )
    assert ensure_local_ollama_url("http://host.docker.internal:11434") == (
        "http://host.docker.internal:11434"
    )
    for remote in (
        "http://example.com:11434",
        "https://api.openai.com",
        "http://10.0.0.5:11434",
    ):
        with pytest.raises(ValueError, match="locale"):
            ensure_local_ollama_url(remote)


def test_default_corpus_is_loaded_with_sources():
    passages = load_procedures()
    sources = {passage.source for passage in passages}
    assert "docs/procedures/priorisation_alertes.md" in sources
    assert "docs/procedures/confidentialite_donnees.md" in sources
    assert len(passages) >= 15


def _tiny_corpus(tmp_path: Path) -> Path:
    (tmp_path / "priorisation.md").write_text(
        "# Priorisation\n\n## Règle\n\nClasse les commandes et alerte sur les 10 % "
        "les plus risquées. Le responsable décide ensuite.\n",
        encoding="utf-8",
    )
    (tmp_path / "confidentialite.md").write_text(
        "# Confidentialité\n\n## LLM local\n\nLes questions restent sur la machine, "
        "aucun modèle cloud n'est utilisé.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_tfidf_extractive_answer_without_ollama(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    assistant = RagAssistant(corpus, use_embeddings=False, use_llm=False)

    result = assistant.answer("Comment prioriser les commandes ?")

    assert result["mode"] == "extractive"
    assert result["retrieval"] == "tfidf"
    assert result["sources"][0]["source"] == "priorisation.md"
    assert "10 %" in result["answer"]
    assert 0.0 < result["sources"][0]["score"] <= 1.0


def test_tfidf_retrieval_on_default_corpus_without_ollama():
    assistant = RagAssistant(use_embeddings=False, use_llm=False)
    cases = [
        ("Quelles colonnes faut-il dans le CSV ?", "utilisation_api_interface.md"),
        ("Quelles sont les variables interdites ?", "vendeurs_et_delais.md"),
        (
            "Quelles données sont envoyées à un LLM externe ?",
            "confidentialite_donnees.md",
        ),
        ("Que faire en cas de retard confirmé ?", "gestion_retard_client.md"),
        ("Comment est calculé l'historique vendeur ?", "vendeurs_et_delais.md"),
    ]
    for question, expected_source in cases:
        result = assistant.answer(question)
        assert result["sources"], question
        assert result["sources"][0]["source"].endswith(expected_source), question


def test_llm_local_mode_uses_local_generate(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    assistant = RagAssistant(corpus, use_embeddings=False, use_llm=False)
    assistant.use_llm = True
    captured = {}

    def fake_generate(prompt: str) -> str:
        captured["prompt"] = prompt
        return "Les 10 % les plus risquées sont alertées [1]."

    assistant._ollama_generate = fake_generate
    result = assistant.answer("Comment prioriser les commandes ?")

    assert result["mode"] == "ollama_local"
    assert "10 %" in result["answer"]
    assert "priorisation.md" in captured["prompt"]
    assert "Extraits" in captured["prompt"]


def test_llm_fallback_when_ollama_fails(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    assistant = RagAssistant(corpus, use_embeddings=False, use_llm=False)
    assistant.use_llm = True

    def failing_generate(prompt: str) -> str:
        raise RuntimeError("Ollama indisponible")

    assistant._ollama_generate = failing_generate
    result = assistant.answer("Comment prioriser les commandes ?")

    assert result["mode"] == "extractive"
    assert "10 %" in result["answer"]


def test_remote_ollama_url_is_rejected_and_disables_llm(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    assistant = RagAssistant(
        corpus,
        use_embeddings=True,
        use_llm=True,
        ollama_url="http://example.com:11434",
    )
    assert assistant.retrieval_mode == "tfidf"
    assert assistant.use_llm is False
    assert "locale" in (assistant.embedding_error or "")


def test_hybrid_retrieval_uses_local_embeddings(tmp_path, monkeypatch):
    corpus = _tiny_corpus(tmp_path)

    def fake_embed(self, texts):
        import numpy as np

        return np.asarray(
            [
                [0.0, 1.0] if "LLM local" in text else [1.0, 0.0]
                for text in texts
            ],
            dtype=float,
        )

    monkeypatch.setattr(RagAssistant, "_ollama_embed", fake_embed)
    assistant = RagAssistant(corpus, use_embeddings=True, use_llm=False)

    assert assistant.retrieval_mode == "hybride_ollama_tfidf"
    result = assistant.answer("Comment prioriser les commandes ?")
    assert result["retrieval"] == "hybride_ollama_tfidf"
    assert result["sources"][0]["source"] == "priorisation.md"


def test_eval_rag_counts_refusal_separately():
    from scripts.eval_rag import is_refusal

    assert is_refusal("Je ne trouve pas cette information dans les procédures.")
    assert is_refusal("  je ne trouve pas cette information dans les procédures. ")
    assert not is_refusal("Les 10 % les plus risquées sont alertées.")


def test_empty_question_is_rejected(tmp_path):
    corpus = _tiny_corpus(tmp_path)
    assistant = RagAssistant(corpus, use_embeddings=False, use_llm=False)
    with pytest.raises(ValueError, match="vide"):
        assistant.answer("   ")
