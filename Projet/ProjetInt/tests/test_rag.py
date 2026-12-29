import httpx
import pytest

from app.rag import (
    Passage,
    RagError,
    RagSettings,
    Retriever,
    answer_question,
    build_messages,
    chunk_markdown,
    load_knowledge_base,
    load_rag_settings,
)
from app.security import ConfigurationError


def make_retriever():
    return Retriever(
        [
            Passage(
                "report.md",
                "Threshold",
                "The DataCo decision threshold is 0.45, selected on validation.",
            ),
            Passage(
                "report.md",
                "Olist",
                "The legacy pages use the Olist approval LightGBM pipeline.",
            ),
            Passage(
                "README.md",
                "Docker",
                "Run the two services with docker compose locally.",
            ),
        ]
    )


def test_chunk_markdown_splits_on_headings():
    text = "# Title\nIntro\n\n## Section\nBody text\n\n### Sub\nDetail"
    passages = chunk_markdown("report.md", text)
    assert [passage.heading for passage in passages] == [
        "Title",
        "Section",
        "Sub",
    ]
    assert passages[1].text == "Section\nBody text"
    assert passages[2].source == "report.md"


def test_chunk_markdown_splits_long_sections_with_overlap():
    text = "## Long\n" + " ".join(f"word{i}" for i in range(1200))
    passages = chunk_markdown("report.md", text)
    assert len(passages) > 1
    assert passages[1].heading == "Long"
    assert "(continued)" in passages[1].text


def test_retriever_returns_most_relevant_passage():
    results = make_retriever().search("What is the DataCo threshold?", 1)
    assert len(results) == 1
    assert results[0].heading == "Threshold"
    assert "0.45" in results[0].text


def test_retriever_returns_empty_for_empty_query():
    assert make_retriever().search("   ", 3) == []


def test_build_messages_contains_context_and_question():
    passage = Passage("report.md", "Threshold", "Threshold is 0.45.")
    messages = build_messages("Which threshold?", [passage])
    assert messages[0]["role"] == "system"
    assert "ONLY the provided context" in messages[0]["content"]
    assert "Do not use outside knowledge" in messages[0]["content"]
    assert "[report.md - Threshold]" in messages[1]["content"]
    assert "Threshold is 0.45." in messages[1]["content"]
    assert "Which threshold?" in messages[1]["content"]


def test_answer_question_calls_local_ollama_with_retrieved_context():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "The threshold is 0.45."}},
        )

    settings = RagSettings(
        ollama_url="http://ollama.test",
        model="qwen2.5:3b",
        top_k=1,
        timeout_seconds=5.0,
    )
    result = answer_question(
        "What is the DataCo threshold?",
        make_retriever(),
        settings,
        transport=httpx.MockTransport(handler),
    )
    assert captured["url"] == "http://ollama.test/api/chat"
    assert '"model":"qwen2.5:3b"' in captured["payload"]
    assert '"stream":false' in captured["payload"]
    assert "decision threshold is 0.45" in captured["payload"]
    assert result == {
        "answer": "The threshold is 0.45.",
        "sources": [{"source": "report.md", "heading": "Threshold"}],
        "model": "qwen2.5:3b",
    }


def test_answer_question_skips_model_when_nothing_retrieved():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Ollama should not be called without context")

    settings = RagSettings(
        ollama_url="http://ollama.test",
        model="qwen2.5:3b",
        top_k=3,
        timeout_seconds=5.0,
    )
    result = answer_question(
        "zzzzunknownzzzz",
        make_retriever(),
        settings,
        transport=httpx.MockTransport(handler),
    )
    assert result["sources"] == []
    assert "could not find" in result["answer"]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(404, json={"error": "model not found"}), "unavailable"),
        (httpx.Response(200, json={"message": {"content": ""}}), "empty"),
        (httpx.Response(200, json={"unexpected": True}), "empty"),
    ],
)
def test_answer_question_sanitizes_bad_model_responses(response, message):
    settings = RagSettings(
        ollama_url="http://ollama.test",
        model="qwen2.5:3b",
        top_k=1,
        timeout_seconds=5.0,
    )
    handler = httpx.MockTransport(lambda request: response)
    with pytest.raises(RagError, match=message):
        answer_question(
            "What is the DataCo threshold?",
            make_retriever(),
            settings,
            transport=handler,
        )


def test_answer_question_handles_timeout_and_connection_errors():
    settings = RagSettings(
        ollama_url="http://ollama.test",
        model="qwen2.5:3b",
        top_k=1,
        timeout_seconds=5.0,
    )

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(RagError, match="timed out"):
        answer_question(
            "What is the DataCo threshold?",
            make_retriever(),
            settings,
            transport=httpx.MockTransport(timeout_handler),
        )

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(RagError, match="Could not reach"):
        answer_question(
            "What is the DataCo threshold?",
            make_retriever(),
            settings,
            transport=httpx.MockTransport(connect_handler),
        )


def test_load_rag_settings_reads_environment(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("RAG_MODEL", raising=False)
    monkeypatch.delenv("RAG_TOP_K", raising=False)
    monkeypatch.delenv("RAG_TIMEOUT_SECONDS", raising=False)
    defaults = load_rag_settings()
    assert defaults.ollama_url == "http://127.0.0.1:11434"
    assert defaults.model == "qwen2.5:3b"
    assert defaults.top_k == 4
    assert defaults.timeout_seconds == 120.0

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("RAG_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("RAG_TOP_K", "2")
    monkeypatch.setenv("RAG_TIMEOUT_SECONDS", "30")
    configured = load_rag_settings()
    assert configured.ollama_url == "http://127.0.0.1:11434"
    assert configured.model == "qwen2.5:1.5b"
    assert configured.top_k == 2
    assert configured.timeout_seconds == 30.0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OLLAMA_BASE_URL", "ftp://bad"),
        ("RAG_TOP_K", "0"),
        ("RAG_TOP_K", "many"),
        ("RAG_TIMEOUT_SECONDS", "0"),
    ],
)
def test_load_rag_settings_rejects_invalid_values(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError):
        load_rag_settings()


def test_project_knowledge_base_retrieves_report_context():
    retriever = load_knowledge_base()
    results = retriever.search("What is the DataCo decision threshold?", 3)
    assert results
    assert any("0.45" in passage.text for passage in results)
    assert any(passage.source == "report.md" for passage in results)
