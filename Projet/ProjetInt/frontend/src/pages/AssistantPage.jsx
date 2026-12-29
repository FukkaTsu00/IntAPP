import { useState } from "react";

import { apiRequest, ApiError } from "../api";
import PageHeader from "../components/PageHeader";

const SUGGESTIONS = [
  "What is the selected DataCo model and its validation ROC AUC?",
  "What decision threshold is used and why?",
  "Which datasets and models are used in this app?",
];

export default function AssistantPage() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [error, setError] = useState(null);
  const [asking, setAsking] = useState(false);

  async function ask(rawQuestion) {
    const text = String(rawQuestion ?? "").trim();
    if (!text || asking) return;
    setQuestion("");
    setError(null);
    setMessages((previous) => [...previous, { role: "user", text }]);
    setAsking(true);
    try {
      const data = await apiRequest("/ui/api/assistant", {
        method: "POST",
        body: { question: text },
      });
      if (typeof data.answer !== "string" || !data.answer.trim()) {
        throw new Error("The assistant returned an empty answer.");
      }
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          text: data.answer,
          sources: Array.isArray(data.sources) ? data.sources : [],
          model: data.model || "",
        },
      ]);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "The assistant could not answer that question.",
      );
    } finally {
      setAsking(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    ask(question);
  }

  return (
    <>
      <PageHeader
        eyebrow="Local RAG"
        title="Project assistant"
        description="Ask questions about the project report and documentation. Answers use retrieved passages and the local qwen2.5:3b model; it does not browse or use tools."
      />

      <section className="card assistant-card">
        <div className="assistant-messages" aria-live="polite">
          {messages.length === 0 && !asking && (
            <div className="assistant-empty">
              <p className="muted">
                Try one of these questions to get started:
              </p>
              <div className="assistant-suggestions">
                {SUGGESTIONS.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    className="assistant-suggestion"
                    onClick={() => ask(suggestion)}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message, index) =>
            message.role === "user" ? (
              <div
                key={`${message.role}-${index}`}
                className="assistant-message assistant-user"
              >
                <span className="assistant-role">You</span>
                <p>{message.text}</p>
              </div>
            ) : (
              <div
                key={`${message.role}-${index}`}
                className="assistant-message assistant-bot"
              >
                <span className="assistant-role">Assistant</span>
                <p>{message.text}</p>
                {message.sources.length > 0 && (
                  <div className="assistant-citations">
                    <span className="assistant-role">Sources</span>
                    <ul>
                      {message.sources.map((source, sourceIndex) => (
                        <li key={`${source.source}-${source.heading}-${sourceIndex}`}>
                          {source.source} &middot; {source.heading}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {message.model && (
                  <p className="assistant-model">Local model: {message.model}</p>
                )}
              </div>
            ),
          )}

          {asking && (
            <div className="assistant-message assistant-bot">
              <span className="assistant-role">Assistant</span>
              <p className="assistant-thinking">
                <span className="spinner" aria-hidden="true" />
                Thinking locally...
              </p>
            </div>
          )}
        </div>

        {error && (
          <p className="alert alert-error" role="alert">
            {error}
          </p>
        )}

        <form className="assistant-form" onSubmit={handleSubmit}>
          <label className="field">
            <span className="field-label">Question</span>
            <textarea
              rows={3}
              maxLength={1000}
              placeholder="Ask about the project report, models, metrics, or setup..."
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              disabled={asking}
            />
          </label>
          <div className="assistant-actions">
            <span className="muted">
              Context: report.md, README.md, frontend/README.md.
            </span>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={asking || !question.trim()}
            >
              {asking ? "Thinking..." : "Ask"}
            </button>
          </div>
        </form>
      </section>
    </>
  );
}
