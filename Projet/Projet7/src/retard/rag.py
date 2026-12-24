"""Assistant procédures logistiques (bonus RAG) avec sources.

Le corpus est constitué des fichiers Markdown de `docs/procedures/`.
La recherche combine :

1. des embeddings calculés par un modèle Ollama local (`bge-m3` par défaut),
   avec repli sur TF-IDF si Ollama n'est pas disponible ;
2. une génération par un LLM Ollama local (`qwen2.5:1.5b` par défaut), avec
   repli sur une réponse extractive tirée du meilleur passage.

Aucune requête ne sort de la machine : l'URL Ollama doit pointer sur localhost.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from . import config

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
MAX_EXCERPT_CHARS = 700
MAX_QUESTION_CHARS = 500
HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")

# Stopwords français minimales (sklearn n'embarque que l'anglais).
FRENCH_STOP_WORDS = [
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle",
    "en", "es", "est", "et", "eux", "il", "je", "la", "le", "les", "leur",
    "lui", "ma", "mais", "me", "même", "mes", "moi", "mon", "ne", "nos",
    "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "qui",
    "sa", "se", "ses", "son", "sont", "sur", "ta", "te", "tes", "toi", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "à", "m",
    "n", "s", "t", "y", "été", "étée", "étées", "étés", "étant", "suis",
    "es", "sommes", "êtes", "sont", "comment", "quelles", "quel", "quelle",
    "quels", "faut", "fait", "faire", "peut", "doit", "être", "avoir", "plus",
]


@dataclass(frozen=True)
class Passage:
    """Section de procédure indexée."""

    source: str
    title: str
    text: str
    document: str = ""


def ensure_local_ollama_url(url: str) -> str:
    """Valide que l'URL Ollama est locale (aucune donnée ne doit sortir)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(
            "L'URL Ollama doit être locale (localhost, 127.0.0.1, ::1 ou "
            f"host.docker.internal) ; reçu : {url!r}."
        )
    return url.rstrip("/")


def _source_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def load_procedures(corpus_dir: str | Path = config.PROCEDURES_DIR) -> list[Passage]:
    """Découpe les documents Markdown en passages par titre de section."""
    corpus_dir = Path(corpus_dir)
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"Aucune procédure Markdown trouvée dans {corpus_dir}.")

    passages: list[Passage] = []
    for path in paths:
        source = _source_label(path)
        text = path.read_text(encoding="utf-8")
        document = path.stem.replace("_", " ")
        title: str | None = None
        body: list[str] = []
        before = len(passages)

        def flush() -> None:
            content = "\n".join(body).strip()
            if title and content:
                passages.append(
                    Passage(
                        source=source,
                        title=title,
                        text=content,
                        document=document,
                    )
                )
            body.clear()

        for line in text.splitlines():
            if line.startswith("# ") and not line.startswith("## "):
                flush()
                document = line[2:].strip()
                title = None
                continue
            match = HEADING_PATTERN.match(line)
            if match:
                flush()
                title = match.group(2).strip()
            else:
                body.append(line)
        flush()

        if len(passages) == before:
            content = text.strip()
            if content:
                passages.append(
                    Passage(
                        source=source,
                        title=document,
                        text=content,
                        document=document,
                    )
                )

    if not passages:
        raise ValueError(f"Les documents de {corpus_dir} sont vides.")
    return passages


def _excerpt(text: str, limit: int = MAX_EXCERPT_CHARS) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


class RagAssistant:
    """Recherche documentaire locale et réponse sourcée sur les procédures."""

    def __init__(
        self,
        corpus_dir: str | Path = config.PROCEDURES_DIR,
        *,
        top_k: int = config.RAG_TOP_K,
        embed_model: str | None = None,
        llm_model: str | None = None,
        ollama_url: str | None = None,
        timeout: float = config.RAG_TIMEOUT_SECONDS,
        use_embeddings: bool = True,
        use_llm: bool = True,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k doit être supérieur ou égal à 1.")
        self.corpus_dir = Path(corpus_dir)
        self.top_k = int(top_k)
        self.embed_model = embed_model or os.getenv(
            "RETARD_RAG_EMBED_MODEL", config.RAG_EMBED_MODEL
        )
        self.llm_model = llm_model or os.getenv(
            "RETARD_RAG_LLM_MODEL", config.RAG_LLM_MODEL
        )
        raw_url = ollama_url or os.getenv("RETARD_OLLAMA_URL", config.RAG_OLLAMA_URL)
        self.timeout = float(timeout)
        self.use_llm = bool(use_llm)

        self.passages = load_procedures(self.corpus_dir)
        self._documents = [
            f"{p.document} {p.title} {p.title}\n{p.text}" for p in self.passages
        ]

        # Index TF-IDF (mots + n-grammes de caractères) toujours construit :
        # sert de repli local et de référence.
        self._tfidf = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        stop_words=FRENCH_STOP_WORDS,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self._tfidf_matrix = self._tfidf.fit_transform(self._documents)

        self.ollama_url: str | None = None
        self._embeddings: np.ndarray | None = None
        self.retrieval_mode = "tfidf"
        self.last_retrieval_mode = "tfidf"
        self.embedding_error: str | None = None

        if use_embeddings:
            try:
                self.ollama_url = ensure_local_ollama_url(raw_url)
                vectors = self._ollama_embed(self._documents)
                if vectors.shape[0] != len(self.passages):
                    raise ValueError("Nombre d'embeddings incohérent avec le corpus.")
                self._embeddings = _normalize_rows(vectors)
                self.retrieval_mode = "hybride_ollama_tfidf"
            except Exception as exc:  # repli local sur TF-IDF
                self._embeddings = None
                self.embedding_error = str(exc)
                self.retrieval_mode = "tfidf"

        if self.use_llm and self.ollama_url is None:
            try:
                self.ollama_url = ensure_local_ollama_url(raw_url)
            except Exception:
                # Si les embeddings ont déjà échoué sur une URL distante,
                # la génération est désactivée (privacy).
                self.use_llm = False

    # ------------------------------------------------------------------ Ollama
    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.ollama_url is None:
            raise RuntimeError("URL Ollama non configurée.")
        request = Request(
            f"{self.ollama_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _ollama_embed(self, texts: list[str]) -> np.ndarray:
        body = self._post_json(
            "/api/embed", {"model": self.embed_model, "input": list(texts)}
        )
        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise ValueError("Réponse d'embeddings Ollama invalide.")
        matrix = np.asarray(embeddings, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise ValueError("Dimensions d'embeddings Ollama invalides.")
        return matrix

    def _ollama_generate(self, prompt: str) -> str:
        body = self._post_json(
            "/api/generate",
            {
                "model": self.llm_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 240},
            },
        )
        text = str(body.get("response", "")).strip()
        if not text:
            raise ValueError("Réponse vide du LLM local.")
        return text

    # --------------------------------------------------------------- Recherche
    def _rank(self, question: str, top_k: int | None = None) -> list[tuple[int, float]]:
        question = question.strip()
        if not question:
            raise ValueError("La question est vide.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(
                f"La question dépasse {MAX_QUESTION_CHARS} caractères."
            )
        k = min(int(top_k or self.top_k), len(self.passages))

        tfidf_query = self._tfidf.transform([question])
        tfidf_scores = cosine_similarity(tfidf_query, self._tfidf_matrix).ravel()
        scores: np.ndarray = tfidf_scores
        self.last_retrieval_mode = "tfidf"
        if self._embeddings is not None:
            try:
                query = _normalize_rows(self._ollama_embed([question]))
                embedding_scores = (query @ self._embeddings.T).ravel()
                # Recherche hybride : sémantique (embeddings) + lexicale (TF-IDF).
                scores = 0.5 * embedding_scores + 0.5 * tfidf_scores
                self.last_retrieval_mode = "hybride_ollama_tfidf"
            except Exception:
                scores = tfidf_scores

        order = np.argsort(-scores, kind="mergesort")[:k]
        ranked = [(int(idx), float(scores[idx])) for idx in order]
        if not ranked or ranked[0][1] <= 1e-12:
            return []
        return ranked

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Passages les plus pertinents avec source, titre et extrait."""
        ranked = self._rank(question, top_k=top_k)
        return [
            {
                "source": self.passages[idx].source,
                "title": self.passages[idx].title,
                "excerpt": _excerpt(self.passages[idx].text),
                "score": round(score, 6),
            }
            for idx, score in ranked
        ]

    # --------------------------------------------------------------- Réponse
    def _prompt(self, question: str, ranked: list[tuple[int, float]]) -> str:
        context = "\n\n".join(
            f"[{position}] Source : {self.passages[idx].source} — "
            f"{self.passages[idx].document} / {self.passages[idx].title}\n"
            f"{self.passages[idx].text}"
            for position, (idx, _) in enumerate(ranked, start=1)
        )
        return (
            "Tu es l'assistant des procédures logistiques de l'entrepôt. "
            "Réponds en français, de façon concise, uniquement à partir des "
            "extraits fournis ci-dessous. Cite les sources avec [1], [2], etc. "
            "Si les extraits ne permettent pas de répondre, réponds exactement : "
            "« Je ne trouve pas cette information dans les procédures. » "
            "N'invente aucune information et n'utilise aucune connaissance "
            "extérieure aux extraits.\n\n"
            f"Extraits :\n{context}\n\n"
            f"Question : {question}\n"
            "Réponse :"
        )

    def _extractive_answer(self, idx: int) -> str:
        passage = self.passages[idx]
        return (
            f"D'après « {passage.title} » ({passage.source}) : "
            f"{_excerpt(passage.text)}"
        )

    def answer(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        """Répond à une question et retourne la réponse, les sources et le mode."""
        question = question.strip()
        ranked = self._rank(question, top_k=top_k)
        if not ranked:
            return {
                "answer": "Je ne trouve pas cette information dans les procédures.",
                "sources": [],
                "mode": "aucun",
                "retrieval": self.last_retrieval_mode,
            }

        mode = "extractive"
        answer: str | None = None
        if self.use_llm:
            try:
                answer = self._ollama_generate(self._prompt(question, ranked))
                mode = "ollama_local"
            except Exception:
                answer = None
                mode = "extractive"
        if not answer:
            answer = self._extractive_answer(ranked[0][0])

        sources = [
            {
                "source": self.passages[idx].source,
                "title": self.passages[idx].title,
                "excerpt": _excerpt(self.passages[idx].text),
                "score": round(score, 6),
            }
            for idx, score in ranked
        ]
        return {
            "answer": answer,
            "sources": sources,
            "mode": mode,
            "retrieval": self.last_retrieval_mode,
        }


@lru_cache(maxsize=1)
def get_default_assistant() -> RagAssistant:
    """Assistant partagé (corpus par défaut, Ollama local si disponible)."""
    return RagAssistant()
