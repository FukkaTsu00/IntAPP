"""Interface Streamlit : classement des commandes et assistant procédures."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from retard import config
from retard.contract import (
    BOUNDS,
    FEATURE_COLUMNS,
    INTEGER_COLUMNS,
    NUMERIC_COLUMNS,
    normalize_category_value,
)
from retard.predict import Predictor


def _default_orders_path() -> Path:
    if config.SAMPLE_ORDERS_PATH.exists():
        return config.SAMPLE_ORDERS_PATH
    return config.EXAMPLE_ORDERS_PATH


def load_orders(
    path: str | Path | None = None,
) -> list[dict[str, Any]]:
    source = Path(path) if path is not None else _default_orders_path()
    with open(source, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Le fichier de commandes doit contenir une liste JSON.")
    return data


def parse_orders_csv(source: Any) -> list[dict[str, Any]]:
    """Lit un CSV (fichier, chemin ou texte) et retourne des commandes valides.

    Accepte les séparateurs `,` et `;`, ignore les colonnes en trop (ex.
    `order_id`) et les lignes vides, mais exige les 11 colonnes du contrat.
    """
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8-sig")
    elif isinstance(source, str):
        candidate = Path(source)
        try:
            is_file = source.strip() and "\n" not in source and candidate.exists()
        except OSError:
            is_file = False
        text = (
            candidate.read_text(encoding="utf-8-sig") if is_file else source
        )
    elif hasattr(source, "read"):
        raw = source.read()
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else str(raw)
    else:
        raise TypeError("Source CSV non supportée.")

    if not text.strip():
        raise ValueError("Le CSV est vide.")

    header_line = next(line for line in text.splitlines() if line.strip())
    separator = ";" if header_line.count(";") > header_line.count(",") else ","
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator)
    except Exception as exc:
        raise ValueError(f"CSV illisible : {exc}") from exc

    frame.columns = [str(col).strip().lower() for col in frame.columns]
    missing = [col for col in FEATURE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(
            "Colonnes manquantes dans le CSV : " + ", ".join(missing)
        )
    frame = frame.dropna(how="all")
    if frame.empty:
        raise ValueError("Le CSV ne contient aucune commande.")

    orders: list[dict[str, Any]] = []
    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        order: dict[str, Any] = {}
        for col in NUMERIC_COLUMNS:
            raw_value = row[col]
            value = pd.to_numeric(raw_value, errors="coerce")
            if pd.isna(value):
                raise ValueError(
                    f"Ligne {row_number} : valeur numérique invalide pour "
                    f"'{col}' ({raw_value!r})."
                )
            value = float(value)
            low, high = BOUNDS[col]
            if value < low or (high is not None and value > high):
                raise ValueError(
                    f"Ligne {row_number} : '{col}' hors bornes ({value})."
                )
            if col in INTEGER_COLUMNS:
                if not value.is_integer():
                    raise ValueError(
                        f"Ligne {row_number} : '{col}' doit être un entier."
                    )
                order[col] = int(value)
            else:
                order[col] = value

        order["category"] = normalize_category_value(row["category"])
        orders.append(order)
    return orders


def orders_to_csv(orders: list[dict[str, Any]]) -> str:
    """Exporte des commandes du contrat au format CSV (modèle pour l'upload)."""
    frame = pd.DataFrame(orders, columns=FEATURE_COLUMNS)
    return frame.to_csv(index=False)


def score_orders(
    predictor: Any, orders: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Classe les commandes par risque croissant et prépare les lignes d'affichage."""
    if not orders:
        return []
    ranked = predictor.predict_batch(orders)
    rows: list[dict[str, Any]] = []
    for item in ranked:
        order = orders[item["index"]]
        row: dict[str, Any] = {
            "rang": int(item["rank"]),
            "probabilite": round(float(item["probability"]), 4),
            "alerte": "OUI" if item["alert"] else "non",
            "index": int(item["index"]),
        }
        row.update(order)
        rows.append(row)
    return rows


def _parse_json_orders(text: str) -> list[dict[str, Any]]:
    orders = json.loads(text)
    if not isinstance(orders, list):
        raise ValueError("Le JSON doit être une liste de commandes.")
    return orders


def _render_prediction_tab(st: Any) -> None:
    st.caption(
        "Classe les commandes en attente par probabilité de retard ; "
        "les 10 % les plus risquées sont signalées."
    )

    @st.cache_resource
    def get_predictor() -> Predictor:
        return Predictor.load()

    try:
        predictor = get_predictor()
    except Exception as exc:
        st.error(
            f"Modèle indisponible : {exc}. "
            "Le côté modèle doit fournir `models/model.joblib`."
        )
        return

    default_path = _default_orders_path()
    if "orders_text" not in st.session_state:
        st.session_state.orders_text = (
            default_path.read_text(encoding="utf-8")
            if default_path.exists()
            else "[]"
        )
    if "prediction_rows" not in st.session_state:
        st.session_state.prediction_rows = []

    sample_orders = load_orders(default_path) if default_path.exists() else []
    tab_csv, tab_json = st.tabs(["Fichier CSV", "JSON (avancé)"])

    with tab_csv:
        uploaded = st.file_uploader(
            "Déposez un CSV de commandes en attente",
            type=["csv"],
            help=(
                "Une ligne par commande, avec les 11 colonnes du contrat. "
                "Séparateur virgule ou point-virgule accepté."
            ),
        )
        st.download_button(
            "Télécharger un modèle CSV (commandes d'exemple)",
            data=orders_to_csv(sample_orders),
            file_name="commandes_exemple.csv",
            mime="text/csv",
        )
        st.caption("Colonnes attendues : " + ", ".join(FEATURE_COLUMNS))

    with tab_json:
        orders_text = st.text_area(
            "Commandes en attente (JSON)",
            value=st.session_state.orders_text,
            height=240,
        )

    if st.button("Prédire et classer", type="primary", key="predict_orders"):
        try:
            if uploaded is not None:
                orders = parse_orders_csv(
                    uploaded.getvalue().decode("utf-8-sig")
                )
            else:
                orders = _parse_json_orders(orders_text)
            st.session_state.orders_text = orders_text
            st.session_state.prediction_rows = score_orders(predictor, orders)
        except Exception as exc:
            st.error(f"Impossible de traiter les commandes : {exc}")

    rows = st.session_state.prediction_rows
    if rows:
        alerts = sum(1 for row in rows if row["alerte"] == "OUI")
        col1, col2, col3 = st.columns(3)
        col1.metric("Commandes", len(rows))
        col2.metric("Alertes (top 10 %)", alerts)
        col3.metric(
            "Probabilité max",
            f"{max(row['probabilite'] for row in rows):.3f}",
        )
        frame = pd.DataFrame(rows)
        st.subheader(
            "Commandes classées par risque (les plus risquées d'abord)"
        )
        st.dataframe(frame, width="stretch", hide_index=True)
        st.download_button(
            "Télécharger les résultats (CSV)",
            data=frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="predictions_retard.csv",
            mime="text/csv",
        )
        st.subheader("Alertes à traiter en priorité")
        st.dataframe(
            frame[frame["alerte"] == "OUI"],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info(
            "Chargez un CSV ou collez un JSON, puis cliquez sur "
            "« Prédire et classer »."
        )


def _render_assistant_tab(st: Any) -> None:
    st.caption(
        "Assistant sur les procédures logistiques (bonus RAG) : recherche "
        "dans les documents locaux et réponse sourcée. Le LLM est local "
        "(Ollama) ; aucune donnée ne quitte la machine."
    )

    @st.cache_resource
    def get_assistant() -> Any:
        from retard.rag import get_default_assistant

        return get_default_assistant()

    try:
        assistant = get_assistant()
    except Exception as exc:
        st.error(f"Assistant indisponible : {exc}")
        return

    examples = [
        "Comment prioriser les commandes à risque ?",
        "Que faire quand une commande est signalée à risque ?",
        "Quelles données sont envoyées à un LLM externe ?",
        "Quelles colonnes faut-il dans le CSV ?",
    ]
    st.caption("Exemples de questions : " + " · ".join(examples))
    question = st.text_area(
        "Votre question sur les procédures",
        height=100,
        placeholder=examples[0],
        key="assistant_question",
    )
    if st.button("Demander à l'assistant", key="ask_assistant"):
        if not question.strip():
            st.warning("Saisissez une question.")
        else:
            with st.spinner("Recherche dans les procédures..."):
                try:
                    st.session_state.assistant_result = assistant.answer(
                        question
                    )
                except Exception as exc:
                    st.error(f"Impossible de répondre : {exc}")

    result = st.session_state.get("assistant_result")
    if not result:
        st.info(
            "Posez une question sur les procédures logistiques pour obtenir "
            "une réponse et ses sources."
        )
        return

    st.markdown(result["answer"])
    mode_labels = {
        "ollama_local": "LLM local (Ollama)",
        "extractive": "réponse extractive (repli local)",
        "aucun": "aucun passage trouvé",
    }
    retrieval_labels = {
        "hybride_ollama_tfidf": "hybride (embeddings Ollama + TF-IDF)",
        "tfidf": "TF-IDF local",
    }
    st.caption(
        f"Mode : {mode_labels.get(result.get('mode'), result.get('mode'))} · "
        f"Recherche : {retrieval_labels.get(result.get('retrieval'), result.get('retrieval', 'tfidf'))}"
    )
    sources = result.get("sources", [])
    if sources:
        st.subheader("Sources")
        for position, source in enumerate(sources, start=1):
            with st.expander(
                f"[{position}] {source['source']} — {source['title']}"
            ):
                st.write(source["excerpt"])
                st.caption(
                    f"Score de similarité : {float(source['score']):.3f}"
                )


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Retard livraison - Projet 7",
        layout="wide",
    )
    st.title("Prédiction de retard de livraison")

    tab_prediction, tab_assistant = st.tabs(
        ["Prédiction des commandes", "Assistant procédures (RAG)"]
    )
    with tab_prediction:
        _render_prediction_tab(st)
    with tab_assistant:
        _render_assistant_tab(st)


if __name__ == "__main__":
    main()
