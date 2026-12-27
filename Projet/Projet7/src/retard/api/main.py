"""Application FastAPI : /health public, /v1/predict et /v1/predict/batch protégés."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status

from .. import config
from ..predict import Predictor
from .schemas import (
    AssistantAnswerOut,
    AssistantQuestionIn,
    BatchItemOut,
    BatchOrdersIn,
    BatchPredictionOut,
    OrderIn,
    PredictionOut,
)
from .security import get_expected_api_key, make_api_key_dependency


def create_app(
    predictor: Any | None = None,
    api_key: str | None = None,
    model_path: str | Path | None = None,
    load_model: bool = True,
    assistant: Any | None = None,
    load_assistant: bool = True,
) -> FastAPI:
    """Construit l'application ; injectable avec de faux composants pour les tests.

    Sans `api_key` explicite, `RETARD_API_KEY` doit être définie : l'application
    refuse de démarrer plutôt que d'accepter une clé de développement connue.
    """
    expected_key = api_key if api_key is not None else get_expected_api_key()
    state: dict[str, Any] = {"predictor": predictor, "assistant": assistant}

    if state["predictor"] is None and load_model:
        path = Path(model_path) if model_path is not None else config.MODEL_PATH
        if path.exists():
            try:
                state["predictor"] = Predictor.load(path)
            except Exception:
                state["predictor"] = None

    verify_api_key = make_api_key_dependency(expected_key)
    app = FastAPI(
        title="Retard livraison API",
        version="0.1.0",
        description=(
            "Prédiction de la probabilité de retard de livraison "
            "(Projet 7 - Olist)."
        ),
    )
    app.state.predictor = state["predictor"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        current = state["predictor"]
        return {
            "status": "ok",
            "model_loaded": current is not None,
            "model_name": getattr(current, "model_name", None),
        }

    def get_predictor() -> Any:
        current = state["predictor"]
        if current is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Modèle indisponible : le côté modèle doit fournir "
                    "models/model.joblib."
                ),
            )
        return current

    def get_assistant() -> Any:
        current = state["assistant"]
        if current is None and load_assistant:
            try:
                from ..rag import get_default_assistant

                current = get_default_assistant()
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Assistant indisponible : {exc}",
                ) from exc
            state["assistant"] = current
        if current is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Assistant procédures indisponible.",
            )
        return current

    @app.post("/v1/predict", response_model=PredictionOut)
    def predict(
        order: OrderIn, _: None = Depends(verify_api_key)
    ) -> PredictionOut:
        current = get_predictor()
        probability = float(current.predict(order.model_dump()))
        return PredictionOut(probability=probability)

    @app.post("/v1/predict/batch", response_model=BatchPredictionOut)
    def predict_batch(
        payload: BatchOrdersIn, _: None = Depends(verify_api_key)
    ) -> BatchPredictionOut:
        current = get_predictor()
        ranked = current.predict_batch(
            [order.model_dump() for order in payload.orders]
        )
        alerts = sum(1 for item in ranked if item["alert"])
        return BatchPredictionOut(
            alerts=alerts,
            results=[BatchItemOut(**item) for item in ranked],
        )

    @app.post("/v1/assistant", response_model=AssistantAnswerOut)
    def assistant_answer(
        payload: AssistantQuestionIn, _: None = Depends(verify_api_key)
    ) -> AssistantAnswerOut:
        current = get_assistant()
        try:
            result = current.answer(payload.question)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Assistant indisponible : {exc}",
            ) from exc
        return AssistantAnswerOut(**result)

    return app
