"""Schémas Pydantic de l'API (contrat d'une commande)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..contract import MAX_CATEGORY_LENGTH


class OrderIn(BaseModel):
    """Une commande en attente, avec les 11 variables du contrat."""

    model_config = ConfigDict(extra="forbid")

    promised_days: float = Field(ge=0, le=365)
    purchase_weekday: int = Field(ge=0, le=6)
    purchase_month: int = Field(ge=1, le=12)
    distance_km: float = Field(ge=0, le=20_000)
    weight_g: float = Field(ge=0, le=500_000)
    volume_cm3: float = Field(ge=0, le=10_000_000)
    price: float = Field(ge=0, le=1e7)
    freight_value: float = Field(ge=0, le=1e6)
    category: str = Field(min_length=1, max_length=MAX_CATEGORY_LENGTH)
    seller_past_orders: int = Field(ge=0)
    seller_past_late_rate: float = Field(ge=0, le=1)


class BatchOrdersIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orders: list[OrderIn] = Field(min_length=1, max_length=1000)


class PredictionOut(BaseModel):
    probability: float = Field(ge=0, le=1)


class BatchItemOut(BaseModel):
    index: int
    rank: int
    probability: float
    alert: bool


class BatchPredictionOut(BaseModel):
    alerts: int
    results: list[BatchItemOut]


class AssistantQuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=500)


class AssistantSourceOut(BaseModel):
    source: str
    title: str
    excerpt: str
    score: float


class AssistantAnswerOut(BaseModel):
    answer: str
    sources: list[AssistantSourceOut]
    mode: str
    retrieval: str
