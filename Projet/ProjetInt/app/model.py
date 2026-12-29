"""DataCo model boundary for item-level late-delivery probabilities."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.contract import ModelArtifact, load_model_artifact

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "dataco"
IS_PLACEHOLDER = False


def model_dir() -> Path:
    raw = os.environ.get("MODEL_DIR", "models/dataco").strip() or "models/dataco"
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=2)
def _load_artifact(path: str) -> ModelArtifact:
    return load_model_artifact(path)


def get_artifact() -> ModelArtifact:
    return _load_artifact(str(model_dir()))


def predict_item_probabilities(df: pd.DataFrame) -> pd.Series:
    """Return one DataCo item probability in [0, 1] per input row."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        return pd.Series([], index=df.index, dtype="float64", name="risk_score")

    artifact = get_artifact()
    missing = [column for column in artifact.features if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing model features: " + ", ".join(missing)
        )

    model_frame = df.loc[:, artifact.features]
    probabilities = np.asarray(
        artifact.pipeline.predict_proba(model_frame)[:, 1], dtype=float
    )
    if probabilities.shape != (len(df),):
        raise ValueError("Model returned an unexpected number of probabilities.")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Model returned invalid probabilities.")
    return pd.Series(
        probabilities, index=df.index, dtype="float64", name="risk_score"
    )
