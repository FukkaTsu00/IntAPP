"""Server-side UI helpers for calling the prediction API safely."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from app.security import UiSettings


class PredictionClientError(RuntimeError):
    """Safe, user-facing error from the prediction service."""


def load_contract_schema(model_dir: Path | str) -> dict[str, Any]:
    metadata_path = Path(model_dir) / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(
            f"Contract metadata is missing at {metadata_path}. Run the model export first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fixed = metadata.get("fixed_enums")
    if not isinstance(fixed, dict):
        raise RuntimeError("Contract metadata is missing fixed enum values.")
    return metadata


def _format_error(response: httpx.Response) -> str:
    if response.status_code == 401:
        return "Authentication with the prediction service failed."
    if response.status_code == 413:
        return "The order payload is too large."
    if response.status_code == 429:
        return "Rate limit exceeded. Please try again shortly."
    if response.status_code >= 500:
        return "Prediction service is unavailable. Please try again later."
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if response.status_code == 422 and isinstance(detail, list):
        messages = []
        for item in detail[:5]:
            if isinstance(item, dict):
                field = str(item.get("field", "order"))
                message = str(item.get("message", "Invalid value."))
                messages.append(f"{field}: {message}")
        if messages:
            return "Invalid order: " + "; ".join(messages)
        return "The order payload failed validation."
    if isinstance(detail, str) and detail:
        return detail
    return f"Prediction request failed (HTTP {response.status_code})."


def request_prediction(
    payload: dict[str, Any],
    settings: UiSettings,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    url = f"{settings.api_base_url}/api/predictions"
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise PredictionClientError(
            "Prediction service timed out. Please try again."
        ) from exc
    except httpx.RequestError as exc:
        raise PredictionClientError(
            "Could not reach the prediction service. Please try again."
        ) from exc

    if response.status_code != 200:
        raise PredictionClientError(_format_error(response))

    try:
        result = response.json()
    except ValueError as exc:
        raise PredictionClientError(
            "Prediction service returned an invalid response."
        ) from exc
    required = {"late_probability", "predicted_late", "threshold", "model_version"}
    if not isinstance(result, dict) or not required.issubset(result):
        raise PredictionClientError("Prediction service returned an invalid response.")
    return result
