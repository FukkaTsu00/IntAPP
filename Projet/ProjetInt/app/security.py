"""Environment configuration, API auth, rate limits, and UI login helpers."""

from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import bcrypt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_API_KEY_LENGTH = 32
BCRYPT_HASH_PATTERN = re.compile(r"^\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}$")


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration is missing or invalid."""


@dataclass(frozen=True)
class ApiSettings:
    api_key: str
    model_dir: Path
    max_request_bytes: int = 16_384
    rate_limit_per_minute: int = 30


@dataclass(frozen=True)
class UiSettings:
    api_base_url: str
    api_key: str
    username: str
    password_hash: str
    model_dir: Path


def _resolve_model_dir() -> Path:
    raw = os.environ.get("MODEL_DIR", "models/dataco").strip() or "models/dataco"
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigurationError(f"{name} is required.")
    return value


def _api_key_from_env() -> str:
    api_key = _required_env("CONTRACT_API_KEY")
    if len(api_key) < MIN_API_KEY_LENGTH:
        raise ConfigurationError(
            f"CONTRACT_API_KEY must be at least {MIN_API_KEY_LENGTH} characters."
        )
    return api_key


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer.")
    return value


def load_api_settings() -> ApiSettings:
    return ApiSettings(
        api_key=_api_key_from_env(),
        model_dir=_resolve_model_dir(),
        max_request_bytes=_positive_int_env("MAX_REQUEST_BYTES", 16_384),
        rate_limit_per_minute=_positive_int_env("RATE_LIMIT_PER_MINUTE", 30),
    )


def load_ui_settings() -> UiSettings:
    api_base_url = _required_env("API_BASE_URL").rstrip("/")
    if not api_base_url.startswith(("http://", "https://")):
        raise ConfigurationError("API_BASE_URL must start with http:// or https://.")
    password_hash = _required_env("UI_PASSWORD_HASH")
    if not BCRYPT_HASH_PATTERN.fullmatch(password_hash):
        raise ConfigurationError(
            "UI_PASSWORD_HASH must be a bcrypt hash generated with bcrypt.hashpw."
        )
    return UiSettings(
        api_base_url=api_base_url,
        api_key=_api_key_from_env(),
        username=_required_env("UI_USERNAME"),
        password_hash=password_hash,
        model_dir=_resolve_model_dir(),
    )


def hash_password(password: str, rounds: int = 12) -> str:
    if not password:
        raise ValueError("Password must not be empty.")
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=rounds))
    return hashed.decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, TypeError, UnicodeError):
        return False


def verify_credentials(settings: UiSettings, username: str, password: str) -> bool:
    username_ok = secrets.compare_digest(username, settings.username)
    password_ok = verify_password(password, settings.password_hash)
    return bool(username_ok and password_ok)


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window limiter."""

    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive.")
        self._limit = limit
        self._window_seconds = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        now = self._clock()
        with self._lock:
            events = self._events.setdefault(key, deque())
            cutoff = now - self._window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self._limit:
                retry_after = max(0.0, self._window_seconds - (now - events[0]))
                return False, retry_after
            events.append(now)
            return True, 0.0


class LoginThrottle:
    """Lock login attempts after repeated failures."""

    def __init__(
        self,
        max_failures: int = 5,
        lockout_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_failures <= 0 or lockout_seconds <= 0:
            raise ValueError("max_failures and lockout_seconds must be positive.")
        self._max_failures = max_failures
        self._lockout_seconds = lockout_seconds
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def _status_unlocked(self, key: str, now: float) -> tuple[bool, float]:
        locked_until = self._locked_until.get(key)
        if locked_until is None:
            return False, 0.0
        if now >= locked_until:
            self._locked_until.pop(key, None)
            self._failures.pop(key, None)
            return False, 0.0
        return True, locked_until - now

    def status(self, key: str) -> tuple[bool, float]:
        with self._lock:
            return self._status_unlocked(key, self._clock())

    def record_failure(self, key: str) -> tuple[bool, float]:
        with self._lock:
            now = self._clock()
            locked, remaining = self._status_unlocked(key, now)
            if locked:
                return True, remaining
            failures = self._failures.get(key, 0) + 1
            if failures >= self._max_failures:
                self._failures.pop(key, None)
                self._locked_until[key] = now + self._lockout_seconds
                return True, self._lockout_seconds
            self._failures[key] = failures
            return False, 0.0

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)
