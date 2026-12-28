"""MLflow tags for the Git commit and DVC data tag."""

from __future__ import annotations

import subprocess
from pathlib import Path

import mlflow


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def current_version(root: Path) -> tuple[str, str]:
    commit = _git(root, "rev-parse", "HEAD") or "unknown"
    data_tag = _git(root, "describe", "--tags", "--match", "data-*", "--abbrev=0")
    return commit, data_tag or "untagged"


def log_version_tags(root: Path) -> None:
    commit, data_tag = current_version(root)
    mlflow.set_tags({"git_commit": commit, "data_tag": data_tag})
