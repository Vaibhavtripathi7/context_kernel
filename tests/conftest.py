"""Shared fixtures for the ledger tests."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def sh(args: list[str], cwd: Path) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def init_repo(path: Path, *, commit: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    sh(["git", "init", "-q", "-b", "main"], path)
    sh(["git", "config", "user.name", "Test"], path)
    sh(["git", "config", "user.email", "test@example.com"], path)
    sh(["git", "config", "commit.gpgsign", "false"], path)
    if commit:
        (path / "app.py").write_text("def total(xs):\n    return sum(xs)\n")
        sh(["git", "add", "-A"], path)
        sh(["git", "commit", "-q", "-m", "init"], path)
    return path


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "repo")
