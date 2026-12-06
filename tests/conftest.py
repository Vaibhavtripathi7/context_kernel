"""Shared fixtures for the ledger tests."""
from __future__ import annotations

import os
import shlex
import sqlite3
import subprocess
import sys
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


ACK = [sys.executable, "-c", "from context_kernel.cli import main; main()"]


def claude_script(cmd: str, tmp: Path) -> str:
    """A script shaped like the one Claude Code hands its shell prefix."""
    return (
        f"source {tmp}/snapshot-bash-1.sh 2>/dev/null || true && "
        f"eval {shlex.quote(cmd)} < /dev/null && pwd -P >| {tmp}/cwd"
    )


def run_ack(args: list[str], tmp: Path, **kw: object) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "CLAUDE_CODE_SESSION_ID": "sess-1", **kw.pop("env", {})}  # type: ignore[dict-item]
    return subprocess.run(
        [*ACK, *args], capture_output=True, text=True, cwd=tmp, env=env, timeout=60, **kw
    )  # type: ignore[call-overload]


def rows(db: Path) -> list[sqlite3.Row]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con.execute("SELECT * FROM log_entries ORDER BY id").fetchall()
