from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from context_kernel.ledger.logview import is_lost, render_log
from context_kernel.ledger.store import CommandRow
from tests.conftest import claude_script, run_ack

T0 = time.mktime((2026, 12, 6, 14, 2, 0, 0, 0, -1))


def row(i: int, cmd: str, kind: str, **kw: object) -> CommandRow:
    base: dict[str, object] = dict(  # noqa: C408
        id=i, session_id="s", seq=i, started_at=T0 + 60 * i, ended_at=T0 + 60 * i + 2.3,
        cwd="/r", repo_root="/r", repo_id="rid", head_at_start=None, branch_at_start="main",
        command_text=cmd, kind=kind, signature="pytest -x" if kind == "test" else None,
        status="done", exit_code=0, outcome=None, tests_passed=None, tests_failed=None,
        outcome_source=None, pre_tree=None, post_tree=None, snapshot_note=None,
        files_changed=None, ack_pid=os.getpid(), ack_pid_start=None, chain_pos=i,
        prev_hash=None, row_hash=None,
    )
    base.update(kw)
    return CommandRow(**base)  # type: ignore[arg-type]


def test_render_collapses_reads() -> None:
    rows = [row(1, "ls", "read"), row(2, "cat a.py", "read"), row(3, "rg x", "read"),
            row(4, "make", "build")]
    out = render_log(rows, header="h")
    assert "+ 3 reads" in out
    assert "cat a.py" not in out
    assert "make" in out


def test_render_marks_last_green_and_regression() -> None:
    rows = [
        row(1, "pytest -x", "test", outcome="fail", tests_passed=38, tests_failed=2,
            exit_code=1),
        row(2, "sed -i s/a/b/ cart.py", "write", files_changed=3),
        row(3, "pytest -x", "test", outcome="pass", tests_passed=40, tests_failed=0),
        row(4, "pytest -x", "test", outcome="fail", tests_passed=33, tests_failed=7,
            exit_code=1),
    ]
    lines = render_log(rows, header="h", handles={4: 1151}).splitlines()
    assert "fail 2/40" in lines[1] and "regression" not in lines[1]
    assert "write 3 files" in lines[2]
    assert "pass 40/40" in lines[3] and "last green" in lines[3]
    assert "fail 7/40" in lines[4] and "regression" in lines[4] and "#1151" in lines[4]
    assert "2.3s" in lines[1]


def test_render_shows_lost() -> None:
    dead = subprocess.Popen(["true"])  # noqa: S607
    dead.wait()
    lost = row(1, "pytest", "test", status="running", ended_at=None, exit_code=None,
               ack_pid=dead.pid)
    assert is_lost(lost)
    assert "lost" in render_log([lost], header="h")
    assert not is_lost(row(2, "pytest", "test", status="running", ack_pid=os.getpid()))


def test_render_sanitizes_escape_sequences() -> None:
    out = render_log([row(1, "echo \x1b[?1000h hi", "other")], header="h")
    assert "\x1b" not in out


@pytest.mark.integration
def test_log_cli_json_and_text(git_repo: Path, tmp_path: Path) -> None:
    db = str(tmp_path / "k.db")
    for cmd in ("git status", "python3 -c 'print(2)'"):
        run_ack(["exec", "--claude", "--db", db, claude_script(cmd, git_repo)], git_repo)
    res = run_ack(["log", "--db", db, "--json"], git_repo)
    data = json.loads(res.stdout)
    assert [r["command_text"] for r in data] == ["git status", "python3 -c 'print(2)'"]
    text = run_ack(["log", "--db", db], git_repo).stdout
    assert "session sess-1" in text and "python3 -c" in text
    failed = run_ack(["log", "--db", db, "--failed", "--json"], git_repo)
    assert json.loads(failed.stdout) == []


def test_render_shortens_absolute_program_path() -> None:
    out = render_log([row(1, "/home/x/.venv/bin/python -m pytest -q", "other")], header="h")
    assert "python -m pytest -q" in out and "/home/x" not in out


@pytest.mark.integration
def test_cli_log_header_says_one_command(git_repo: Path, tmp_path: Path) -> None:
    db = str(tmp_path / "k.db")
    run_ack(["exec", "--session", "s", "--db", db, "--", "true"], git_repo)
    out = run_ack(["log", "--session", "s", "--db", db], git_repo).stdout
    assert "· 1 command\n" in out, out
