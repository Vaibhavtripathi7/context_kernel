"""`ack exec` writes a ledger row for every command, without ever failing it."""
from __future__ import annotations

import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from context_kernel.core.executor import invokes_ack_reader
from tests.conftest import claude_script, init_repo, run_ack

pytestmark = pytest.mark.integration


def commands(db: Path) -> list[sqlite3.Row]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con.execute("SELECT * FROM commands ORDER BY id").fetchall()


def exec_claude(cmd: str, cwd: Path, db: Path, **kw: object) -> subprocess.CompletedProcess[str]:
    return run_ack(["exec", "--claude", "--db", str(db), claude_script(cmd, cwd)], cwd, **kw)


def test_exec_records_command_row(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    res = exec_claude("python3 -c 'print(1)'", git_repo, db)
    assert res.returncode == 0 and res.stdout == "1\n"
    (row,) = commands(db)
    assert row["command_text"] == "python3 -c 'print(1)'"
    assert row["kind"] == "other"
    assert row["status"] == "done" and row["exit_code"] == 0
    assert row["repo_root"] == str(git_repo.resolve())
    assert row["branch_at_start"] == "main"
    assert row["session_id"] == "sess-1"
    assert row["row_hash"] and row["ack_pid"]


def test_exec_records_pytest_outcome_through_tail(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "test_cart.py").write_text(
        "def test_ok():\n    pass\n\ndef test_bad():\n    assert 1 == 2\n")
    db = tmp_path / "k.db"
    cmd = f"{sys.executable} -m pytest -q -p no:cacheprovider 2>&1 | tail -3"
    res = exec_claude(cmd, git_repo, db)
    assert res.returncode == 0  # tail's exit code, unchanged
    assert "1 failed, 1 passed" in res.stdout
    (row,) = commands(db)
    assert row["kind"] == "test"
    assert row["outcome"] == "fail" and row["outcome_source"] == "summary"
    assert (row["tests_passed"], row["tests_failed"]) == (1, 1)
    assert row["signature"].endswith("-m pytest")  # -p no:* is dropped


def test_exec_redacts_at_write(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    token = "ghp_" + "Z" * 30
    exec_claude(f"GITHUB_TOKEN={token} true", git_repo, db)
    (row,) = commands(db)
    assert token not in row["command_text"] and "[redacted]" in row["command_text"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_exec_runs_when_ledger_fails(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    exec_claude("true", git_repo, db)
    db.chmod(stat.S_IRUSR)
    try:
        res = exec_claude("echo still here; exit 3", git_repo, db)
    finally:
        db.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert res.returncode == 3
    assert res.stdout == "still here\n"


def test_exec_runs_when_commands_table_is_broken(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    exec_claude("true", git_repo, db)
    con = sqlite3.connect(db)
    con.execute("DROP TABLE commands")
    con.commit()
    con.close()
    res = exec_claude("echo fine; exit 5", git_repo, db)
    assert res.returncode == 5 and res.stdout == "fine\n"


def test_leading_cd_resolves_repo(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "work" / "repo")
    db = tmp_path / "k.db"
    exec_claude("cd repo && git status --short", tmp_path / "work", db)
    (row,) = commands(db)
    assert row["repo_root"] == str(repo.resolve())


def test_worktree_session_reused(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_SESSION_ID"}
    from tests.conftest import ACK

    for _ in range(2):
        subprocess.run([*ACK, "exec", "--db", str(db), "--", "true"], cwd=git_repo, env=env,
                       check=True, timeout=60)
    first, second = commands(db)
    assert first["session_id"] == second["session_id"]


def test_ack_session_env_is_used(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    run_ack(["exec", "--db", str(db), "--", "true"], git_repo,
            env={"CLAUDE_CODE_SESSION_ID": "", "ACK_SESSION": "mine"})
    (row,) = commands(db)
    assert row["session_id"] == "mine"


def test_ack_log_is_not_pruned() -> None:
    for sub in ("log", "restore --last-green", "receipt", "gc"):
        assert invokes_ack_reader(f"x && eval 'ack {sub}' < /dev/null")
