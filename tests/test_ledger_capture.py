"""`ack exec` writes a ledger row for every command, without ever failing it."""
from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from context_kernel.core.executor import invokes_ack_reader
from context_kernel.ledger import gitutil
from context_kernel.ledger import snapshot as snapmod
from context_kernel.ledger.capture import CommandCapture
from context_kernel.ledger.snapshot import SIZE_LIMIT, Shadow, SnapResult
from context_kernel.ledger.store import CommandRow
from context_kernel.memory.storage import StorageEngine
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
    assert row["signature"] == "pytest"  # runner and -p no:* are dropped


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


# ── snapshots in the capture path (task 9) ─────────────────────────────────

def _capture(repo: Path, tmp_path: Path, cmd: str, session: str = "s") -> CommandCapture:
    storage = StorageEngine(db_path=tmp_path / "unit.db")
    storage.open()
    cap = CommandCapture.start(storage=storage, explicit_session=session, env={}, cwd=repo,
                               command_text=cmd, data_dir=tmp_path / "data", agent="claude")
    assert cap is not None
    return cap


def _row(cap: CommandCapture) -> CommandRow:
    row = cap.store.get(cap.row_id)
    assert row is not None
    return row


def test_test_command_has_pre_tree_only(git_repo: Path, tmp_path: Path) -> None:
    cap = _capture(git_repo, tmp_path, "pytest -q")
    cap.finish(0, b"== 1 passed in 0.1s ==")
    row = _row(cap)
    assert row.pre_tree and row.post_tree is None and row.outcome == "pass"


def test_write_command_counts_files_changed(git_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "k.db"
    # Claude writes its cwd file outside the repo; keep it there.
    run_ack(["exec", "--claude", "--db", str(db),
             claude_script("sed -i s/sum/len/ app.py", tmp_path)], git_repo)
    (row,) = commands(db)
    assert row["kind"] == "write"
    assert row["files_changed"] == 1
    assert row["pre_tree"] and row["post_tree"] and row["pre_tree"] != row["post_tree"]


def test_read_command_makes_no_git_call(git_repo: Path, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("git was called for a read command")
    monkeypatch.setattr(gitutil, "git", forbidden)
    monkeypatch.setattr(snapmod, "git", forbidden)
    cap = _capture(git_repo, tmp_path, "ls -la")
    assert cap.finish(0, b"") == b""
    row = _row(cap)
    assert row.kind == "read" and row.repo_root == str(git_repo.resolve())


def test_breaker_trips_after_two_timeouts(git_repo: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Shadow, "snapshot",
                        lambda *_a, **_k: SnapResult(None, "timeout", ()))
    outputs, rows = [], []
    for _ in range(3):
        cap = _capture(git_repo, tmp_path, "rm -f nothing")
        outputs.append(cap.finish(0, b""))
        rows.append(_row(cap))
    assert [r.snapshot_note for r in rows] == ["timeout", "timeout", "disabled"]
    assert outputs[0] == b"" and outputs[2] == b""
    assert b"snapshots are off" in outputs[1]


def test_outside_git_records_not_git(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    cap = _capture(plain, tmp_path, "rm -f x")
    cap.finish(0, b"")
    row = _row(cap)
    assert row.snapshot_note == "not_git" and row.pre_tree is None and row.repo_id is None


def test_size_guard_skips_are_noted(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "big.bin").write_bytes(b"\0" * (SIZE_LIMIT + 10))
    cap = _capture(git_repo, tmp_path, "make")
    cap.finish(0, b"")
    note = _row(cap).snapshot_note or ""
    assert note.startswith("skipped_size:") and json.loads(note.split(":", 1)[1]) == ["big.bin"]
