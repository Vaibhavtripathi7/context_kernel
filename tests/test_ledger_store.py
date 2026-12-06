from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from context_kernel.core.orchestrator import Orchestrator
from context_kernel.ledger.gitutil import RepoInfo
from context_kernel.ledger.store import LedgerStore
from context_kernel.memory.storage import StorageEngine
from context_kernel.pruners.shell_pruner import ShellPruner

OLD_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, agent_command TEXT NOT NULL, started_at REAL NOT NULL,
    ended_at REAL, total_tokens_saved INTEGER NOT NULL DEFAULT 0);
CREATE TABLE log_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    timestamp REAL NOT NULL, entry_type TEXT NOT NULL DEFAULT 'stdout',
    raw_content TEXT NOT NULL, compressed_summary TEXT NOT NULL DEFAULT '',
    token_estimate INTEGER NOT NULL DEFAULT 0, was_pruned INTEGER NOT NULL DEFAULT 0);
"""

REPO = RepoInfo(root=Path("/r"), git_dir=Path("/r/.git"), common_dir=Path("/r/.git"),
                head="a" * 40, branch="main")


@pytest.fixture
def storage(tmp_path: Path) -> StorageEngine:
    eng = StorageEngine(db_path=tmp_path / "k.db")
    eng.open()
    eng.ensure_session("s1", "claude")
    yield eng  # type: ignore[misc]
    eng.close()


def _begin(store: LedgerStore, text: str = "pytest", session: str = "s1") -> int:
    return store.begin(session_id=session, cwd="/r", repo=REPO, command_text=text,
                       kind="test", signature="pytest", ack_pid=123, ack_pid_start=None)


def _finish(store: LedgerStore, row_id: int) -> object:
    return store.finish(row_id, exit_code=0, status="done", outcome="pass", tests_passed=3,
                        tests_failed=0, outcome_source="summary", post_tree=None,
                        files_changed=None, note=None)


def test_migration_adds_commands_and_command_id(storage: StorageEngine) -> None:
    db = storage.conn
    assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    assert db.execute("SELECT name FROM sqlite_master WHERE name='commands'").fetchone()
    cols = {r[1] for r in db.execute("PRAGMA table_info(log_entries)")}
    assert "command_id" in cols


def test_migration_upgrades_old_db(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(OLD_SCHEMA)
    con.execute("INSERT INTO sessions VALUES ('s', 'x', 1.0, NULL, 0)")
    con.execute("INSERT INTO log_entries(session_id, timestamp, raw_content) "
                "VALUES ('s', 1.0, 'kept')")
    con.commit()
    con.close()
    with StorageEngine(db_path=path) as eng:
        assert eng.conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert eng.get_entry(1)["raw_content"] == "kept"  # type: ignore[index]


def test_old_style_insert_still_works(storage: StorageEngine) -> None:
    storage.conn.execute(
        "INSERT INTO log_entries (session_id, timestamp, entry_type, raw_content, "
        "compressed_summary, token_estimate, was_pruned) VALUES ('s1', 1.0, 'stdout', 'x', '', "
        "0, 0)"
    )
    assert storage.get_entry(1)["command_id"] is None  # type: ignore[index]


def test_begin_assigns_seq_per_session(storage: StorageEngine) -> None:
    storage.ensure_session("s2", "claude")
    store = LedgerStore(storage)
    a, b, c = _begin(store), _begin(store), _begin(store, session="s2")
    assert [store.get(i).seq for i in (a, b, c)] == [1, 2, 1]  # type: ignore[union-attr]
    row = store.get(a)
    assert row is not None and row.status == "running" and row.repo_id is not None
    assert row.branch_at_start == "main" and row.head_at_start == "a" * 40


def test_finish_chains_hashes(storage: StorageEngine) -> None:
    store = LedgerStore(storage)
    first = store.finish(_begin(store), exit_code=1, status="done", outcome="fail",
                         tests_passed=1, tests_failed=2, outcome_source="summary",
                         post_tree=None, files_changed=None, note=None)
    second = _finish(store, _begin(store))
    assert first.prev_hash is None and first.chain_pos == 1
    assert second.prev_hash == first.row_hash and second.chain_pos == 2  # type: ignore[attr-defined]
    assert store.verify_chain("s1") == (True, 2, second.row_hash)  # type: ignore[attr-defined]


def test_verify_chain_detects_edit(storage: StorageEngine) -> None:
    store = LedgerStore(storage)
    rid = _begin(store)
    _finish(store, rid)
    _finish(store, _begin(store))
    storage.conn.execute("UPDATE commands SET command_text = 'pytest -k nothing' WHERE id = ?",
                         (rid,))
    ok, checked, _ = store.verify_chain("s1")
    assert not ok and checked == 1  # stops at the edited row


def test_queries(storage: StorageEngine) -> None:
    store = LedgerStore(storage)
    rid = _begin(store)
    store.set_pre(rid, "t" * 40, None)
    row = _finish(store, rid)
    assert store.session_rows("s1")[0].pre_tree == "t" * 40
    assert store.repo_rows(row.repo_id)[0].id == rid  # type: ignore[attr-defined]
    assert store.recent_session(row.repo_id, since=0) == "s1"  # type: ignore[attr-defined]
    assert store.recent_session(row.repo_id, since=10**12) is None  # type: ignore[attr-defined]
    rid2 = _begin(store)
    store.set_pre(rid2, None, "timeout")
    assert store.snapshot_failures("s1", row.repo_id) == 1


def test_persisted_entries_carry_command_id(storage: StorageEngine) -> None:
    orch = Orchestrator(["x"], session_id="s1", storage=storage, pruners=[ShellPruner()])
    orch.command_id = 7
    orch.feed(b"Traceback (most recent call last):\n" + b'  File "a.py", line 1, in f\n' * 40
              + b"KeyError: 'x'\n")
    import os
    w = os.open(os.devnull, os.O_WRONLY)
    try:
        orch.flush(w, final=True)
    finally:
        os.close(w)
    rows = storage.conn.execute("SELECT command_id FROM log_entries").fetchall()
    assert rows and all(r[0] == 7 for r in rows)


def test_breaker_counts_errors_and_timeouts(tmp_path: Path) -> None:
    from context_kernel.ledger.gitutil import RepoInfo
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    storage.ensure_session("s", "claude")
    store = LedgerStore(storage)
    repo = RepoInfo(root=tmp_path, git_dir=tmp_path / ".git", common_dir=tmp_path / ".git",
                    head=None, branch=None)
    for note in ("timeout", "error: boom", None, "skipped_size:[]"):
        rid = store.begin(session_id="s", cwd=str(tmp_path), repo=repo, command_text="x",
                          kind="write", signature=None, ack_pid=1, ack_pid_start=None)
        store.set_pre(rid, None, note)
    from context_kernel.ledger.gitutil import repo_id
    assert store.snapshot_failures("s", repo_id(tmp_path)) == 2
