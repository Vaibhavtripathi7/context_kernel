from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from context_kernel.ledger import gc as gcmod
from context_kernel.ledger.gc import collect, maybe_collect_in_background
from context_kernel.ledger.restore import RestoreRefused, find_target
from context_kernel.ledger.snapshot import Shadow
from context_kernel.ledger.store import LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import run_ack
from tests.test_ledger_restore import info, record

DAY = 86400


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    for sid in ("old", "new"):
        storage.ensure_session(sid, "claude")
    return LedgerStore(storage)


def backdate(shadow: Shadow, session: str, days: float) -> None:
    """Rewrite the session's tip as a commit made `days` ago."""
    env = {**os.environ, "GIT_DIR": str(shadow.path)}
    ref = f"refs/sessions/{session}"
    tree = subprocess.run(["git", "rev-parse", f"{ref}^{{tree}}"], env=env, check=True,  # noqa: S607
                          capture_output=True, text=True).stdout.strip()
    when = f"{int(time.time() - days * DAY)} +0000"
    commit = subprocess.run(["git", "commit-tree", tree, "-m", "old"], check=True,  # noqa: S607
                            capture_output=True, text=True,
                            env={**env, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when,
                                 "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@a",
                                 "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@a"}
                            ).stdout.strip()
    subprocess.run(["git", "update-ref", ref, commit], env=env, check=True)  # noqa: S607


def sessions(shadow: Shadow) -> set[str]:
    out = subprocess.run(["git", "for-each-ref", "--format=%(refname:lstrip=2)",  # noqa: S607
                          "refs/sessions"], env={**os.environ, "GIT_DIR": str(shadow.path)},
                         check=True, capture_output=True, text=True).stdout
    return set(out.split())


def two_sessions(git_repo: Path, tmp_path: Path, store: LedgerStore,
                 old_days: float = 20) -> Shadow:
    shadow = Shadow(tmp_path, info(git_repo))
    (git_repo / "old.txt").write_text("from the old session\n")
    record(store, git_repo, shadow, session="old")
    backdate(shadow, "old", old_days)
    (git_repo / "app.py").write_text("v2\n")
    record(store, git_repo, shadow, session="new")
    return shadow


def test_gc_drops_expired_sessions(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = two_sessions(git_repo, tmp_path, store)
    counts = collect(tmp_path, store, now=time.time())
    assert counts["expired"] == 1 and counts["shadows"] == 1
    assert sessions(shadow) == {"new"}
    assert not (shadow.path / "index-old").exists()
    assert (shadow.path / "index-new").exists()
    old_rows = store.session_rows("old")
    assert old_rows and all(r.snapshot_note == "expired" for r in old_rows)
    assert all(r.snapshot_note != "expired" for r in store.session_rows("new"))
    assert store.verify_chain("old")[0]


def test_gc_keeps_recent(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = two_sessions(git_repo, tmp_path, store, old_days=3)
    counts = collect(tmp_path, store, now=time.time())
    assert counts["expired"] == 0
    assert sessions(shadow) == {"old", "new"}


def test_gc_cap_drops_oldest_first_but_not_active(git_repo: Path, tmp_path: Path,
                                                   store: LedgerStore) -> None:
    shadow = two_sessions(git_repo, tmp_path, store, old_days=3)
    counts = collect(tmp_path, store, now=time.time(), cap_bytes=1)
    assert counts["capped"] == 1
    assert sessions(shadow) == {"new"}


def test_expired_target_is_refused(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    two_sessions(git_repo, tmp_path, store)
    collect(tmp_path, store, now=time.time())
    old = store.session_rows("old")[0]
    with pytest.raises(RestoreRefused, match="expired"):
        find_target(store, session_id="old", repo_id=old.repo_id, last_green=False,
                    command_id=old.id, any_session=False)
    found = find_target(store, session_id="old", repo_id=old.repo_id, last_green=True,
                        command_id=None, any_session=False)
    assert found.session_id == "new"


@pytest.mark.integration
def test_log_shows_expired_snapshot(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    two_sessions(git_repo, tmp_path, store)
    collect(tmp_path, store, now=time.time())
    out = run_ack(["log", "--all", "--db", str(tmp_path / "k.db")], git_repo).stdout
    lines = [ln for ln in out.splitlines() if "pytest" in ln]
    assert len(lines) == 2
    assert "snapshot expired" in lines[0] and "snapshot expired" not in lines[1]


@pytest.mark.integration
def test_cli_gc(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = two_sessions(git_repo, tmp_path, store)
    res = run_ack(["gc", "--db", str(tmp_path / "k.db")], git_repo)
    assert res.returncode == 0, res.stderr
    assert "1 expired" in res.stdout
    assert sessions(shadow) == {"new"}
    assert run_ack(["gc", "--quiet", "--db", str(tmp_path / "k.db")], git_repo).stdout == ""


def test_background_gc_runs_once_a_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(gcmod, "_spawn", lambda argv: started.append(argv))
    data = tmp_path / "data"
    data.mkdir()
    db = data / "kernel.db"
    maybe_collect_in_background(data, db)
    maybe_collect_in_background(data, db)
    assert len(started) == 1
    assert started[0][-3:] == ["--quiet", "--db", str(db)]
    stamp = data / "last-gc"
    os.utime(stamp, (time.time() - 25 * 3600,) * 2)
    maybe_collect_in_background(data, db)
    assert len(started) == 2
