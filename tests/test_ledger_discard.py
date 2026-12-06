from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from context_kernel.ledger.capture import CommandCapture
from context_kernel.ledger.commands import runs_git_stash
from context_kernel.ledger.gitutil import repo_id, repo_info
from context_kernel.ledger.restore import find_target, restore
from context_kernel.ledger.snapshot import Shadow
from context_kernel.ledger.store import LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import sh


def run(repo: Path, tmp_path: Path, cmd: str) -> bytes:
    """Run a real shell command between ACK's start and finish, as ack exec does."""
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    cap = CommandCapture.start(storage=storage, explicit_session="s", env={}, cwd=repo,
                               command_text=cmd, data_dir=tmp_path / "data", agent="claude")
    assert cap is not None
    code = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True).returncode  # noqa: S602
    return cap.finish(code, b"")


def wip(repo: Path) -> None:
    (repo / "app.py").write_text("feature in progress\n")


def test_git_restore_names_lost_work(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    out = run(git_repo, tmp_path, "git restore app.py").decode()
    assert "discarded uncommitted work" in out and "app.py" in out
    # Only the lost files: following the advice cannot undo anything else.
    assert re.search(r"ack restore \d+ --only app\.py\n", out)


def test_checkout_dot_names_lost_work(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert b"app.py" in run(git_repo, tmp_path, "git checkout -- .")


def test_reset_hard_names_lost_work(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert b"app.py" in run(git_repo, tmp_path, "git reset --hard")


def test_clean_names_untracked_work(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "feature.py").write_text("new module\n")
    assert b"feature.py" in run(git_repo, tmp_path, "git clean -fd")


def test_note_in_compound_command(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert b"app.py" in run(git_repo, tmp_path, "git status && git restore . && ls")


def test_no_note_when_work_was_committed(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    sh(["git", "commit", "-qam", "wip"], git_repo)
    assert run(git_repo, tmp_path, "git reset --hard HEAD~1") == b""


def test_no_note_for_commit_or_branch(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert run(git_repo, tmp_path, "git switch -q -c topic") == b""
    assert run(git_repo, tmp_path, "git commit -qam wip") == b""


def test_no_note_for_stash(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert run(git_repo, tmp_path, "git stash -q") == b""


def test_no_note_for_move(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "feature.py").write_text("new module\n")
    sh(["git", "add", "feature.py"], git_repo)
    assert run(git_repo, tmp_path, "git mv feature.py renamed.py") == b""


def test_no_note_for_non_git_edit(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    assert run(git_repo, tmp_path, "rm app.py") == b""


def test_no_note_when_restore_disabled(git_repo: Path, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACK_LEDGER_RESTORE", "0")
    wip(git_repo)
    assert run(git_repo, tmp_path, "git restore app.py") == b""


def test_note_lists_at_most_five(git_repo: Path, tmp_path: Path) -> None:
    for i in range(7):
        (git_repo / f"m{i}.py").write_text(f"{i}\n")
    out = run(git_repo, tmp_path, "git clean -fd").decode()
    assert "7 files" in out and "(+2 more)" in out


def test_restore_from_note_brings_work_back(git_repo: Path, tmp_path: Path) -> None:
    wip(git_repo)
    (git_repo / "feature.py").write_text("new module\n")
    out = run(git_repo, tmp_path, "git checkout -- . && git clean -fdq").decode()
    row_id = int(re.findall(r"ack restore (\d+)", out)[0])
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    store, info = LedgerStore(storage), repo_info(git_repo)
    assert info is not None
    shadow = Shadow(tmp_path / "data", info)
    target = find_target(store, session_id="s", repo_id=repo_id(info.root), last_green=False,
                         command_id=row_id, any_session=False)
    restore(store=store, shadow=shadow, repo=info, session_id="s",
            target_tree=target.pre_tree or "", target=target, dry_run=False, force=False)
    assert (git_repo / "app.py").read_text() == "feature in progress\n"
    assert (git_repo / "feature.py").read_text() == "new module\n"


def test_runs_git_stash() -> None:
    assert runs_git_stash("git stash")
    assert runs_git_stash("cd x && git stash push -m wip")
    assert not runs_git_stash("git restore .")
    assert not runs_git_stash("echo stash")


@pytest.mark.integration
def test_relative_db_path_still_snapshots(git_repo: Path) -> None:
    from tests.conftest import run_ack
    wip(git_repo)
    res = run_ack(["exec", "--session", "rel", "--db", "../ack-data/k.db", "--",
                   "git", "restore", "app.py"], git_repo)
    assert res.returncode == 0, res.stderr
    assert "discarded uncommitted work" in res.stdout + res.stderr
    assert not (git_repo.parent / "ack-data" / "ack-data").exists()
