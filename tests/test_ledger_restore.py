from __future__ import annotations

import os
import random
import sqlite3
import stat
import sys
import time
from pathlib import Path

import pytest

from context_kernel.ledger.gitutil import RepoInfo, repo_id, repo_info
from context_kernel.ledger.restore import (
    RestoreRefused,
    RestoreResult,
    find_target,
    render_note,
    restore,
    undo_last,
)
from context_kernel.ledger.snapshot import SIZE_LIMIT, Shadow
from context_kernel.ledger.store import CommandRow, LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import claude_script, run_ack, sh


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    storage.ensure_session("s", "claude")
    return LedgerStore(storage)


def info(repo: Path) -> RepoInfo:
    found = repo_info(repo)
    assert found is not None
    return found


def shadow_of(repo: Path, tmp_path: Path) -> Shadow:
    return Shadow(tmp_path / "data", info(repo))


def record(store: LedgerStore, repo: Path, shadow: Shadow, cmd: str = "pytest",
           outcome: str | None = "pass", kind: str = "test", session: str = "s") -> CommandRow:
    rid = store.begin(session_id=session, cwd=str(repo), repo=info(repo), command_text=cmd,
                      kind=kind, signature=cmd if kind == "test" else None, ack_pid=1,
                      ack_pid_start=None)
    res = shadow.snapshot(session)
    store.set_pre(rid, res.tree, res.note)
    return store.finish(rid, exit_code=0 if outcome == "pass" else 1, status="done",
                        outcome=outcome, tests_passed=1, tests_failed=0 if outcome == "pass"
                        else 1, outcome_source="summary", post_tree=None, files_changed=None,
                        note=None)


def current_tree(shadow: Shadow) -> str:
    tree = shadow.snapshot("check").tree
    assert tree
    return tree


def do_restore(store: LedgerStore, repo: Path, shadow: Shadow, target: CommandRow,
               **kw: object) -> RestoreResult:
    return restore(store=store, shadow=shadow, repo=info(repo), session_id="s",
                   target_tree=target.pre_tree or "", target=target,
                   dry_run=bool(kw.get("dry_run", False)), force=bool(kw.get("force", False)))


def test_restore_reverts_bash_changes(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "run.sh").write_text("echo hi\n")
    os.symlink("app.py", git_repo / "link")
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("broken\n")
    (git_repo / "run.sh").chmod(0o755)
    os.unlink(git_repo / "link")
    os.symlink("run.sh", git_repo / "link")
    (git_repo / "scratch.py").write_text("tmp\n")
    os.remove(git_repo / "run.sh")
    result = do_restore(store, git_repo, shadow, green)
    assert current_tree(shadow) == green.pre_tree
    assert not (git_repo / "scratch.py").exists()
    assert os.readlink(git_repo / "link") == "app.py"
    assert not os.stat(git_repo / "run.sh").st_mode & stat.S_IXUSR
    assert sorted(result.reverted) == ["app.py", "link"]
    assert result.added == ["run.sh"] and result.deleted == ["scratch.py"]
    row = store.get(result.row_id)
    assert row is not None and row.kind == "ack" and row.post_tree == green.pre_tree


def test_restore_is_undoable(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("my unsaved work\n")
    (git_repo / "notes.md").write_text("keep me\n")
    before = current_tree(shadow)
    do_restore(store, git_repo, shadow, green)
    assert not (git_repo / "notes.md").exists()
    undo_last(store, shadow, info(git_repo), "s")
    assert current_tree(shadow) == before
    assert (git_repo / "notes.md").read_text() == "keep me\n"


def test_restore_dry_run_changes_nothing(git_repo: Path, tmp_path: Path,
                                         store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("broken\n")
    rows_before = len(store.session_rows("s"))
    result = do_restore(store, git_repo, shadow, green, dry_run=True)
    assert result.reverted == ["app.py"]
    assert (git_repo / "app.py").read_text() == "broken\n"
    assert len(store.session_rows("s")) == rows_before


def test_restore_refuses_during_merge(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / ".git" / "MERGE_HEAD").write_text("0" * 40 + "\n")
    with pytest.raises(RestoreRefused, match="merge"):
        do_restore(store, git_repo, shadow, green)


def test_restore_refuses_branch_switch_without_force(git_repo: Path, tmp_path: Path,
                                                     store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    sh(["git", "switch", "-q", "-c", "other"], git_repo)
    (git_repo / "app.py").write_text("other branch\n")
    with pytest.raises(RestoreRefused, match="branch"):
        do_restore(store, git_repo, shadow, green)
    do_restore(store, git_repo, shadow, green, force=True)
    assert current_tree(shadow) == green.pre_tree


def test_restore_allows_amend_on_same_branch(git_repo: Path, tmp_path: Path,
                                             store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("v2\n")
    sh(["git", "commit", "-qam", "v2"], git_repo)
    sh(["git", "commit", "-q", "--amend", "-m", "v2 amended"], git_repo)
    do_restore(store, git_repo, shadow, green)
    assert current_tree(shadow) == green.pre_tree


def test_restore_refuses_missing_objects(git_repo: Path, tmp_path: Path,
                                         store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "only_in_shadow.txt").write_text("unique 8c1f\n")
    green = record(store, git_repo, shadow)
    blob = shadow.blob_of(green.pre_tree or "", "only_in_shadow.txt") or ""
    os.remove(shadow.path / "objects" / blob[:2] / blob[2:])
    os.remove(git_repo / "only_in_shadow.txt")
    with pytest.raises(RestoreRefused, match="only_in_shadow.txt"):
        do_restore(store, git_repo, shadow, green)
    assert not (git_repo / "only_in_shadow.txt").exists()


def test_restore_skips_uncovered_file(git_repo: Path, tmp_path: Path,
                                      store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "data.bin").write_bytes(b"small")
    green = record(store, git_repo, shadow)
    big = b"\1" * (SIZE_LIMIT + 10)
    (git_repo / "data.bin").write_bytes(big)
    (git_repo / "app.py").write_text("broken\n")
    result = do_restore(store, git_repo, shadow, green)
    assert result.skipped == ["data.bin"]
    assert (git_repo / "data.bin").read_bytes() == big
    assert (git_repo / "app.py").read_text() != "broken\n"


def test_restore_weird_paths(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    names = ["sp ace.txt", "new\nline.txt", "ünï cødé.txt", "dir with space/a b.txt"]
    for name in names:
        (git_repo / name).parent.mkdir(exist_ok=True)
        (git_repo / name).write_text(name)
    green = record(store, git_repo, shadow)
    for name in names:
        os.remove(git_repo / name)
    os.rmdir(git_repo / "dir with space")
    (git_repo / "extra dir").mkdir()
    (git_repo / "extra dir" / "x y.txt").write_text("x")
    do_restore(store, git_repo, shadow, green)
    for name in names:
        assert (git_repo / name).read_text() == name
    assert not (git_repo / "extra dir").exists()


def test_find_target_prefers_same_signature(git_repo: Path, tmp_path: Path,
                                            store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    full = record(store, git_repo, shadow, cmd="pytest")
    (git_repo / "app.py").write_text("v2\n")
    record(store, git_repo, shadow, cmd="pytest -k cart")
    (git_repo / "app.py").write_text("v3\n")
    record(store, git_repo, shadow, cmd="pytest", outcome="fail")
    rid = info(git_repo)
    from context_kernel.ledger.gitutil import repo_id
    found = find_target(store, session_id="s", repo_id=repo_id(rid.root), last_green=True,
                        command_id=None, any_session=False)
    assert found.id == full.id


def test_find_target_falls_back_to_other_session(git_repo: Path, tmp_path: Path,
                                                 store: LedgerStore) -> None:
    store.storage.ensure_session("old", "claude")
    shadow = shadow_of(git_repo, tmp_path)
    old = record(store, git_repo, shadow, session="old")
    from context_kernel.ledger.gitutil import repo_id
    found = find_target(store, session_id="s", repo_id=repo_id(info(git_repo).root),
                        last_green=True, command_id=None, any_session=False)
    assert found.id == old.id


def test_find_target_nothing_to_restore(git_repo: Path, store: LedgerStore) -> None:
    with pytest.raises(RestoreRefused, match="no passing"):
        find_target(store, session_id="s", repo_id="none", last_green=True, command_id=None,
                    any_session=False)


def test_restore_disabled_by_env(git_repo: Path, tmp_path: Path, store: LedgerStore,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    monkeypatch.setenv("ACK_LEDGER_RESTORE", "0")
    with pytest.raises(RestoreRefused, match="disabled"):
        do_restore(store, git_repo, shadow, green)


def _random_op(rng: random.Random, root: Path) -> None:
    names = [f"f{i}.txt" for i in range(6)] + [f"d{j}/g{i}.py" for j in range(2)
                                               for i in range(3)]
    path = root / rng.choice(names)
    op = rng.choice(["create", "edit", "delete", "rename", "chmod", "symlink", "swap"])
    if op == "swap":  # one path flips between a file and a folder
        flip = root / "flip"
        if flip.is_dir() and not flip.is_symlink():
            for child in flip.iterdir():
                child.unlink()
            flip.rmdir()
            flip.write_text(f"file {rng.random()}\n")
        else:
            if flip.exists() or flip.is_symlink():
                flip.unlink()
            flip.mkdir()
            (flip / "inside.txt").write_text(f"dir {rng.random()}\n")
        return
    if op in ("create", "edit"):
        path.parent.mkdir(exist_ok=True)
        if path.is_symlink():
            path.unlink()
        path.write_text(f"{op} {rng.random()}\n")
    elif op == "delete" and (path.exists() or path.is_symlink()):
        path.unlink()
    elif op == "rename" and path.is_file() and not path.is_symlink():
        dest = root / rng.choice(names)
        dest.parent.mkdir(exist_ok=True)
        if dest.is_symlink():
            dest.unlink()
        os.replace(path, dest)
    elif op == "chmod" and path.is_file() and not path.is_symlink():
        path.chmod(path.stat().st_mode ^ stat.S_IXUSR)
    elif op == "symlink" and not path.exists() and not path.is_symlink():
        path.parent.mkdir(exist_ok=True)
        os.symlink("../f0.txt" if "/" in path.name else "f0.txt", path)


def test_restore_random_ops(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    rng = random.Random(1234)  # noqa: S311
    shadow = shadow_of(git_repo, tmp_path)
    targets: list[CommandRow] = []
    for _ in range(200):
        _random_op(rng, git_repo)
        if rng.random() < 0.1:
            targets.append(record(store, git_repo, shadow))
    assert len(targets) >= 10
    rng.shuffle(targets)
    for target in targets:
        before = current_tree(shadow)
        do_restore(store, git_repo, shadow, target)
        assert current_tree(shadow) == target.pre_tree
        undo_last(store, shadow, info(git_repo), "s")
        assert current_tree(shadow) == before
        do_restore(store, git_repo, shadow, target)


# ── the note and the CLI (task 11) ─────────────────────────────────────────

def _row_at(hh: int, mm: int, cmd: str, kind: str, **kw: object) -> CommandRow:
    from tests.test_ledger_logview import row as make_row
    started = time.mktime((2026, 12, 6, hh, mm, 0, 0, 0, -1))
    return make_row(1, cmd, kind, started_at=started, ended_at=started + 1, **kw)


def test_note_matches_example() -> None:
    target = _row_at(14, 6, "pytest -x", "test", outcome="pass", tests_passed=40,
                     tests_failed=0)
    result = RestoreResult(target=target, target_tree="t", undo_tree="u",
                           reverted=["cart.py", "views.py"],
                           added=["migrations/0003_basket.py"], deleted=["scratch_fix.py"])
    since = [_row_at(14, 8, "pip install requests", "install")]
    note = render_note(result, rows_since=since, head_then="a1b2c3d4e5", head_now="d4e5f6a7b8",
                       other_sessions=[])
    assert note == (
        "ack: restored 4 files to 14:06, before `pytest -x` passed (40/40).\n"
        "  reverted  cart.py, views.py\n"
        "  re-added  migrations/0003_basket.py\n"
        "  deleted   scratch_fix.py\n"
        "Commands after 14:06 no longer describe these files.\n"
        "Not undone: commits made since (HEAD moved a1b2c3d -> d4e5f6a), anything outside "
        "this repo (pip install requests at 14:08).\n"
        "Undo: ack restore --undo"
    )


def test_note_lists_skipped_and_truncates() -> None:
    target = _row_at(9, 0, "make", "build")
    result = RestoreResult(target=target, target_tree="t", undo_tree="u",
                           reverted=[f"f{i}.py" for i in range(10)], skipped=["data.bin"])
    note = render_note(result, rows_since=[], head_then=None, head_now=None,
                       other_sessions=["abc12345"])
    assert "restored 10 files to 09:00, before `make`." in note
    assert "f7.py, +2 more" in note
    assert "  skipped   data.bin (not covered by the snapshot, left as is)" in note
    assert "Other sessions ran commands here since then: abc12345." in note
    assert "Not undone" not in note


@pytest.mark.integration
def test_cli_restore_last_green_end_to_end(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "test_app.py").write_text(
        "from app import total\n\ndef test_total():\n    assert total([1, 2]) == 3\n")
    db = str(tmp_path / "k.db")
    pytest_cmd = f"{sys.executable} -m pytest -q -p no:cacheprovider 2>&1 | tail -2"
    ack_bin = Path(sys.executable).parent / "ack"
    steps = [pytest_cmd, "sed -i 's/sum(xs)/sum(xs) - 1/' app.py", pytest_cmd,
             f"{ack_bin} restore --last-green --db {db}"]
    outs = [run_ack(["exec", "--claude", "--db", db, claude_script(c, tmp_path)], git_repo)
            for c in steps]
    assert "1 passed" in outs[0].stdout and "1 failed" in outs[2].stdout
    assert "ack: restored 1 file to" in outs[3].stdout, outs[3].stdout + outs[3].stderr
    assert "reverted  app.py" in outs[3].stdout
    # The undo line is runnable as printed: same ack, same database.
    assert f"restore --undo --db {db}" in outs[3].stdout
    assert (git_repo / "app.py").read_text() == "def total(xs):\n    return sum(xs)\n"
    log = run_ack(["log", "--db", db], git_repo).stdout
    assert "ack restore --last-green" in log


@pytest.mark.integration
def test_cli_restore_refusal_exit_code(git_repo: Path, tmp_path: Path) -> None:
    res = run_ack(["restore", "--last-green", "--db", str(tmp_path / "k.db")], git_repo)
    assert res.returncode == 1
    assert res.stderr.startswith("ack: ")


@pytest.mark.integration
def test_cli_restore_needs_exactly_one_target(git_repo: Path, tmp_path: Path) -> None:
    res = run_ack(["restore", "--db", str(tmp_path / "k.db")], git_repo)
    assert res.returncode == 1 and "ack: " in res.stderr


def test_note_shortens_program_path() -> None:
    target = _row_at(9, 0, "/home/x/.venv/bin/python -m pytest -q", "test", outcome="pass",
                     tests_passed=3, tests_failed=0)
    result = RestoreResult(target=target, target_tree="t", undo_tree="u", reverted=["a.py"])
    note = render_note(result, rows_since=[], head_then=None, head_now=None, other_sessions=[])
    assert note.startswith("ack: restored 1 file to 09:00, before `python -m pytest -q` passed")


# ── final review fixes ─────────────────────────────────────────────────────

def test_restore_failure_rolls_back_and_stays_undoable(git_repo: Path, tmp_path: Path,
                                                       store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "ro").mkdir()
    (git_repo / "ro" / "a.txt").write_text("green\n")
    green = record(store, git_repo, shadow)
    (git_repo / "ro" / "a.txt").write_text("newer\n")
    (git_repo / "newwork.py").write_text("my new work\n")
    (git_repo / "ro").chmod(0o555)
    try:
        with pytest.raises(RestoreRefused, match="undo"):
            do_restore(store, git_repo, shadow, green)
    finally:
        (git_repo / "ro").chmod(0o755)
    assert (git_repo / "newwork.py").read_text() == "my new work\n"
    rows = [r for r in store.session_rows("s") if r.kind == "ack"]
    assert len(rows) == 1 and rows[0].pre_tree


def test_restore_across_file_dir_swap_is_undoable(git_repo: Path, tmp_path: Path,
                                                  store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "x").mkdir()
    (git_repo / "x" / "a.txt").write_text("old dir\n")
    green = record(store, git_repo, shadow)
    (git_repo / "x" / "a.txt").unlink()
    (git_repo / "x").rmdir()
    (git_repo / "x").write_text("user work\n")
    do_restore(store, git_repo, shadow, green)
    assert (git_repo / "x" / "a.txt").read_text() == "old dir\n"
    undo_last(store, shadow, info(git_repo), "s")
    assert (git_repo / "x").read_text() == "user work\n"


def test_restore_keeps_files_the_target_skipped_for_size(git_repo: Path, tmp_path: Path,
                                                        store: LedgerStore) -> None:
    from context_kernel.ledger.capture import _note
    from context_kernel.ledger.snapshot import SIZE_LIMIT
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "data.bin").write_bytes(b"\0" * (SIZE_LIMIT + 1))
    rid = store.begin(session_id="s", cwd=str(git_repo), repo=info(git_repo),
                      command_text="pytest", kind="test", signature="pytest", ack_pid=1,
                      ack_pid_start=None)
    res = shadow.snapshot("s")
    assert "data.bin" in res.skipped
    store.set_pre(rid, res.tree, _note(res))
    green = store.finish(rid, exit_code=0, status="done", outcome="pass", tests_passed=1,
                         tests_failed=0, outcome_source="summary", post_tree=None,
                         files_changed=None, note=None)
    (git_repo / "data.bin").write_bytes(b"small now\n")
    result = do_restore(store, git_repo, shadow, green)
    assert (git_repo / "data.bin").read_bytes() == b"small now\n"
    assert "data.bin" in result.skipped and "data.bin" not in result.deleted


def test_undo_works_when_restore_is_disabled(git_repo: Path, tmp_path: Path, store: LedgerStore,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("newer work\n")
    do_restore(store, git_repo, shadow, green)
    monkeypatch.setenv("ACK_LEDGER_RESTORE", "0")
    with pytest.raises(RestoreRefused, match="disabled"):
        do_restore(store, git_repo, shadow, green)
    undo_last(store, shadow, info(git_repo), "s")
    assert (git_repo / "app.py").read_text() == "newer work\n"


def test_last_green_fallback_prefers_current_branch(git_repo: Path, tmp_path: Path,
                                                    store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    for sid in ("a", "b"):
        store.storage.ensure_session(sid, "claude")
    on_main = record(store, git_repo, shadow, session="a")
    sh(["git", "switch", "-q", "-c", "other"], git_repo)
    record(store, git_repo, shadow, session="b")
    sh(["git", "switch", "-q", "-"], git_repo)
    found = find_target(store, session_id="c", repo_id=repo_id(git_repo), last_green=True,
                        command_id=None, any_session=False, branch=info(git_repo).branch)
    assert found.id == on_main.id


def test_restore_only_given_paths(git_repo: Path, tmp_path: Path, store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "a.py").write_text("a green\n")
    (git_repo / "lib").mkdir()
    (git_repo / "lib" / "b.py").write_text("b green\n")
    green = record(store, git_repo, shadow)
    (git_repo / "a.py").write_text("a newer\n")
    (git_repo / "lib" / "b.py").write_text("b newer\n")
    result = restore(store=store, shadow=shadow, repo=info(git_repo), session_id="s",
                     target_tree=green.pre_tree or "", target=green, dry_run=False,
                     force=False, only=["lib/"])
    assert result.reverted == ["lib/b.py"]
    assert (git_repo / "lib" / "b.py").read_text() == "b green\n"
    assert (git_repo / "a.py").read_text() == "a newer\n"


def test_undo_touches_only_what_the_restore_changed(git_repo: Path, tmp_path: Path,
                                                    store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    green = record(store, git_repo, shadow)
    (git_repo / "app.py").write_text("newer\n")
    do_restore(store, git_repo, shadow, green)
    (git_repo / "later.py").write_text("work after the restore\n")
    result = undo_last(store, shadow, info(git_repo), "s")
    assert result.reverted == ["app.py"] and result.deleted == []
    assert (git_repo / "later.py").read_text() == "work after the restore\n"
    assert (git_repo / "app.py").read_text() == "newer\n"


def test_undo_after_partial_restore_leaves_other_files(git_repo: Path, tmp_path: Path,
                                                      store: LedgerStore) -> None:
    shadow = shadow_of(git_repo, tmp_path)
    (git_repo / "a.py").write_text("a green\n")
    (git_repo / "b.py").write_text("b green\n")
    green = record(store, git_repo, shadow)
    (git_repo / "a.py").write_text("a newer\n")
    (git_repo / "b.py").write_text("b newer\n")
    restore(store=store, shadow=shadow, repo=info(git_repo), session_id="s",
            target_tree=green.pre_tree or "", target=green, dry_run=False, force=False,
            only=["a.py"])
    (git_repo / "b.py").write_text("b later\n")
    result = undo_last(store, shadow, info(git_repo), "s")
    assert result.reverted == ["a.py"]
    assert (git_repo / "a.py").read_text() == "a newer\n"
    assert (git_repo / "b.py").read_text() == "b later\n"


@pytest.mark.integration
def test_cli_restore_only(git_repo: Path, tmp_path: Path) -> None:
    db = str(tmp_path / "k.db")
    (git_repo / "b.py").write_text("b green\n")
    run_ack(["exec", "--session", "s", "--db", db, "--", "true"], git_repo)
    rid = run_ack(["exec", "--session", "s", "--db", db, "--", "rm", "b.py"], git_repo)
    assert rid.returncode == 0
    (git_repo / "app.py").write_text("keep this edit\n")
    con = sqlite3.connect(db)
    row = con.execute("SELECT id FROM commands WHERE command_text = 'rm b.py'").fetchone()[0]
    res = run_ack(["restore", str(row), "--only", "b.py", "--db", db], git_repo)
    assert res.returncode == 0, res.stderr
    assert (git_repo / "b.py").read_text() == "b green\n"
    assert (git_repo / "app.py").read_text() == "keep this edit\n"
