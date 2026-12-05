from __future__ import annotations

import os
import random
import stat
from pathlib import Path

import pytest

from context_kernel.ledger.gitutil import RepoInfo, repo_info
from context_kernel.ledger.restore import (
    RestoreRefused,
    RestoreResult,
    find_target,
    restore,
    undo_last,
)
from context_kernel.ledger.snapshot import SIZE_LIMIT, Shadow
from context_kernel.ledger.store import CommandRow, LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import sh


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
    op = rng.choice(["create", "edit", "delete", "rename", "chmod", "symlink"])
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
