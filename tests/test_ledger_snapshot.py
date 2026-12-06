from __future__ import annotations

import hashlib
import multiprocessing
import os
import subprocess
from pathlib import Path

import pytest

from context_kernel.ledger import snapshot as snapmod
from context_kernel.ledger.gitutil import GitError, GitTimeout, RepoInfo, repo_info
from context_kernel.ledger.snapshot import SIZE_LIMIT, Shadow
from tests.conftest import init_repo, sh

BIG = SIZE_LIMIT + 1024 * 1024


def shadow_for(repo: Path, tmp_path: Path) -> Shadow:
    info = repo_info(repo)
    assert info is not None
    return Shadow(tmp_path / "data", info)


def tree_files(shadow: Shadow, tree: str) -> dict[str, str]:
    out = subprocess.run(["git", "ls-tree", "-r", "-z", tree], check=True, capture_output=True,  # noqa: S607
                         env={**os.environ, "GIT_DIR": str(shadow.path)}).stdout
    files = {}
    for entry in out.split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            files[path.decode()] = meta.split()[2].decode()
    return files


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324


def git_dir_fingerprint(repo: Path) -> dict[str, str]:
    out = {}
    for path in sorted((repo / ".git").rglob("*")):
        if path.is_file():
            out[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def test_snapshot_records_tracked_and_untracked(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "app.py").write_text("changed\n")
    (git_repo / "new.txt").write_text("new\n")
    res = shadow_for(git_repo, tmp_path).snapshot("s1")
    assert res.tree and res.note is None
    files = tree_files(shadow_for(git_repo, tmp_path), res.tree)
    assert files["app.py"] == blob_id(b"changed\n")
    assert files["new.txt"] == blob_id(b"new\n")


def test_snapshot_respects_gitignore(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / ".gitignore").write_text("*.log\n")
    (git_repo / "debug.log").write_text("noise\n")
    shadow = shadow_for(git_repo, tmp_path)
    files = tree_files(shadow, shadow.snapshot("s1").tree or "")
    assert ".gitignore" in files and "debug.log" not in files


def test_snapshot_respects_user_info_exclude(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / ".git" / "info").mkdir(exist_ok=True)
    (git_repo / ".git" / "info" / "exclude").write_text("secret.env\n")
    (git_repo / "secret.env").write_text("x\n")
    shadow = shadow_for(git_repo, tmp_path)
    assert "secret.env" not in tree_files(shadow, shadow.snapshot("s1").tree or "")


def test_snapshot_unborn_head(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "fresh", commit=False)
    (repo / "a.py").write_text("a\n")
    shadow = shadow_for(repo, tmp_path)
    assert shadow.repo.head is None
    assert "a.py" in tree_files(shadow, shadow.snapshot("s1").tree or "")


def test_snapshot_does_not_touch_user_git(git_repo: Path, tmp_path: Path) -> None:
    before = git_dir_fingerprint(git_repo)
    refs = sh(["git", "for-each-ref"], git_repo)
    shadow = shadow_for(git_repo, tmp_path)
    for i in range(3):
        (git_repo / f"f{i}.txt").write_text(str(i))
        assert shadow.snapshot("s1").tree
    assert git_dir_fingerprint(git_repo) == before
    assert sh(["git", "for-each-ref"], git_repo) == refs
    assert "f0.txt" in sh(["git", "status", "--porcelain"], git_repo)


def test_same_tree_reuses_commit(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    first, second = shadow.snapshot("s1"), shadow.snapshot("s1")
    assert first.tree == second.tree
    assert len(shadow.chain_trees("s1")) == 1
    (git_repo / "x").write_text("x")
    shadow.snapshot("s1")
    assert len(shadow.chain_trees("s1")) == 2


def test_size_guard_untracked(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "data.bin").write_bytes(b"\0" * BIG)
    shadow = shadow_for(git_repo, tmp_path)
    res = shadow.snapshot("s1")
    assert "data.bin" in res.skipped
    assert "data.bin" not in tree_files(shadow, res.tree or "")


def test_size_guard_grown_file(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    (git_repo / "grows.log.txt").write_text("small\n")
    assert "grows.log.txt" in tree_files(shadow, shadow.snapshot("s1").tree or "")
    (git_repo / "grows.log.txt").write_bytes(b"\1" * BIG)
    res = shadow.snapshot("s1")
    assert "grows.log.txt" in res.skipped
    assert "grows.log.txt" not in tree_files(shadow, res.tree or "")


def test_size_guard_releases_shrunk_file(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    (git_repo / "data.bin").write_bytes(b"\0" * BIG)
    shadow.snapshot("s1")
    (git_repo / "data.bin").write_bytes(b"small")
    res = shadow.snapshot("s1")
    assert res.skipped == ()
    assert "data.bin" in tree_files(shadow, res.tree or "")


def test_byte_exact_crlf(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / ".gitattributes").write_text("* text=auto\n")
    original = b"one\r\ntwo\r\n"
    (git_repo / "win.txt").write_bytes(original)
    shadow = shadow_for(git_repo, tmp_path)
    tree = shadow.snapshot("s1").tree or ""
    (git_repo / "win.txt").write_bytes(b"changed\n")
    shadow.checkout(tree, ["win.txt"])
    assert (git_repo / "win.txt").read_bytes() == original


def test_snapshot_timeout_returns_note(git_repo: Path, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*_a: object, **_k: object) -> None:
        raise GitTimeout("slow")
    shadow = shadow_for(git_repo, tmp_path)
    shadow.ensure()
    monkeypatch.setattr(snapmod, "git", slow)
    res = shadow.snapshot("s1")
    assert res.tree is None and res.note == "timeout"


def test_snapshot_error_returns_note(git_repo: Path, tmp_path: Path) -> None:
    info = repo_info(git_repo)
    assert info is not None
    broken = RepoInfo(root=info.root / "missing", git_dir=info.git_dir,
                      common_dir=info.common_dir, head=info.head, branch=info.branch)
    res = Shadow(tmp_path / "data", broken).snapshot("s1")
    assert res.tree is None and (res.note or "").startswith("error")


def _snap_worker(args: tuple[str, str, int]) -> str | None:
    repo, data, i = args
    info = repo_info(Path(repo))
    assert info is not None
    Path(repo, f"w{i}.txt").write_text(str(i))
    return Shadow(Path(data), info).snapshot("par", timeout=20).tree


def test_parallel_snapshots_linear_chain(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    shadow.ensure()
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(8) as pool:
        trees = pool.map(_snap_worker, [(str(git_repo), str(tmp_path / "data"), i)
                                        for i in range(8)])
    assert all(trees)
    on_chain = set(shadow.chain_trees("par"))
    assert set(trees) <= on_chain  # type: ignore[operator]
    merges = subprocess.run(["git", "rev-list", "--min-parents=2", "refs/sessions/par"],  # noqa: S607
                            capture_output=True, text=True, check=True,
                            env={**os.environ, "GIT_DIR": str(shadow.path)}).stdout
    assert merges == ""


def test_worktree_shadow_uses_common_objects(git_repo: Path, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    sh(["git", "worktree", "add", "-q", "-b", "side", str(wt)], git_repo)
    shadow = shadow_for(wt, tmp_path)
    (wt / "side.txt").write_text("s")
    files = tree_files(shadow, shadow.snapshot("s1").tree or "")
    assert "side.txt" in files and "app.py" in files and ".git" not in files
    alternates = (shadow.path / "objects" / "info" / "alternates").read_text().strip()
    assert alternates == str((git_repo / ".git" / "objects").resolve())
    assert shadow.path != shadow_for(git_repo, tmp_path).path


def test_split_index_not_copied(git_repo: Path, tmp_path: Path) -> None:
    sh(["git", "config", "core.splitIndex", "true"], git_repo)
    sh(["git", "update-index", "--split-index"], git_repo)
    (git_repo / "new.py").write_text("n\n")
    shadow = shadow_for(git_repo, tmp_path)
    files = tree_files(shadow, shadow.snapshot("s1").tree or "")
    assert {"app.py", "new.py"} <= set(files)


def test_diff_and_blob_lookup(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    a = shadow.snapshot("s1").tree or ""
    (git_repo / "app.py").write_text("v2\n")
    (git_repo / "b.txt").write_text("b\n")
    b = shadow.snapshot("s1").tree or ""
    assert {(c.status, c.path) for c in shadow.diff(a, b)} == {("M", "app.py"), ("A", "b.txt")}
    assert shadow.missing_objects([blob_id(b"b\n")]) == set()
    assert shadow.blob_of(b, "b.txt") == blob_id(b"b\n")
    assert shadow.blob_of(b, "nope") is None


def test_default_excludes_caches_and_envs(git_repo: Path, tmp_path: Path) -> None:
    for rel in ("__pycache__/app.cpython-314.pyc", "pkg/__pycache__/m.pyc",
                ".pytest_cache/v/x", "node_modules/a/index.js", ".venv/bin/python",
                ".mypy_cache/x.json"):
        (git_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / rel).write_text("x")
    (git_repo / "pkg" / "m.py").write_text("real\n")
    shadow = shadow_for(git_repo, tmp_path)
    files = set(tree_files(shadow, shadow.snapshot("s1").tree or ""))
    assert files == {"app.py", "pkg/m.py"}


def test_size_guard_releases_shrunk_dir(git_repo: Path, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapmod, "DIR_LIMIT", 3)
    shadow = shadow_for(git_repo, tmp_path)
    (git_repo / "gen").mkdir()
    for i in range(5):
        (git_repo / "gen" / f"{i}.txt").write_text(str(i))
    assert "gen/" in shadow.snapshot("s1").skipped
    for i in range(3):
        (git_repo / "gen" / f"{i}.txt").unlink()
    res = shadow.snapshot("s1")
    assert res.skipped == ()
    assert {"gen/3.txt", "gen/4.txt"} <= set(tree_files(shadow, res.tree or ""))


def test_snapshot_survives_file_dir_swap(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    (git_repo / "x").write_text("file\n")
    assert "x" in tree_files(shadow, shadow.snapshot("s1").tree or "")
    (git_repo / "x").unlink()
    (git_repo / "x").mkdir()
    (git_repo / "x" / "a.txt").write_text("in dir\n")
    res = shadow.snapshot("s1")
    assert res.tree and "x/a.txt" in tree_files(shadow, res.tree)
    (git_repo / "x" / "a.txt").unlink()
    (git_repo / "x").rmdir()
    (git_repo / "x").write_text("file again\n")
    res = shadow.snapshot("s1")
    assert res.tree and "x" in tree_files(shadow, res.tree)


def test_snapshot_big_file_where_dir_was(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    (git_repo / "d").mkdir()
    (git_repo / "d" / "a.txt").write_text("a\n")
    shadow.snapshot("s1")
    (git_repo / "d" / "a.txt").unlink()
    (git_repo / "d").rmdir()
    (git_repo / "d").write_bytes(b"\0" * BIG)
    res = shadow.snapshot("s1")
    assert res.tree, res.note
    assert "d" in res.skipped and not any(p.startswith("d") for p in tree_files(shadow, res.tree))


def test_snapshot_ignores_empty_nested_repo(git_repo: Path, tmp_path: Path) -> None:
    sh(["git", "init", "-q", str(git_repo / "sub")], git_repo)
    res = shadow_for(git_repo, tmp_path).snapshot("s1")
    assert res.tree, res.note


def test_snapshot_glob_chars_in_oversized_name(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "a[1].bin").write_bytes(b"\0" * BIG)
    (git_repo / "a1.bin").write_text("small\n")
    shadow = shadow_for(git_repo, tmp_path)
    res = shadow.snapshot("s1")
    files = tree_files(shadow, res.tree or "")
    assert "a1.bin" in files and "a[1].bin" not in files


def test_snapshot_recovers_from_broken_index(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    shadow.snapshot("s1")
    (shadow.path / "index-s1").write_bytes(b"DIRC garbage")
    (git_repo / "new.txt").write_text("n\n")
    res = shadow.snapshot("s1")
    assert res.tree, res.note
    assert "new.txt" in tree_files(shadow, res.tree)


def test_snapshot_clears_stale_locks(git_repo: Path, tmp_path: Path) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    shadow.snapshot("s1")
    old = 1_000_000_000
    for lock in (shadow.path / "refs" / "sessions" / "s1.lock", shadow.path / "index-s1.lock"):
        lock.write_text("")
        os.utime(lock, (old, old))
    (git_repo / "new.txt").write_text("n\n")
    res = shadow.snapshot("s1")
    assert res.tree, res.note
    assert len(shadow.chain_trees("s1")) == 2


def test_snapshot_error_keeps_git_message(git_repo: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    shadow = shadow_for(git_repo, tmp_path)

    def boom(*_: object) -> None:
        raise GitError("fatal: something specific")
    monkeypatch.setattr(shadow, "_hash_worktree", boom)
    monkeypatch.setattr(shadow, "_reset_session", lambda _sid: False)
    res = shadow.snapshot("fresh")
    assert res.tree is None and res.note == "error: fatal: something specific"


def test_size_guard_counts_through_subfolders(git_repo: Path, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapmod, "DIR_LIMIT", 3)
    for rel in ("dump/a/0.txt", "dump/a/1.txt", "dump/b/0.txt", "dump/b/1.txt", "dump/c/0.txt"):
        (git_repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (git_repo / rel).write_text("x")
    shadow = shadow_for(git_repo, tmp_path)
    res = shadow.snapshot("s1")
    assert "dump/" in res.skipped
    assert not any(p.startswith("dump/") for p in tree_files(shadow, res.tree or ""))
    assert "dump/" in shadow.snapshot("s1").skipped  # stays listed: still crowded on disk


def test_size_guard_excludes_only_the_crowded_subfolder(git_repo: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapmod, "DIR_LIMIT", 3)
    for i in range(4):
        (git_repo / "deep" / "x").mkdir(parents=True, exist_ok=True)
        (git_repo / "deep" / "x" / f"{i}.txt").write_text("x")
    (git_repo / "deep" / "y.txt").write_text("keep me\n")
    shadow = shadow_for(git_repo, tmp_path)
    res = shadow.snapshot("s1")
    assert res.skipped == ("deep/x/",)
    assert "deep/y.txt" in tree_files(shadow, res.tree or "")


def test_shared_files_survive_a_failed_write(git_repo: Path, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    shadow = shadow_for(git_repo, tmp_path)
    shadow.snapshot("s1")
    exclude = shadow.path / "info" / "exclude"
    before = exclude.read_text()
    (git_repo / "big.bin").write_bytes(b"\0" * BIG)

    def crash(*_: object) -> None:
        raise OSError("disk full")
    monkeypatch.setattr(snapmod.os, "replace", crash)
    shadow.snapshot("s1")
    assert exclude.read_text() == before
    assert not list((shadow.path / "info").glob("*.tmp"))
