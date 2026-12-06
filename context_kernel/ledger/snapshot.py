"""Snapshots of a worktree, kept in a bare repo that ACK owns.

The shadow repo borrows the user's objects through objects/info/alternates, so
an unchanged file costs nothing, and nothing is ever written inside the user's
.git: no refs, no objects, no index. Each session keeps a private index (a
warm stat cache, so a snapshot only rehashes what changed) and a chain of
commits under refs/sessions/<id>, which keeps every snapshot reachable.

Every call is bounded by a deadline. snapshot() never raises: on a timeout or
any error it returns a note, and the agent's command runs anyway.
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .gitutil import GitError, GitTimeout, RepoInfo, git, repo_id

SIZE_LIMIT     = 8 * 1024 * 1024
DIR_LIMIT      = 5_000
LOCK_WAIT      = 0.2
CAS_RETRIES    = 8
STALE_LOCK     = 60.0
_ZERO          = "0" * 40
_SCRUBBED_ENV  = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                  "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
                  "GIT_PREFIX", "GIT_CEILING_DIRECTORIES")
# Caches and environments: never source, often huge. Kept out of every
# snapshot, so restore never touches them either.
DEFAULT_EXCLUDES = (
    "__pycache__/", "*.py[cod]", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/",
    ".hypothesis/", ".tox/", ".nox/", ".venv/", "venv/", "node_modules/", ".DS_Store",
    ".gradle/", ".next/cache/", ".turbo/", ".parcel-cache/",
)
_IDENTITY = {"GIT_AUTHOR_NAME": "ack", "GIT_AUTHOR_EMAIL": "ack@localhost",
             "GIT_COMMITTER_NAME": "ack", "GIT_COMMITTER_EMAIL": "ack@localhost"}


@dataclass(frozen=True)
class SnapResult:
    tree:    str | None
    note:    str | None
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class Change:
    status: str
    path:   str


@dataclass(frozen=True)
class RawChange:
    status: str
    path:   str
    mode:   str
    oid:    str


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self.end = time.monotonic() + seconds

    def left(self) -> float:
        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise GitTimeout("snapshot deadline passed")
        return remaining


def _safe_name(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", session_id)[:120] or "session"


def _exclude_line(path: str) -> str | None:
    """An anchored gitignore pattern matching exactly this path, or None when a
    path cannot be written as a pattern (a newline in its name)."""
    if "\n" in path or "\r" in path:
        return None
    escaped = re.sub(r"([\\*?\[\]])", r"\\\1", path)
    if escaped.endswith(" "):
        escaped = escaped[:-1] + "\\ "
    return "/" + escaped


class Shadow:
    def __init__(self, data_dir: Path, repo: RepoInfo) -> None:
        self.repo = repo
        self.path = data_dir / "shadow" / f"{repo_id(repo.root)}.git"

    # ── plumbing ────────────────────────────────────────────────────────────
    def _env(self, index: Path | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_ENV}
        env.update(_IDENTITY, GIT_DIR=str(self.path), GIT_WORK_TREE=str(self.repo.root))
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        return env

    def _git(self, args: list[str], *, timeout: float = 30.0, index: Path | None = None,
             input: bytes | None = None, check: bool = True) -> bytes:  # noqa: A002
        return git(args, cwd=self.repo.root, env=self._env(index), timeout=timeout,
                   input=input, check=check).stdout

    def ensure(self) -> None:
        """Create the shadow repo once, and refresh its exclude file."""
        if not (self.path / "HEAD").exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            git(["init", "-q", "--bare", str(self.path)], cwd=self.path.parent, timeout=10)
            for key, value in (("gc.auto", "0"), ("core.fsmonitor", "false"),
                               ("core.untrackedCache", "true"), ("core.bare", "false")):
                git(["config", key, value], cwd=self.path.parent, timeout=10,
                    env={**self._env(), "GIT_WORK_TREE": str(self.path.parent)})
        info = self.path / "info"
        info.mkdir(exist_ok=True)
        alternates = self.path / "objects" / "info" / "alternates"
        wanted = f"{self.repo.common_dir / 'objects'}\n"
        if not alternates.exists() or alternates.read_text() != wanted:
            alternates.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(alternates, wanted.encode())
        attributes = info / "attributes"
        if not attributes.exists():
            _atomic_write(attributes, b"* -text -filter\n")
        self._write_exclude(self._oversize())

    def _oversize(self) -> list[str]:
        try:
            text = (self.path / "ack-oversize").read_bytes().decode()
        except FileNotFoundError:
            return []
        return [p for p in text.split("\0") if p]

    def _write_exclude(self, oversize: list[str]) -> None:
        user = self.repo.common_dir / "info" / "exclude"
        parts = ["# ack defaults\n", *(line + "\n" for line in DEFAULT_EXCLUDES),
                 user.read_text(errors="replace") if user.is_file() else "",
                 "\n# ack size guard\n"]
        parts += [line + "\n" for line in map(_exclude_line, oversize) if line]
        content = "".join(parts)
        target = self.path / "info" / "exclude"
        if not target.exists() or target.read_text() != content:
            _atomic_write(target, content.encode())

    # ── snapshot ────────────────────────────────────────────────────────────
    def snapshot(self, session_id: str, *, timeout: float = 1.5) -> SnapResult:
        deadline = _Deadline(timeout)
        try:
            self.ensure()
            self._clear_stale_locks(session_id)
            try:
                with self._index(session_id, deadline) as index:
                    skipped, tree = self._hash_worktree(index, deadline)
            except GitError as exc:
                if ".lock" not in str(exc) or isinstance(exc, GitTimeout):
                    raise
                # Another process took the private index between our check and
                # git's: use a throwaway index this once.
                with self._index(session_id, deadline, private=False) as index:
                    skipped, tree = self._hash_worktree(index, deadline)
            self._append(session_id, tree, deadline)
            return SnapResult(tree, None, skipped)
        except GitTimeout:
            return SnapResult(None, "timeout", ())
        except Exception as exc:  # noqa: BLE001
            # A private index or chain left broken by a killed run, a gc, or a
            # path git cannot place: start this session over from a fresh
            # seed once, rather than failing every later snapshot.
            if not self._reset_session(session_id):
                first = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
                return SnapResult(None, f"error: {first}"[:200], ())
        try:
            with self._index(session_id, deadline) as index:
                skipped, tree = self._hash_worktree(index, deadline)
            self._append(session_id, tree, deadline)
            return SnapResult(tree, None, skipped)
        except GitTimeout:
            return SnapResult(None, "timeout", ())
        except Exception as exc:  # noqa: BLE001
            first = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            return SnapResult(None, f"error: {first}"[:200], ())

    def _clear_stale_locks(self, session_id: str) -> None:
        """Remove this session's locks left by a killed run (older than a
        minute; a live snapshot holds its locks for well under a second)."""
        name = _safe_name(session_id)
        stale = time.time() - STALE_LOCK
        for lock in (self.path / f"index-{name}.lock",
                     self.path / "refs" / "sessions" / f"{name}.lock"):
            with contextlib.suppress(OSError):
                if lock.stat().st_mtime < stale:
                    lock.unlink()

    def _reset_session(self, session_id: str) -> bool:
        """Drop the session's private index and cached tip. True when there
        was something to reset."""
        name = _safe_name(session_id)
        reset = False
        for path in (self.path / f"index-{name}", self.path / f"tip-{name}"):
            if path.exists():
                path.unlink(missing_ok=True)
                reset = True
        return reset

    def _hash_worktree(self, index: Path, deadline: _Deadline) -> tuple[tuple[str, ...], str]:
        # Two independent scans of the worktree, side by side: untracked files,
        # and tracked files whose stat no longer matches the index. Together
        # they are exactly what `add -A` would find, so hand git only those
        # paths instead of letting it walk the tree a third time.
        with ThreadPoolExecutor(max_workers=2) as pool:
            scans = [pool.submit(self._git, args, index=index, timeout=deadline.left())
                     for args in (["ls-files", "--others", "--exclude-standard", "-z"],
                                  ["diff-files", "--name-only", "-z"])]
            others, changed = ([os.fsdecode(p).rstrip("/") for p in f.result().split(b"\0")
                                if p] for f in scans)
        # A nested repository shows up as a directory; its files belong to
        # that repo, not this one, so it is not snapshotted.
        root = self.repo.root
        others = [p for p in others
                  if not ((root / p).is_dir() and not (root / p).is_symlink())]
        known = self._oversize()
        skipped = self._size_guard(index, deadline, others, changed)
        files = [p for p in skipped if not p.endswith("/")]
        dirs = tuple(p for p in skipped if p.endswith("/"))
        paths = [p for p in others + changed
                 if p not in files and not (dirs and p.startswith(dirs))]
        # Paths the guard just let go were still excluded when we scanned.
        released = [p for p in known if p not in skipped]
        paths += [p for p in released if not p.endswith("/")
                  and os.path.lexists(self.repo.root / p)]
        released_dirs = [p for p in released if p.endswith("/")]
        if released_dirs:
            out = self._git(["ls-files", "--others", "--exclude-standard", "-z", "--",
                             *released_dirs], index=index, timeout=deadline.left())
            paths += [os.fsdecode(p) for p in out.split(b"\0") if p]
        if paths:
            # --replace: a path may have turned from a file into a folder or back.
            self._git(["update-index", "--add", "--remove", "--replace", "-z", "--stdin"],
                      index=index,
                      timeout=deadline.left(),
                      input=b"\0".join(os.fsencode(p) for p in paths) + b"\0")
        tree = self._git(["write-tree"], index=index, timeout=deadline.left()).decode().strip()
        return skipped, tree

    @contextlib.contextmanager
    def _index(self, session_id: str, deadline: _Deadline,
               private: bool = True) -> Iterator[Path]:
        """The session's private index, or a throwaway copy when another
        process holds its lock for longer than LOCK_WAIT."""
        index = self.path / f"index-{_safe_name(session_id)}"
        lock = index.with_name(index.name + ".lock")
        waited = time.monotonic() + min(LOCK_WAIT, max(deadline.left(), 0))
        while private and lock.exists() and time.monotonic() < waited:
            time.sleep(0.02)
        if private and not lock.exists():
            if not index.exists():
                self._seed(index)
            yield index
            return
        temp = self.path / f"index-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            if index.exists():
                with contextlib.suppress(OSError):
                    shutil.copy2(index, temp)  # warmer than the user's index
            if not temp.exists():
                self._seed(temp)
            yield temp
        finally:
            temp.unlink(missing_ok=True)

    def _seed(self, index: Path) -> None:
        """Copy the user's index (with its mtime: git's racy-clean check needs
        it) so the first snapshot is warm. A split index points at a
        sharedindex file the shadow cannot see, so start empty instead."""
        user = self.repo.git_dir / "index"
        if not user.is_file():
            return
        split = any(self.repo.git_dir.glob("sharedindex.*")) and b"link" in user.read_bytes()
        if not split:
            tmp = index.with_name(index.name + f".seed-{os.getpid()}")
            shutil.copy2(user, tmp)
            os.replace(tmp, index)

    def _size_guard(self, index: Path, deadline: _Deadline, others: list[str],
                    changed: list[str]) -> tuple[str, ...]:
        """Keep files over SIZE_LIMIT, and folders with more than DIR_LIMIT
        untracked files, out of the snapshot."""
        root = self.repo.root
        known = self._oversize()
        still = [p for p in known
                 if (_crowded(root / p) if p.endswith("/") else _too_big(root / p))]
        new: list[str] = []
        for path in others:
            if path not in still and _too_big(root / path):
                new.append(path)
        new += [d + "/" for d in _crowded_folders(others)]
        indexed = [p for p in changed if p not in still and _too_big(root / p)]
        current = still + [p for p in new + indexed if p not in still]
        if current != known:
            _atomic_write(self.path / "ack-oversize", "\0".join(current).encode())
            self._write_exclude(current)
        drop = [p for p in current if not p.endswith("/")]
        if drop:
            # Literal pathspecs (names may hold * or [), recursive in case the
            # index still has a folder where a big file now stands.
            self._git(["--literal-pathspecs", "rm", "--cached", "-r", "-f", "-q",
                       "--ignore-unmatch", "--pathspec-from-file=-",
                       "--pathspec-file-nul"], index=index, timeout=deadline.left(),
                      input="\0".join(drop).encode())
        return tuple(current)

    def _append(self, session_id: str, tree: str, deadline: _Deadline) -> None:
        """Add tree to the session's chain unless it is already the tip."""
        ref = f"refs/sessions/{_safe_name(session_id)}"
        cache = self.path / f"tip-{_safe_name(session_id)}"
        for attempt in range(CAS_RETRIES):
            tip = self._cached_tip(ref, cache) if attempt == 0 else None
            tip = tip or self._tip(ref, deadline)
            if tip and tip[1] == tree:
                return
            args = ["commit-tree", tree, "-m", session_id]
            if tip:
                args += ["-p", tip[0]]
            commit = self._git(args, timeout=deadline.left()).decode().strip()
            try:
                self._git(["update-ref", ref, commit, tip[0] if tip else _ZERO],
                          timeout=deadline.left())
                with contextlib.suppress(OSError):
                    _atomic_write(cache, f"{commit} {tree}".encode())
                return
            except GitTimeout:
                raise
            except GitError:
                continue  # another process moved the tip; rebuild on top of it
        raise GitError("could not update the snapshot chain")

    def _cached_tip(self, ref: str, cache: Path) -> tuple[str, str] | None:
        """The chain tip without running git: valid only while the loose ref
        still names the commit we cached."""
        try:
            commit, tree = cache.read_text().split()
            if (self.path / ref).read_text().strip() == commit:
                return commit, tree
        except (OSError, ValueError):
            pass
        return None

    def _tip(self, ref: str, deadline: _Deadline) -> tuple[str, str] | None:
        out = self._git(["for-each-ref", "--format=%(objectname) %(tree)", ref],
                        timeout=deadline.left()).decode().split()
        return (out[0], out[1]) if len(out) == 2 else None

    # ── reading ─────────────────────────────────────────────────────────────
    def chain_trees(self, session_id: str) -> list[str]:
        ref = f"refs/sessions/{_safe_name(session_id)}"
        out = self._git(["log", "--format=%T", ref], check=False).decode().split()
        return out

    def chain_length(self, session_id: str) -> int:
        return len(self.chain_trees(session_id))

    def diff(self, a: str, b: str) -> list[Change]:
        out = self._git(["diff-tree", "-r", "-z", "--name-status", "--no-renames", a, b])
        parts = [os.fsdecode(p) for p in out.split(b"\0") if p]
        return [Change(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]

    def raw_diff(self, a: str, b: str) -> list[RawChange]:
        """Like diff(), with the mode and object id each path has in b."""
        out = self._git(["diff-tree", "-r", "-z", "--raw", "--no-renames", a, b])
        parts = out.split(b"\0")
        changes = []
        for i in range(0, len(parts) - 1, 2):
            if not parts[i]:
                break
            _, new_mode, _, new_oid, status = parts[i].decode().lstrip(":").split()
            changes.append(RawChange(status, os.fsdecode(parts[i + 1]), new_mode, new_oid))
        return changes

    def missing_objects(self, oids: list[str]) -> set[str]:
        if not oids:
            return set()
        answer = self._git(["cat-file", "--batch-check=%(objectname)"],
                           input="".join(oid + "\n" for oid in oids).encode())
        return {line.split()[0] for line in answer.decode().splitlines()
                if line.endswith(" missing")}

    def checkout_entries(self, entries: list[RawChange]) -> None:
        """Write just these entries into the worktree, without loading the
        whole tree into an index first."""
        if not entries:
            return
        index = self.path / f"index-restore-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            info = b"".join(f"{e.mode} {e.oid}\t".encode() + os.fsencode(e.path) + b"\0"
                            for e in entries)
            self._git(["update-index", "--add", "-z", "--index-info"], index=index, input=info)
            self._git(["checkout-index", "-f", "-z", "--stdin"], index=index,
                      input=b"\0".join(os.fsencode(e.path) for e in entries))
        finally:
            index.unlink(missing_ok=True)

    def missing_blobs(self, tree: str) -> list[str]:
        out = self._git(["ls-tree", "-r", "-z", tree])
        entries: list[tuple[str, str]] = []
        for raw in out.split(b"\0"):
            if not raw:
                continue
            meta, path = raw.split(b"\t", 1)
            _, kind, oid = meta.decode().split()
            if kind == "blob":
                entries.append((oid, os.fsdecode(path)))
        if not entries:
            return []
        answer = self._git(["cat-file", "--batch-check=%(objectname)"],
                           input="".join(oid + "\n" for oid, _ in entries).encode())
        lines = answer.decode().splitlines()
        return [path for (oid, path), line in zip(entries, lines, strict=False)
                if line.endswith(" missing")]

    def checkout(self, tree: str, paths: list[str]) -> None:
        """Write these paths from tree into the worktree, modes and links included."""
        if not paths:
            return
        index = self.path / f"index-restore-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            self._git(["read-tree", tree], index=index)
            self._git(["checkout-index", "-f", "-z", "--stdin"], index=index,
                      input=b"\0".join(os.fsencode(p) for p in paths))
        finally:
            index.unlink(missing_ok=True)

    def tree_entries(self, tree: str) -> dict[str, str]:
        """path -> object id for every blob (files and symlinks) in a tree."""
        found = {}
        for raw in self._git(["ls-tree", "-r", "-z", tree]).split(b"\0"):
            if raw:
                meta, path = raw.split(b"\t", 1)
                _, kind, oid = meta.decode().split()
                if kind == "blob":
                    found[os.fsdecode(path)] = oid
        return found

    def blob_bytes(self, oid: str) -> bytes:
        return self._git(["cat-file", "blob", oid])

    def blob_of(self, tree: str, path: str) -> str | None:
        out = git(["rev-parse", "-q", "--verify", f"{tree}:{path}"], cwd=self.repo.root,
                  env=self._env(), check=False)
        return out.stdout.decode().strip() or None

    def head_tree(self, rev: str = "HEAD") -> str:
        """A tree from the user's repo (its refs, not the shadow's)."""
        env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_ENV}
        return git(["rev-parse", f"{rev}^{{tree}}"], cwd=self.repo.root,
                   env=env).stdout.decode().strip()


def _crowded_folders(untracked: list[str]) -> list[str]:
    """Folders holding more than DIR_LIMIT untracked files, counted through
    subfolders. Deepest first: a crowded subfolder is left out on its own, and
    its files no longer count toward the folders above it."""
    counts: dict[str, int] = {}
    for path in untracked:
        parts = path.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            folder = "/".join(parts[:depth])
            counts[folder] = counts.get(folder, 0) + 1
    crowded: list[str] = []
    for folder in sorted(counts, key=lambda f: -f.count("/")):
        if counts[folder] > DIR_LIMIT:
            crowded.append(folder)
            excess = counts[folder]
            parts = folder.split("/")
            for depth in range(1, len(parts)):
                counts["/".join(parts[:depth])] -= excess
    return [f for f in crowded if not any(f.startswith(c + "/") for c in crowded)]


def _crowded(folder: Path) -> bool:
    """Whether a listed folder still holds more than DIR_LIMIT files, through
    subfolders. Its files are excluded from git's scan while it is listed, so
    count on disk, and stop as soon as the answer is known."""
    seen = 0
    try:
        for _, _, files in os.walk(folder):
            seen += len(files)
            if seen > DIR_LIMIT:
                return True
    except OSError:
        return False
    return False


def _atomic_write(path: Path, data: bytes) -> None:
    """Write through a temp file and a rename, so another process reads the
    old content or the new, never half of each, and a failed write leaves the
    old content."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _too_big(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    return st.st_size > SIZE_LIMIT and not os.path.islink(path)
