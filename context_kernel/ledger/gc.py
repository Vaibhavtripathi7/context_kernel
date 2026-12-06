"""Retention: snapshots expire, the ledger stays.

`collect` deletes session chains older than `keep_days`, then the oldest
chains until a shadow repo is under `cap_bytes`, and marks their ledger rows
`expired` so `ack log` and restore can say so. A chain written to in the last
hour is never dropped by the cap: its session may be running.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

from .gitutil import GitError, git
from .snapshot import _safe_name
from .store import LedgerStore

DAY = 86400
ACTIVE = 3600
GC_INTERVAL = DAY
# Objects a snapshot is writing right now are referenced only by its private
# index, which git cannot see; a grace period keeps gc from pruning them.
PRUNE = "--prune=1.hour.ago"


def _size(path: Path) -> int:
    total = 0
    for folder, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(folder, name)).st_size
    return total


def _git(shadow: Path, args: list[str]) -> str:
    env = {**os.environ, "GIT_DIR": str(shadow)}
    for key in ("GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"):
        env.pop(key, None)
    return git(args, cwd=shadow, env=env, timeout=600).stdout.decode()


def collect(
    data_dir: Path,
    store: LedgerStore,
    *,
    now: float,
    keep_days: int = 14,
    cap_bytes: int = 2 * 1024**3,
) -> dict[str, int]:
    counts = {"shadows": 0, "expired": 0, "capped": 0, "errors": 0}
    for shadow in sorted((data_dir / "shadow").glob("*.git")):
        try:
            _collect_one(shadow, store, now, keep_days, cap_bytes, counts)
            counts["shadows"] += 1
        except (GitError, OSError):
            counts["errors"] += 1
    return counts


def _collect_one(shadow: Path, store: LedgerStore, now: float, keep_days: int,
                 cap_bytes: int, counts: dict[str, int]) -> None:
    repo_id = shadow.name.removesuffix(".git")
    owners = {_safe_name(sid): sid for sid in store.repo_sessions(repo_id)}
    chains = []
    for line in _git(shadow, ["for-each-ref", "--format=%(committerdate:unix) "
                              "%(refname:lstrip=2)", "refs/sessions"]).splitlines():
        when, _, name = line.partition(" ")
        chains.append((int(when), name))
    chains.sort()

    def drop(name: str) -> None:
        _git(shadow, ["update-ref", "-d", f"refs/sessions/{name}"])
        for leftover in (f"index-{name}", f"tip-{name}", f"hints-{name}.json"):
            (shadow / leftover).unlink(missing_ok=True)
        if name in owners:
            store.mark_expired(owners[name], repo_id)

    keep = []
    for stamp, name in chains:
        if stamp < now - keep_days * DAY:
            drop(name)
            counts["expired"] += 1
        else:
            keep.append((stamp, name))
    _git(shadow, ["gc", "-q", PRUNE])
    droppable = [name for stamp, name in keep if stamp < now - ACTIVE]
    while droppable and _size(shadow) > cap_bytes:
        drop(droppable.pop(0))
        counts["capped"] += 1
        _git(shadow, ["gc", "-q", PRUNE])


def _spawn(argv: list[str]) -> None:
    subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,  # noqa: S603
                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)


def maybe_collect_in_background(data_dir: Path, db_path: Path) -> None:
    """Start `ack gc --quiet` at most once a day, detached; never raises and
    never waits for it."""
    stamp = data_dir / "last-gc"
    try:
        if time.time() - stamp.stat().st_mtime < GC_INTERVAL:
            return
    except FileNotFoundError:
        pass
    except OSError:
        return
    try:
        # Claim the slot before starting anything, so concurrent commands
        # start one gc, not several.
        claim = stamp.with_name(f"last-gc.{os.getpid()}")
        claim.touch()
        os.replace(claim, stamp)
        _spawn([sys.executable, "-m", "context_kernel.cli", "gc", "--quiet", "--db",
                str(db_path)])
    except OSError:
        return
