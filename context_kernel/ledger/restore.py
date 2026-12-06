"""Put the worktree back to a snapshot, and say plainly what changed.

The rules that keep this safe:
- the current state is snapshotted first, so every restore can be undone;
- only paths that differ are written, never the whole tree;
- a file on disk that the undo snapshot does not cover is never overwritten;
- HEAD, branches, the user's index and ignored files are never touched;
- it refuses mid-merge or mid-rebase, across a branch switch (unless forced),
  and when any object it needs is missing.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..text import short_command
from .gitutil import GitError, RepoInfo, git
from .snapshot import Shadow
from .store import CommandRow, LedgerStore, covered, skipped_paths

LOCK_TIMEOUT = 2.0
_IN_PROGRESS = {
    "MERGE_HEAD": "a merge", "CHERRY_PICK_HEAD": "a cherry-pick", "REVERT_HEAD": "a revert",
    "rebase-merge": "a rebase", "rebase-apply": "a rebase or am", "BISECT_LOG": "a bisect",
}


class RestoreRefused(Exception):  # noqa: N818
    """Restore will not run; the message says why, for the person or agent."""


@dataclass
class RestoreResult:
    target:      CommandRow | None
    target_tree: str
    undo_tree:   str
    reverted:    list[str] = field(default_factory=list)
    added:       list[str] = field(default_factory=list)
    deleted:     list[str] = field(default_factory=list)
    skipped:     list[str] = field(default_factory=list)
    row_id:      int = 0


def _pick_green(rows: list[CommandRow]) -> CommandRow | None:
    passes = [r for r in rows if r.kind == "test" and r.outcome == "pass" and r.pre_tree
              and r.snapshot_note != "expired"]
    if not passes:
        return None
    fails = [r for r in rows if r.kind == "test" and r.outcome == "fail" and r.signature]
    if fails:
        same = [p for p in passes if p.signature == fails[-1].signature]
        if same:
            return same[-1]
    return passes[-1]


def find_target(
    store: LedgerStore,
    *,
    session_id: str,
    repo_id: str,
    last_green: bool,
    command_id: int | None,
    any_session: bool,
    branch: str | None = None,
) -> CommandRow:
    if command_id is not None:
        row = store.get(command_id)
        if row is None or row.repo_id != repo_id:
            raise RestoreRefused(f"no command #{command_id} in this repo")
        if row.snapshot_note == "expired":
            raise RestoreRefused(f"the snapshot for #{command_id} has expired (ack gc)")
        if not row.pre_tree:
            raise RestoreRefused(
                f"#{command_id} has no snapshot ({row.snapshot_note or 'none was taken'})")
        return row
    if not last_green:
        raise RestoreRefused("say what to restore: a command id, --last-green or --undo")
    repo_rows = store.repo_rows(repo_id)
    # Across sessions, a run on the branch you are on first: one from another
    # branch is refused by the branch check unless --force.
    same_branch = [r for r in repo_rows if branch and r.branch_at_start == branch]
    scopes = [same_branch, repo_rows] if any_session else [
        store.session_rows(session_id, repo_id), same_branch, repo_rows]
    for rows in scopes:
        found = _pick_green(rows)
        if found is not None:
            return found
    raise RestoreRefused("no passing test run with a snapshot in this repo")


@contextlib.contextmanager
def _locked(shadow: Shadow) -> Iterator[None]:
    shadow.path.mkdir(parents=True, exist_ok=True)
    with open(shadow.path / "restore.lock", "w") as handle:
        deadline = time.monotonic() + LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise RestoreRefused("another restore is running in this repo") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _is_ancestor(repo: RepoInfo, a: str, b: str) -> bool:
    out = git(["merge-base", "--is-ancestor", a, b], cwd=repo.root, check=False, timeout=10)
    return out.returncode == 0


def _check_state(repo: RepoInfo, target: CommandRow | None, force: bool) -> None:
    for name, what in _IN_PROGRESS.items():
        if (repo.git_dir / name).exists():
            raise RestoreRefused(f"{what} is in progress; finish or abort it first")
    if target is None or force:
        return
    then, now = target.branch_at_start, repo.branch
    if then and now and then != now:
        raise RestoreRefused(
            f"the snapshot is from branch {then!r} and you are on {now!r}; "
            "use --force to restore across branches")
    if (then is None or now is None) and target.head_at_start and repo.head \
            and not (_is_ancestor(repo, target.head_at_start, repo.head)
                     or _is_ancestor(repo, repo.head, target.head_at_start)):
        raise RestoreRefused("the snapshot is from another line of history (detached HEAD); "
                             "use --force to restore anyway")


def _remove(root: Path, rel: str) -> None:
    path = root / rel
    with contextlib.suppress(FileNotFoundError):
        if path.is_dir() and not path.is_symlink():
            return  # a directory now stands where the file was; leave it alone
        path.unlink()
    parent = path.parent
    while parent != root and parent.is_dir():
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def restore(
    *,
    store: LedgerStore,
    shadow: Shadow,
    repo: RepoInfo,
    session_id: str,
    target_tree: str,
    target: CommandRow | None,
    dry_run: bool,
    force: bool,
    label: str = "ack restore",
    skipped: list[str] | None = None,
    only: list[str] | None = None,
) -> RestoreResult:
    if os.environ.get("ACK_LEDGER_RESTORE") == "0" and label != "ack restore --undo":
        raise RestoreRefused("restore is disabled (ACK_LEDGER_RESTORE=0)")
    with _locked(shadow):
        _check_state(repo, target, force)
        undo = shadow.snapshot(session_id, timeout=30)
        if not undo.tree:
            raise RestoreRefused(f"could not snapshot the current files first ({undo.note})")
        changes = shadow.raw_diff(undo.tree, target_tree)
        if only is not None:
            changes = [c for c in changes if _within(c.path, only)]
        writes = [c for c in changes if c.status != "D" and c.mode != "160000"]
        gone = shadow.missing_objects([c.oid for c in writes])
        missing = sorted(c.path for c in writes if c.oid in gone)
        if missing:
            shown = ", ".join(missing[:8]) + (f" (+{len(missing) - 8} more)"
                                              if len(missing) > 8 else "")
            raise RestoreRefused(f"the snapshot is incomplete, these files are gone from it: "
                                 f"{shown}")
        result = RestoreResult(target=target, target_tree=target_tree, undo_tree=undo.tree)
        # Files the target snapshot left out for size are absent from it, not
        # deleted: never remove them.
        keep = skipped_paths(target) if skipped is None else skipped
        for change in changes:
            if change.status == "D":
                if covered(change.path, keep):
                    result.deleted.append(change.path)
                else:
                    result.skipped.append(change.path)
            elif change.status == "A":
                # A folder here may only hold paths this restore deletes; that
                # is checked again after the deletions.
                path = repo.root / change.path
                if os.path.lexists(path) and (path.is_symlink() or not path.is_dir()):
                    result.skipped.append(change.path)  # on disk, not in the undo point
                else:
                    result.added.append(change.path)
            else:
                result.reverted.append(change.path)
        for names in (result.reverted, result.added, result.deleted, result.skipped):
            names.sort()
        if dry_run:
            return result
        # The row carries the undo point, so it is written before the first
        # change: whatever happens next, `ack restore --undo` can find it.
        row_id = store.begin(session_id=session_id, cwd=str(repo.root), repo=repo,
                             command_text=label, kind="ack", signature=None,
                             ack_pid=os.getpid(), ack_pid_start=None)
        store.set_pre(row_id, undo.tree,
                      "skipped_size:" + json.dumps(list(undo.skipped)) if undo.skipped else None)
        result.row_id = row_id
        try:
            for rel in result.deleted:
                _remove(repo.root, rel)
            for rel in list(result.added):
                if _occupied(repo.root / rel):  # a folder that held files we keep
                    result.added.remove(rel)
                    result.skipped.append(rel)
            chosen = set(result.reverted + result.added)
            shadow.checkout_entries([c for c in writes if c.path in chosen])
        except (GitError, OSError) as exc:
            back = _rollback(shadow, repo, undo.tree, target_tree, result)
            store.finish(row_id, exit_code=1, status="done", outcome=None, tests_passed=None,
                         tests_failed=None, outcome_source=None, post_tree=None,
                         files_changed=None, note="failed")
            first = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
            state = ("the files are back as they were" if back
                     else "some files may be half restored; run ack restore --undo")
            raise RestoreRefused(f"restore failed partway ({first}); {state} "
                                 f"(undo point kept: ack restore --undo)") from None
        # Record the files as they are now, not the target: a partial restore
        # (--only) leaves other files as they were, and undo must too.
        after = shadow.snapshot(session_id, timeout=30)
        store.finish(row_id, exit_code=0, status="done", outcome=None, tests_passed=None,
                     tests_failed=None, outcome_source=None,
                     post_tree=after.tree or target_tree,
                     files_changed=len(result.reverted) + len(result.added)
                     + len(result.deleted), note=None)
        return result


def _occupied(path: Path) -> bool:
    """Something on disk that restore must not write over: a file, a link, or
    a folder that still has anything in it."""
    if path.is_symlink() or path.is_file():
        return True
    if path.is_dir():
        return any(path.iterdir())
    return os.path.lexists(path)


def _rollback(shadow: Shadow, repo: RepoInfo, undo_tree: str, target_tree: str,
              result: RestoreResult) -> bool:
    """Best effort: put every path this restore may have touched back to the
    undo point. True when every path made it."""
    ok = True
    for rel in result.added:
        try:
            _remove(repo.root, rel)
        except OSError:
            ok = False
    for entry in shadow.raw_diff(target_tree, undo_tree):
        if entry.status == "D" or entry.mode == "160000":
            continue
        try:
            shadow.checkout_entries([entry])
        except (GitError, OSError):
            ok = False
    return ok


def _within(path: str, only: list[str]) -> bool:
    return any(path == p.rstrip("/") or path.startswith(p.rstrip("/") + "/") for p in only)


def undo_last(store: LedgerStore, shadow: Shadow, repo: RepoInfo, session_id: str,
              *, dry_run: bool = False) -> RestoreResult:
    """Undo the newest restore in this session: put back the files it changed,
    as they were just before it. Work done since on other files stays."""
    for row in reversed(store.session_rows(session_id)):
        if row.kind == "ack" and row.command_text.startswith("ack restore") and row.pre_tree:
            # A restore that finished recorded what it wrote (post_tree); one
            # that failed partway goes back to its whole undo point.
            touched = ([c.path for c in shadow.diff(row.pre_tree, row.post_tree)]
                       if row.post_tree else None)
            return restore(store=store, shadow=shadow, repo=repo, session_id=session_id,
                           target_tree=row.pre_tree, target=None, dry_run=dry_run,
                           force=True, label="ack restore --undo",
                           skipped=skipped_paths(row), only=touched)
    raise RestoreRefused("there is no restore to undo in this session")


def _names(paths: list[str], limit: int = 8) -> str:
    shown = ", ".join(" ".join(p.split()) for p in paths[:limit])
    return shown + (f", +{len(paths) - limit} more" if len(paths) > limit else "")


def _clock(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def render_note(
    result: RestoreResult,
    *,
    rows_since: list[CommandRow],
    head_then: str | None,
    head_now: str | None,
    other_sessions: list[str],
    dry_run: bool = False,
    undo_cmd: str = "ack restore --undo",
) -> str:
    """The plain facts an agent needs after a restore. No advice."""
    count = len(result.reverted) + len(result.added) + len(result.deleted)
    files = f"{count} file" + ("" if count == 1 else "s")
    target = result.target
    verb = "would restore" if dry_run else "restored"
    if target is None:
        first = f"ack: {verb} {files} to how they were before the last restore."
        when = None
    else:
        when = _clock(target.started_at)
        cmd = short_command(target.command_text)
        first = f"ack: {verb} {files} to {when}, before `{cmd}`"
        if target.kind == "test" and target.outcome == "pass":
            total = (target.tests_passed or 0) + (target.tests_failed or 0)
            first += f" passed ({target.tests_passed}/{total})" if target.tests_passed \
                is not None else " passed"
        first += "."
    lines = [first]
    for label, paths in (("reverted", result.reverted), ("re-added", result.added),
                         ("deleted", result.deleted)):
        if paths:
            lines.append(f"  {label:<9} {_names(paths)}")
    if result.skipped:
        lines.append(f"  skipped   {_names(result.skipped)} (not covered by the snapshot, "
                     "left as is)")
    if dry_run:
        return "\n".join(lines)
    if when and count:
        lines.append(f"Commands after {when} no longer describe these files.")
    not_undone = []
    if head_then and head_now and head_then != head_now:
        not_undone.append(f"commits made since (HEAD moved {head_then[:7]} -> {head_now[:7]})")
    outside = [r for r in rows_since if r.kind in ("install", "network")]
    if outside:
        items = ", ".join(f"{short_command(r.command_text)} at {_clock(r.started_at)}"
                          for r in outside[:3])
        more = f", +{len(outside) - 3} more" if len(outside) > 3 else ""
        not_undone.append(f"anything outside this repo ({items}{more})")
    if not_undone:
        lines.append("Not undone: " + ", ".join(not_undone) + ".")
    if other_sessions:
        lines.append("Other sessions ran commands here since then: "
                     + ", ".join(s[:8] for s in other_sessions) + ".")
    lines.append(f"Undo: {undo_cmd}")
    return "\n".join(lines)
