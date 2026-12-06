"""One line for the agent when a git command throws away uncommitted work.

Agents reach for `git restore`, `git checkout -- .` or `git reset --hard`
before they run any test, so the regression hint comes too late to say that
the work they just discarded was in no commit. The snapshots taken before and
after the command already hold the answer: this names what was lost and the
command that brings it back.
"""
from __future__ import annotations

import shlex

from .commands import runs_git_stash
from .snapshot import Shadow
from .store import CommandRow

MAX_NAMES = 5
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def discarded(shadow: Shadow, row: CommandRow) -> list[str]:
    """Paths whose content before the command is in no commit and nowhere on
    disk after it."""
    if row.kind != "vcs" or not (row.pre_tree and row.post_tree) \
            or row.pre_tree == row.post_tree or runs_git_stash(row.command_text):
        return []
    old_head = shadow.head_tree(row.head_at_start) if row.head_at_start else EMPTY_TREE
    # What the work was before the command: every path where the snapshot
    # differs from the commit it sat on, with the snapshot's content.
    work = {c.path: c.oid for c in shadow.raw_diff(old_head, row.pre_tree)
            if c.status != "D" and c.mode != "160000"}
    if not work:
        return []
    after = shadow.raw_diff(row.pre_tree, row.post_tree)
    on_disk_now = {c.oid for c in after if c.status != "D"}
    gone = [c.path for c in after if c.path in work and work[c.path] not in on_disk_now]
    if not gone:
        return []
    try:
        new_head = shadow.head_tree()
    except Exception:  # noqa: BLE001  (unborn HEAD)
        new_head = EMPTY_TREE
    if new_head != old_head:
        gone = [p for p in gone if shadow.blob_of(new_head, p) != work[p]]
    return sorted(gone)


def discard_note(paths: list[str], row_id: int, restore_cmd: str) -> str:
    names = ", ".join(paths[:MAX_NAMES])
    more = f" (+{len(paths) - MAX_NAMES} more)" if len(paths) > MAX_NAMES else ""
    files = "1 file" if len(paths) == 1 else f"{len(paths)} files"
    back = restore_cmd.replace("--last-green", str(row_id), 1)
    if len(paths) <= MAX_NAMES:
        # Only the lost files, so following this cannot undo later work.
        back += "".join(f" --only {shlex.quote(p)}" for p in paths)
    return (f"ack: this discarded uncommitted work in {files} that no commit has: "
            f"{names}{more}.\n     It was saved just before. Bring it back: {back}\n")
