"""Glue between `ack exec` and the ledger.

Everything here is best effort. start() returns None and finish() returns
nothing extra if anything goes wrong, so the agent's command always runs and
keeps its exit code.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..memory.storage import StorageEngine
from .commands import SNAPSHOT, classify, leading_cd, signature
from .discard import discard_note, discarded
from .gc import maybe_collect_in_background
from .gitutil import RepoInfo, repo_id, repo_info
from .hint import load_shown, regression_hint, save_shown
from .outcome import decide
from .redact import redact_secrets
from .session import resolve_session
from .snapshot import Shadow, SnapResult
from .store import CommandRow, LedgerStore

BREAKER_FAILURES = 2
BREAKER_NOTICE = (b"ack: snapshots are off in this repo for this session"
                  b" (too slow or failing)\n")


def _note(res: SnapResult) -> str | None:
    if res.note:
        return res.note
    if res.skipped:
        return "skipped_size:" + json.dumps(list(res.skipped))[:2000]
    return None


def find_root(start: Path) -> Path | None:
    """The nearest directory holding .git, without running git. Used for read
    commands, which must stay cheap."""
    path = start.resolve()
    for candidate in (path, *path.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _proc_start_time(pid: int) -> int | None:
    """Field 22 of /proc/<pid>/stat, the process start time in clock ticks."""
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
        return int(data[data.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _workdir(cwd: Path, command_text: str) -> Path:
    target = leading_cd(command_text)
    if target:
        candidate = (cwd / os.path.expanduser(target)).resolve()
        if candidate.is_dir():
            return candidate
    return cwd


@dataclass
class CommandCapture:
    store:        LedgerStore
    row_id:       int
    session_id:   str
    command_text: str
    kind:         str
    repo:         RepoInfo | None
    data_dir:     Path
    pre_tree:     str | None = None
    snapping:     bool = False
    was_open:     bool = False
    restore_cmd:  str = "ack restore --last-green"

    @classmethod
    def start(
        cls,  # noqa: ANN102
        *,
        storage: StorageEngine,
        explicit_session: str | None,
        env: Mapping[str, str],
        cwd: Path,
        command_text: str,
        data_dir: Path,
        agent: str,
    ) -> CommandCapture | None:
        try:
            store = LedgerStore(storage)
            kind = classify(command_text)
            workdir = _workdir(cwd, command_text)
            repo: RepoInfo | None = None
            if kind == "read":
                root = find_root(workdir)
                rid = repo_id(root) if root else None
            else:
                repo = repo_info(workdir)
                rid = repo_id(repo.root) if repo else None
            session_id = resolve_session(
                explicit=explicit_session, env=env, store=store, storage=storage,
                repo_id=rid, agent=agent, now=time.time(),
            )
            if kind == "read" and rid is not None and root is not None:
                repo = RepoInfo(root=root, git_dir=root / ".git", common_dir=root / ".git",
                                head=None, branch=None)
            text = redact_secrets(command_text)
            row_id = store.begin(
                session_id=session_id, cwd=str(workdir), repo=repo, command_text=text,
                kind=kind, signature=signature(text) if kind == "test" else None,
                ack_pid=os.getpid(), ack_pid_start=_proc_start_time(os.getpid()),
            )
        except Exception:  # noqa: BLE001
            return None
        cap = cls(store=store, row_id=row_id, session_id=session_id, command_text=text,
                  kind=kind, repo=repo, data_dir=data_dir)
        cap._pre_snapshot()
        if cap.snapping:
            maybe_collect_in_background(data_dir, storage.db_path)
        return cap

    @property
    def shadow(self) -> Shadow | None:
        return Shadow(self.data_dir, self.repo) if self.repo else None

    def _breaker_open(self) -> bool:
        rid = repo_id(self.repo.root) if self.repo else None
        return (rid is not None
                and self.store.snapshot_failures(self.session_id, rid) >= BREAKER_FAILURES)

    def _pre_snapshot(self) -> None:
        try:
            if not SNAPSHOT[self.kind][0]:
                return
            self.was_open = self._breaker_open()
            if self.repo is None:
                self.store.set_pre(self.row_id, None, "not_git")
            elif self.was_open:
                self.store.set_pre(self.row_id, None, "disabled")
            else:
                self.snapping = True
                res = self.shadow.snapshot(self.session_id)  # type: ignore[union-attr]
                self.pre_tree = res.tree
                self.store.set_pre(self.row_id, res.tree, _note(res))
        except Exception:  # noqa: BLE001
            pass

    def _post_snapshot(self) -> tuple[str | None, int | None, str | None]:
        """(post tree, files changed, note) for kinds that snapshot afterwards."""
        if not (self.snapping and SNAPSHOT[self.kind][1]) or self._breaker_open():
            return None, None, None
        res = self.shadow.snapshot(self.session_id)  # type: ignore[union-attr]
        changed = None
        if res.tree and self.pre_tree:
            changed = len(self.shadow.diff(self.pre_tree, res.tree))  # type: ignore[union-attr]
        return res.tree, changed, "timeout" if res.note == "timeout" else None

    def finish(self, exit_code: int, tail: bytes) -> bytes:
        """Finalise the row. Returns text to append to the command's output."""
        try:
            post_tree, changed, note = self._post_snapshot()
            outcome = decide(self.command_text, self.kind, exit_code, tail)
            row = self.store.finish(
                self.row_id, exit_code=exit_code, status="done",
                outcome=outcome.outcome if outcome else None,
                tests_passed=outcome.passed if outcome else None,
                tests_failed=outcome.failed if outcome else None,
                outcome_source=outcome.source if outcome else None,
                post_tree=post_tree, files_changed=changed, note=note,
            )
            extra = b""
            if self.snapping and not self.was_open and self._breaker_open():
                extra += BREAKER_NOTICE
            extra += self._hint(row)
            extra += self._discard_note(row)
        except Exception:  # noqa: BLE001
            return b""
        return extra

    def _discard_note(self, row: CommandRow) -> bytes:
        shadow = self.shadow
        if shadow is None or os.environ.get("ACK_LEDGER_RESTORE") == "0":
            return b""
        paths = discarded(shadow, row)
        return discard_note(paths, row.id, self.restore_cmd).encode() if paths else b""

    def _hint(self, row: CommandRow) -> bytes:
        shadow = self.shadow
        if shadow is None or row.outcome != "fail" or os.environ.get("ACK_LEDGER_RESTORE") == "0":
            return b""
        shown = load_shown(shadow, self.session_id)
        text = regression_hint(self.store, shadow, row, shown, self.restore_cmd)
        if text is None:
            return b""
        save_shown(shadow, self.session_id, shown)
        return text.encode()
