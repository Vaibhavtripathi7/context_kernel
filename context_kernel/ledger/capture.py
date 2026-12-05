"""Glue between `ack exec` and the ledger.

Everything here is best effort. start() returns None and finish() returns
nothing extra if anything goes wrong, so the agent's command always runs and
keeps its exit code.
"""
from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..memory.storage import StorageEngine
from .commands import classify, leading_cd, signature
from .gitutil import RepoInfo, repo_id, repo_info
from .outcome import decide
from .redact import redact_secrets
from .session import resolve_session
from .store import LedgerStore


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
        return cls(store=store, row_id=row_id, session_id=session_id, command_text=text,
                   kind=kind, repo=repo, data_dir=data_dir)

    def finish(self, exit_code: int, tail: bytes) -> bytes:
        """Finalise the row. Returns text to append to the command's output."""
        try:
            outcome = decide(self.command_text, self.kind, exit_code, tail)
            self.store.finish(
                self.row_id, exit_code=exit_code, status="done",
                outcome=outcome.outcome if outcome else None,
                tests_passed=outcome.passed if outcome else None,
                tests_failed=outcome.failed if outcome else None,
                outcome_source=outcome.source if outcome else None,
                post_tree=None, files_changed=None, note=None,
            )
        except Exception:  # noqa: BLE001
            return b""
        return b""
