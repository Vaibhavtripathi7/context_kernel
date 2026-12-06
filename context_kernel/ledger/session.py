"""Which session a command belongs to.

Claude names its session. Anything else run through `ack exec` can name one
with ACK_SESSION; otherwise commands in the same worktree within 30 minutes of
each other share one, so `ack log` and `--last-green` still make sense.
"""
from __future__ import annotations

from collections.abc import Mapping

from ..memory.storage import StorageEngine
from .store import LedgerStore

WORKTREE_WINDOW = 30 * 60
WORKTREE_AGENT = "exec"


def resolve_session(
    *,
    explicit: str | None,
    env: Mapping[str, str],
    store: LedgerStore,
    storage: StorageEngine,
    repo_id: str | None,
    agent: str,
    now: float,
) -> str:
    named = explicit or env.get("CLAUDE_CODE_SESSION_ID") or env.get("ACK_SESSION")
    if named:
        storage.ensure_session(named, agent)
        return named
    recent = store.recent_session(repo_id, now - WORKTREE_WINDOW, agent=WORKTREE_AGENT)
    if recent:
        return recent
    return storage.create_session(WORKTREE_AGENT).session_id
