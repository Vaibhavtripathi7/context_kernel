"""One line for the agent when a test that passed earlier now fails.

It names the last green run and what changed since, from the snapshots, and
how to go back. It is shown once per regression, so it never nags.
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

from ..text import short_command
from .snapshot import Shadow, _safe_name
from .store import CommandRow, LedgerStore

MAX_NAMES = 5


def _shown_path(shadow: Shadow, session_id: str) -> Path:
    return shadow.path / f"hints-{_safe_name(session_id)}.json"


def load_shown(shadow: Shadow, session_id: str) -> set[tuple[str, int]]:
    try:
        data = json.loads(_shown_path(shadow, session_id).read_text())
        return {(str(sig), int(rid)) for sig, rid in data}
    except (OSError, ValueError, TypeError):
        return set()


def save_shown(shadow: Shadow, session_id: str, shown: set[tuple[str, int]]) -> None:
    with contextlib.suppress(OSError):
        _shown_path(shadow, session_id).write_text(json.dumps(sorted(shown)))


def regression_hint(
    store: LedgerStore,
    shadow: Shadow | None,
    row: CommandRow,
    shown: set[tuple[str, int]],
    restore_cmd: str = "ack restore --last-green",
) -> str | None:
    """The hint text, or None. Adds the pair it reports to `shown`."""
    if row.kind != "test" or row.outcome != "fail" or not row.signature or shadow is None:
        return None
    rows = store.session_rows(row.session_id, row.repo_id)
    greens = [r for r in rows
              if r.id != row.id and r.started_at <= row.started_at and r.outcome == "pass"
              and r.signature == row.signature and r.pre_tree]
    if not greens:
        return None
    green = greens[-1]
    key = (row.signature, green.id)
    if key in shown:
        return None
    shown.add(key)
    when = time.strftime("%H:%M", time.localtime(green.started_at))
    failing = f" ({row.tests_failed} failing)" if row.tests_failed else ""
    first = f"ack: `{short_command(row.signature)}` passed at {when} and fails now{failing}."
    if row.pre_tree and green.pre_tree:
        changed = [c.path for c in shadow.diff(green.pre_tree, row.pre_tree)]
    else:
        changed = []
    if not changed:
        second = "No files changed since that run."
    else:
        names = ", ".join(" ".join(p.split()) for p in changed[:MAX_NAMES])
        count = f" ({len(changed)} files)" if len(changed) > MAX_NAMES else ""
        second = f"Changed since: {names}{count}."
    only = _only_in_snapshot(shadow, green.pre_tree or "", changed) if changed else []
    if only:
        names = ", ".join(" ".join(p.split()) for p in only[:MAX_NAMES])
        more = f" (+{len(only) - MAX_NAMES} more)" if len(only) > MAX_NAMES else ""
        second += f" In no commit, only in that snapshot: {names}{more}."
    # Dependencies live in folders ACK does not snapshot (venvs, node_modules);
    # the ledger knows every install command, which says they changed.
    installs = [short_command(r.command_text) for r in rows
                if r.kind == "install" and green.started_at < r.started_at < row.started_at]
    if installs:
        more = f" (+{len(installs) - MAX_NAMES} more)" if len(installs) > MAX_NAMES else ""
        second += f" Installed since: {'; '.join(installs[:MAX_NAMES])}{more}."
    return f"{first}\n     {second} Go back: {restore_cmd}\n"


def _only_in_snapshot(shadow: Shadow, green_tree: str, changed: list[str]) -> list[str]:
    """Changed files whose passing version differs from HEAD: uncommitted work
    that `git restore` cannot bring back."""
    try:
        head = shadow.head_tree("HEAD")
    except Exception:  # noqa: BLE001 (unborn HEAD: every file is uncommitted)
        return changed
    wanted = set(changed)
    return sorted(c.path for c in shadow.diff(head, green_tree)
                  if c.status != "D" and c.path in wanted)
