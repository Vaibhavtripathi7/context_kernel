"""Render the ledger as `ack log`: one line per command, reads collapsed."""
from __future__ import annotations

import os
import time
from pathlib import Path

from ..text import sanitize
from .capture import _proc_start_time
from .store import CommandRow

_CMD_WIDTH = 28


def is_lost(row: CommandRow) -> bool:
    """A row still "running" whose ack process is gone (or whose PID was reused)."""
    if row.status != "running" or row.ack_pid is None:
        return False
    if Path("/proc").is_dir():
        if not Path(f"/proc/{row.ack_pid}").exists():
            return True
        start = _proc_start_time(row.ack_pid)
        return row.ack_pid_start is not None and start is not None and start != row.ack_pid_start
    try:
        os.kill(row.ack_pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _display(command_text: str) -> str:
    """One line, and an absolute program path shown by its name."""
    words = sanitize(command_text).split()
    if words and words[0].startswith("/"):
        words[0] = words[0].rsplit("/", 1)[-1]
    return " ".join(words)


def _status(row: CommandRow) -> str:
    if row.status == "running":
        return "lost" if is_lost(row) else "running"
    if row.kind == "test" and row.outcome:
        total = (row.tests_passed or 0) + (row.tests_failed or 0)
        if row.outcome == "pass" and row.tests_passed is not None:
            return f"pass {row.tests_passed}/{total}"
        if row.outcome == "fail" and row.tests_failed is not None:
            return f"fail {row.tests_failed}/{total}"
        return row.outcome
    if row.files_changed:
        noun = "file" if row.files_changed == 1 else "files"
        return f"{row.kind} {row.files_changed} {noun}"
    if row.exit_code:
        return f"exit {row.exit_code}"
    return ""


def _marks(rows: list[CommandRow]) -> dict[int, str]:
    marks: dict[int, str] = {}
    passed: set[str] = set()
    last_green = None
    for row in rows:
        if row.kind != "test" or not row.signature:
            continue
        if row.outcome == "pass":
            passed.add(row.signature)
            last_green = row.id
        elif row.outcome == "fail" and row.signature in passed:
            marks[row.id] = "regression"
    if last_green is not None:
        marks[last_green] = "last green"
    return marks


def render_log(
    rows: list[CommandRow],
    *,
    header: str,
    handles: dict[int, int] | None = None,
    expired: set[int] | None = None,
) -> str:
    """handles maps a command id to its first pruned log entry (the `ack #N`);
    expired holds ids whose snapshot was removed by `ack gc`."""
    handles, expired = handles or {}, expired or set()
    marks = _marks(rows)
    lines = [sanitize(header)]
    i = 0
    while i < len(rows):
        row = rows[i]
        clock = time.strftime("%H:%M", time.localtime(row.started_at))
        if row.kind == "read":
            j = i
            while j < len(rows) and rows[j].kind == "read":
                j += 1
            if j - i > 1:
                lines.append(f"{clock}  + {j - i} reads")
                i = j
                continue
        cmd = _display(row.command_text)
        if len(cmd) > _CMD_WIDTH:
            cmd = cmd[: _CMD_WIDTH - 2] + ".."
        took = f"{row.ended_at - row.started_at:.1f}s" if row.ended_at else ""
        extra = [m for m in (
            f"#{handles[row.id]}" if row.id in handles else "",
            marks.get(row.id, ""),
            "snapshot expired" if row.id in expired else "",
        ) if m]
        line = f"{clock}  {cmd:<{_CMD_WIDTH}}  {_status(row):<14} {took:>6}"
        lines.append((line + "   " + "  ".join(extra)).rstrip())
        i += 1
    return "\n".join(lines)
