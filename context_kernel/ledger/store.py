"""The commands ledger: one row per agent command, chained by hash per session.

A row is inserted when the command starts (status "running") and finalised
when it ends. Finalising assigns the row its place in the session's chain:
row_hash = sha256(prev_hash + canonical JSON of the row), so an edited row,
or a row removed from the middle, shows up in verify_chain().
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, fields
from typing import Any

from ..memory.storage import StorageEngine
from .gitutil import RepoInfo, repo_id

_HASHED = (
    "id", "session_id", "seq", "started_at", "ended_at", "cwd", "repo_id", "head_at_start",
    "command_text", "kind", "exit_code", "outcome", "tests_passed", "tests_failed",
    "pre_tree", "post_tree", "chain_pos",
)


def is_restore(row: CommandRow) -> bool:
    """A restore's own row, which holds its undo point. The `ack restore` an agent
    types also gets a row from `ack exec`, with no snapshot; that one is not it."""
    return row.kind == "ack" and row.command_text.startswith("ack restore") \
        and bool(row.pre_tree)


def skipped_paths(row: CommandRow | None) -> list[str]:
    """Paths (folders end in /) the row's snapshot left out for size."""
    note = (row.snapshot_note if row else None) or ""
    if not note.startswith("skipped_size:"):
        return []
    try:
        return [str(p) for p in json.loads(note.split(":", 1)[1])]
    except ValueError:
        return []


def covered(path: str, skipped: list[str]) -> bool:
    """Whether a snapshot that skipped these paths holds this one."""
    return not any(path == s or (s.endswith("/") and path.startswith(s)) for s in skipped)


@dataclass
class CommandRow:
    id:              int
    session_id:      str
    seq:             int
    started_at:      float
    ended_at:        float | None
    cwd:             str
    repo_root:       str | None
    repo_id:         str | None
    head_at_start:   str | None
    branch_at_start: str | None
    command_text:    str
    kind:            str
    signature:       str | None
    status:          str
    exit_code:       int | None
    outcome:         str | None
    tests_passed:    int | None
    tests_failed:    int | None
    outcome_source:  str | None
    pre_tree:        str | None
    post_tree:       str | None
    snapshot_note:   str | None
    files_changed:   int | None
    ack_pid:         int | None
    ack_pid_start:   int | None
    chain_pos:       int | None
    prev_hash:       str | None
    row_hash:        str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> CommandRow:  # noqa: ANN102
        return cls(**{f.name: row[f.name] for f in fields(cls)})

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def row_digest(prev_hash: str | None, row: dict[str, Any]) -> str:
    canonical = json.dumps({k: row[k] for k in _HASHED}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(((prev_hash or "") + canonical).encode()).hexdigest()


class LedgerStore:
    def __init__(self, storage: StorageEngine) -> None:
        self.storage = storage

    def begin(
        self,
        *,
        session_id: str,
        cwd: str,
        repo: RepoInfo | None,
        command_text: str,
        kind: str,
        signature: str | None,
        ack_pid: int,
        ack_pid_start: int | None,
    ) -> int:
        with self.storage.transaction() as db:
            seq = db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM commands WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            cur = db.execute(
                """INSERT INTO commands (session_id, seq, started_at, cwd, repo_root, repo_id,
                       head_at_start, branch_at_start, command_text, kind, signature, status,
                       ack_pid, ack_pid_start)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,'running',?,?)""",
                (
                    session_id, seq, time.time(), cwd,
                    str(repo.root) if repo else None,
                    repo_id(repo.root) if repo else None,
                    repo.head if repo else None,
                    repo.branch if repo else None,
                    command_text, kind, signature, ack_pid, ack_pid_start,
                ),
            )
            return int(cur.lastrowid)  # type: ignore[arg-type]

    def repo_sessions(self, repo_id: str) -> list[str]:
        return [r[0] for r in self.storage.conn.execute(
            "SELECT DISTINCT session_id FROM commands WHERE repo_id = ?", (repo_id,))]

    def mark_expired(self, session_id: str, repo_id: str) -> int:
        """Mark this session's rows as expired after gc removed their snapshots.
        The mark is not part of the row hash, so the chain still verifies."""
        with self.storage.transaction() as db:
            return db.execute(
                "UPDATE commands SET snapshot_note = 'expired' WHERE session_id = ? "
                "AND repo_id = ? AND (pre_tree IS NOT NULL OR post_tree IS NOT NULL)",
                (session_id, repo_id)).rowcount

    def set_pre(self, row_id: int, tree: str | None, note: str | None) -> None:
        with self.storage.transaction() as db:
            db.execute("UPDATE commands SET pre_tree = ?, snapshot_note = ? WHERE id = ?",
                       (tree, note, row_id))

    def finish(
        self,
        row_id: int,
        *,
        exit_code: int | None,
        status: str,
        outcome: str | None,
        tests_passed: int | None,
        tests_failed: int | None,
        outcome_source: str | None,
        post_tree: str | None,
        files_changed: int | None,
        note: str | None,
    ) -> CommandRow:
        with self.storage.transaction() as db:
            row = db.execute("SELECT * FROM commands WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise KeyError(row_id)
            last = db.execute(
                """SELECT chain_pos, row_hash FROM commands
                   WHERE session_id = ? AND chain_pos IS NOT NULL
                   ORDER BY chain_pos DESC LIMIT 1""",
                (row["session_id"],),
            ).fetchone()
            values = dict(row)
            values.update(
                ended_at=time.time(), exit_code=exit_code, status=status, outcome=outcome,
                tests_passed=tests_passed, tests_failed=tests_failed,
                outcome_source=outcome_source, post_tree=post_tree,
                files_changed=files_changed,
                snapshot_note=note if note is not None else row["snapshot_note"],
                chain_pos=(last["chain_pos"] + 1) if last else 1,
                prev_hash=last["row_hash"] if last else None,
            )
            values["row_hash"] = row_digest(values["prev_hash"], values)
            db.execute(
                """UPDATE commands SET ended_at=:ended_at, exit_code=:exit_code, status=:status,
                       outcome=:outcome, tests_passed=:tests_passed, tests_failed=:tests_failed,
                       outcome_source=:outcome_source, post_tree=:post_tree,
                       files_changed=:files_changed, snapshot_note=:snapshot_note,
                       chain_pos=:chain_pos, prev_hash=:prev_hash, row_hash=:row_hash
                   WHERE id=:id""",
                values,
            )
            return CommandRow(**{f.name: values[f.name] for f in fields(CommandRow)})

    def get(self, row_id: int) -> CommandRow | None:
        row = self.storage.conn.execute("SELECT * FROM commands WHERE id = ?",
                                        (row_id,)).fetchone()
        return CommandRow.from_row(row) if row else None

    def session_rows(self, session_id: str, repo_id: str | None = None) -> list[CommandRow]:
        sql, args = "SELECT * FROM commands WHERE session_id = ?", [session_id]
        if repo_id is not None:
            sql += " AND repo_id = ?"
            args.append(repo_id)
        return [CommandRow.from_row(r)
                for r in self.storage.conn.execute(sql + " ORDER BY seq", args)]

    def repo_rows(self, repo_id: str, since: float | None = None) -> list[CommandRow]:
        return [
            CommandRow.from_row(r)
            for r in self.storage.conn.execute(
                "SELECT * FROM commands WHERE repo_id = ? AND started_at >= ? "
                "ORDER BY started_at, id",
                (repo_id, since or 0.0),
            )
        ]

    def recent_session(
        self, repo_id: str | None, since: float, agent: str | None = None
    ) -> str | None:
        """The newest session with a command in this repo since `since`,
        optionally only sessions started by `agent`."""
        if repo_id is None:
            return None
        sql = ("SELECT c.session_id FROM commands c JOIN sessions s USING (session_id) "
               "WHERE c.repo_id = ? AND c.started_at >= ?")
        args: list[object] = [repo_id, since]
        if agent is not None:
            sql += " AND s.agent_command = ?"
            args.append(agent)
        row = self.storage.conn.execute(
            sql + " ORDER BY c.started_at DESC LIMIT 1", args
        ).fetchone()
        return row[0] if row else None

    def snapshot_failures(self, session_id: str, repo_id: str) -> int:
        """Snapshots in this session that timed out or failed."""
        return int(self.storage.conn.execute(
            "SELECT COUNT(*) FROM commands WHERE session_id = ? AND repo_id = ? "
            "AND (snapshot_note = 'timeout' OR snapshot_note LIKE 'error%')",
            (session_id, repo_id),
        ).fetchone()[0])

    def verify_chain(self, session_id: str) -> tuple[bool, int, str | None]:
        """(ok, rows checked, head hash) for the session's finalised rows."""
        prev: str | None = None
        checked = 0
        expected_pos = 1
        for row in self.storage.conn.execute(
            "SELECT * FROM commands WHERE session_id = ? AND chain_pos IS NOT NULL "
            "ORDER BY chain_pos",
            (session_id,),
        ):
            checked += 1
            values = dict(row)
            if (values["chain_pos"] != expected_pos or values["prev_hash"] != prev
                    or row_digest(prev, values) != values["row_hash"]):
                return False, checked, prev
            prev = values["row_hash"]
            expected_pos += 1
        return True, checked, prev
