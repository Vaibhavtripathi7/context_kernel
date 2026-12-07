"""A receipt for a branch: was this exact code tested, and how did it get there?

The verdict is decided by content, not ancestry: the tree of the head commit
is compared with the trees ACK snapshotted before each full passing test run,
so an amend, squash or rebase that kept the files keeps the verdict. A receipt
holds command lines, outcomes and counts, never command output, and every
command line goes through the export redactor.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..text import short_command
from .commands import is_full_run
from .gitutil import RepoInfo, git, repo_id
from .redact import redact_export
from .snapshot import Shadow
from .store import CommandRow, LedgerStore, covered, is_restore, skipped_paths

Verdict = Literal["tested_as_committed", "changed_after_pass", "mixed", "no_pass", "unknown"]

MARKER = "ack-receipt:v1"
NORMALISE_LIMIT = 500
_USER_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                  "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR")


@dataclass
class Receipt:
    repo:              str
    branch:            str | None
    head:              str
    head_tree:         str
    base:              str | None = None
    version:           int = 1
    sessions:          list[str] = field(default_factory=list)
    commands:          int = 0
    started:           float = 0.0
    ended:             float = 0.0
    verdict:           Verdict = "no_pass"
    green:             dict[str, Any] | None = None
    changed_after:     list[str] = field(default_factory=list)
    untracked_at_test: list[str] = field(default_factory=list)
    partial_passes:    list[str] = field(default_factory=list)
    failing_runs:      int = 0
    restores:          int = 0
    outside_repo:      list[str] = field(default_factory=list)
    not_covered:       list[str] = field(default_factory=list)
    chain:             dict[str, dict[str, Any]] = field(default_factory=dict)


def load_suites(repo_root: Path) -> list[str]:
    """`[receipt] suites = [...]` from `.ack.toml`: commands that count as a
    full run even though they look narrow."""
    path = repo_root / ".ack.toml"
    try:
        text = path.read_text()
    except OSError:
        return []
    try:
        suites = _toml_suites(text)
    except (ValueError, SyntaxError):
        return []
    return [str(s) for s in suites] if isinstance(suites, list) else []


def _toml_suites(text: str) -> object:
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(text).get("receipt", {}).get("suites", [])
    return _suites_line(text)


def _suites_line(text: str) -> object:
    """Python 3.10 has no tomllib: read the one-line `suites = [...]` under
    `[receipt]`, which is all load_suites needs."""
    section = ""
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("["):
            section = line.strip("[] ")
        elif section == "receipt" and line.startswith("suites") and "=" in line:
            return ast.literal_eval(line.split("=", 1)[1].strip())
    return []


def _user_git(repo: RepoInfo, args: list[str], data: bytes | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _USER_ENV_DROP}
    return git(args, cwd=repo.root, env=env, input=data, timeout=30).stdout.decode()


def _entries(shadow: Shadow, tree: str, cache: dict[str, dict[str, str]]) -> dict[str, str]:
    """path -> object id for every blob (and symlink) in a tree."""
    if tree not in cache:
        cache[tree] = shadow.tree_entries(tree)
    return cache[tree]


def _differences(shadow: Shadow, repo: RepoInfo, head: dict[str, str], green: dict[str, str],
                 skipped: list[str]) -> list[str]:
    """Paths of the head commit whose content the green snapshot did not have.
    A blob mismatch is checked again after normalising the snapshot's bytes with
    the repo's own attributes, which absorbs line-ending conversion."""
    differ = [p for p, oid in head.items() if covered(p, skipped) and green.get(p) != oid]
    if len(differ) > NORMALISE_LIMIT:
        return sorted(differ)
    still = []
    for path in differ:
        if path not in green:
            still.append(path)
            continue
        data = shadow.blob_bytes(green[path])
        normal = _user_git(repo, ["hash-object", f"--path={path}", "--stdin"], data).strip()
        if normal != head[path]:
            still.append(path)
    return sorted(still)


def _members(rows: list[CommandRow], repo: RepoInfo, base: str | None, session: str | None,
             since: float | None) -> list[CommandRow]:
    if session is not None:
        return [r for r in rows if r.session_id == session]
    if since is not None:
        return [r for r in rows if r.started_at >= since]
    start = 0.0
    if base:
        start = float(_user_git(repo, ["show", "-s", "--format=%ct", base]).strip() or 0)
    return [r for r, branch in _with_branch(rows)
            if branch == repo.branch and r.started_at >= start]


def _with_branch(rows: list[CommandRow]) -> list[tuple[CommandRow, str | None]]:
    """Each row with the branch it ran on. Reads skip the git lookups and store
    none; a read cannot move HEAD, so it ran on the branch of the command before
    it in the same session."""
    last: dict[str, str | None] = {}
    out = []
    for r in rows:
        if r.branch_at_start is not None or r.kind != "read":
            last[r.session_id] = r.branch_at_start
        out.append((r, last.get(r.session_id)))
    return out


def _clock(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def build_receipt(
    store: LedgerStore,
    shadow: Shadow,
    repo: RepoInfo,
    *,
    base: str | None,
    head: str = "HEAD",
    session: str | None = None,
    since: float | None = None,
    suites: list[str] | None = None,
) -> Receipt:
    home = Path.home()
    suites = suites or []
    head_commit = _user_git(repo, ["rev-parse", head]).strip()
    head_tree = _user_git(repo, ["rev-parse", f"{head}^{{tree}}"]).strip()
    rows = store.repo_rows(repo_id(repo.root))
    members = _members(rows, repo, base, session, since)
    receipt = Receipt(repo=repo.root.name, branch=repo.branch, head=head_commit,
                      head_tree=head_tree, base=base)
    receipt.sessions = sorted({r.session_id for r in members})
    receipt.commands = len(members)
    if members:
        receipt.started = min(r.started_at for r in members)
        receipt.ended = max(r.ended_at or r.started_at for r in members)

    def full(r: CommandRow) -> bool:
        sig = r.signature or ""
        return (r.kind == "test" and r.outcome == "pass" and bool(r.pre_tree)
                and r.snapshot_note != "expired" and (is_full_run(sig) or sig in suites))

    cache: dict[str, dict[str, str]] = {}
    head_entries = _entries(shadow, head_tree, cache)
    green, changed = None, []
    for candidate in sorted((r for r in rows if full(r)), key=lambda r: r.started_at,
                            reverse=True):
        diff = _differences(shadow, repo, head_entries,
                            _entries(shadow, candidate.pre_tree or "", cache),
                            skipped_paths(candidate))
        if not diff:
            green = candidate
            break
    if green is None:
        member_full = [r for r in members if full(r)]
        if member_full:
            green = member_full[-1]
            changed = _differences(shadow, repo, head_entries,
                                   _entries(shadow, green.pre_tree or "", cache),
                                   skipped_paths(green))

    tests = [r for r in members if r.kind == "test"]
    receipt.failing_runs = sum(1 for r in tests if r.outcome == "fail")
    receipt.partial_passes = sorted({redact_export(short_command(r.signature or r.command_text),
                                                   home)
                                     for r in tests if r.outcome == "pass" and not full(r)})
    receipt.restores = sum(1 for r in members if is_restore(r))
    receipt.outside_repo = [f"{redact_export(short_command(r.command_text), home)} "
                            f"({_clock(r.started_at)})"
                            for r in members if r.kind in ("install", "network")]

    if green is None:
        last = tests[-1].outcome if tests else None
        receipt.verdict = "unknown" if last == "unknown" else "no_pass"
    else:
        green_entries = _entries(shadow, green.pre_tree or "", cache)
        skipped = skipped_paths(green)
        receipt.not_covered = sorted(skipped)
        receipt.green = {
            "id": green.id,
            "command": redact_export(short_command(green.command_text), home),
            "passed": green.tests_passed,
            "total": None if green.tests_passed is None
            else green.tests_passed + (green.tests_failed or 0),
            "at": green.started_at,
            "tree": green.pre_tree,
            "largest": _largest_run(rows, green),
        }
        receipt.untracked_at_test = sorted(p for p in green_entries if p not in head_entries)
        if changed:
            receipt.verdict = "changed_after_pass"
            receipt.changed_after = changed
        elif any(not _differences(shadow, repo, head_entries,
                                  _entries(shadow, r.pre_tree or "", cache), skipped_paths(r))
                 for r in rows if r.kind == "test" and r.outcome == "fail" and r.pre_tree
                 and r.started_at > green.started_at):
            # A later failure on the same code, compared by content like the
            # pass was: a stray artifact or line ending does not hide it.
            receipt.verdict = "mixed"
        else:
            receipt.verdict = "tested_as_committed"

    for sid in receipt.sessions:
        ok, checked, chain_head = store.verify_chain(sid)
        receipt.chain[sid] = {"ok": ok, "rows": checked, "head": chain_head}
    return receipt


def render_json(r: Receipt) -> str:
    return json.dumps(asdict(r), indent=2, sort_keys=True)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _largest_run(rows: list[CommandRow], green: CommandRow) -> int | None:
    """The most tests any run with the same test runner reported in this repo.
    A passing run far below it ran part of the suite, whatever its arguments
    looked like; the reader sees both numbers instead of a guess."""
    if not green.signature:
        return None
    runner = green.signature.split()[0]
    totals = [r.tests_passed + (r.tests_failed or 0) for r in rows
              if r.kind == "test" and r.tests_passed is not None and r.signature
              and r.signature.split()[0] == runner]
    return max(totals, default=None)


def _verdict_line(r: Receipt) -> str:
    g = r.green or {}
    ran = f"`{g.get('command')}`"
    if g.get("total") is not None:
        ran += f" passed {g.get('passed')}/{g.get('total')}"
        if g.get("largest") and int(g["largest"]) > int(g["total"]):
            ran += f" (the largest run recorded in this repo ran {g['largest']})"
    else:
        ran += " passed"
    ran += f" at {_clock(float(g.get('at') or 0))}" if g else ""
    if r.verdict == "tested_as_committed":
        return f"**Tested as committed:** {ran} on this exact code."
    if r.verdict == "mixed":
        return f"**Mixed:** {ran}, and a later run on the same code failed."
    if r.verdict == "changed_after_pass":
        names = ", ".join(r.changed_after[:10])
        more = f" (+{len(r.changed_after) - 10} more)" if len(r.changed_after) > 10 else ""
        return f"**Changed after the last passing run:** {ran}; changed since: {names}{more}."
    if r.verdict == "unknown":
        return ("**Unknown:** the last test run printed no summary and its exit code was "
                "not the test's (output piped).")
    return "**No passing test run recorded.**"


def render_markdown(r: Receipt) -> str:
    span = f" · {_clock(r.started)} to {_clock(r.ended)}" if r.commands else ""
    lines = [f"**ACK receipt** for `{r.head[:7]}` · {_plural(len(r.sessions), 'session')} · "
             f"{_plural(r.commands, 'command')}{span}", "", f"- {_verdict_line(r)}"]
    if r.untracked_at_test:
        lines.append("- Tested with files not in this commit: "
                     + ", ".join(r.untracked_at_test[:10]) + ".")
    if r.partial_passes:
        lines.append("- Partial: " + ", ".join(f"`{p}`" for p in r.partial_passes)
                     + " passed (narrow runs).")
    if r.failing_runs or r.restores:
        parts = [_plural(r.failing_runs, "failing run")]
        if r.restores:
            parts.append(_plural(r.restores, "restore"))
        lines.append("- Path to green: " + ", ".join(parts) + ".")
    if r.outside_repo:
        lines.append("- Outside the repo (from command text, not observed): "
                     + "; ".join(r.outside_repo))
    if r.not_covered:
        lines.append("- Not covered: " + ", ".join(r.not_covered) + " (over the size guard)")
    if r.chain:
        ok = all(c["ok"] for c in r.chain.values())
        rows = sum(int(c["rows"]) for c in r.chain.values())
        heads = ", ".join(str(c["head"] or "")[:6] for c in r.chain.values())
        # The chain can only be checked where the ledger lives: say so,
        # rather than suggest a check the reader cannot run.
        lines.append(f"- Ledger: {rows} rows, hash chain {'intact' if ok else 'BROKEN'} "
                     f"on the author's machine (head {heads})")
    block = base64.b64encode(json.dumps(asdict(r), sort_keys=True,
                                        separators=(",", ":")).encode()).decode()
    lines += ["", f"<!-- {MARKER} {block} -->"]
    return "\n".join(lines) + "\n"
