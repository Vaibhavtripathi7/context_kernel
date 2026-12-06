"""Command-line entrypoint."""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import click

from . import claude_hook
from .core import executor
from .core.orchestrator import Orchestrator, OrchestratorConfig, OrchestratorStats
from .ledger.capture import CommandCapture, find_root
from .ledger.commands import extract_command
from .ledger.gc import collect
from .ledger.gitutil import GitError, git, repo_id, repo_info
from .ledger.logview import render_log
from .ledger.receipt import build_receipt, load_suites, render_json, render_markdown
from .ledger.restore import RestoreRefused, find_target, render_note, restore, undo_last
from .ledger.session import WORKTREE_AGENT
from .ledger.snapshot import Shadow
from .ledger.store import LedgerStore
from .memory.storage import _DEFAULT_DB, StorageEngine
from .pruners.shell_pruner import ShellPruner
from .text import sanitize as _sanitize

_USD_PER_MILLION_INPUT_TOKENS = 3.0

def _print_session_summary(
    storage: StorageEngine,
    session_id: str,
    stats: OrchestratorStats,
) -> None:
    """Print a one-glance summary of what ACK saved this session (to stderr)."""
    db_stats          = storage.stats(session_id)
    chunks            = db_stats["total_entries"]
    pruned            = db_stats["pruned_entries"]
    raw_pruned_tokens = db_stats["tokens_saved"]
    saved             = stats.tokens_saved

    if chunks == 0:
        return

    elapsed = max(1, int(time.monotonic() - stats.session_start))
    pct     = (saved / raw_pruned_tokens * 100) if raw_pruned_tokens else 0.0
    cost    = saved / 1_000_000 * _USD_PER_MILLION_INPUT_TOKENS
    rate    = f"{_USD_PER_MILLION_INPUT_TOKENS:g}"

    lines = [
        click.style("[ACK] Session summary", fg="cyan", bold=True),
        f"  Chunks intercepted : {chunks:>8,}",
        f"  Chunks pruned      : {pruned:>8,}",
        f"  Tokens saved       : {saved:>8,}  (~{pct:.0f}% of pruned output)",
        f"  Est. cost saved    : ${cost:>7.2f}  (at ${rate}/M input tokens)",
        f"  Elapsed            : {elapsed:>7}s",
    ]
    try:
        click.echo("\n" + "\n".join(lines), err=True)
    except (BrokenPipeError, OSError):
        pass


@click.group()
@click.version_option(version="0.1.0", prog_name="ack")
def main() -> None:
    """ACK: prunes what coding agents read and records what they run."""


@main.command(name="run")
@click.argument("agent_command", nargs=-1, required=True)
@click.option(
    "--db",
    default=None,
    type=click.Path(path_type=Path, resolve_path=True),
    help="Path to the ACK SQLite database.",
)
@click.option(
    "--prune-threshold",
    "prune_threshold",
    default=30,
    show_default=True,
    type=int,
    help="Output lines before pruner activates.",
)
@click.option(
    "--no-annotate",
    "no_annotate",
    is_flag=True,
    default=False,
    help="Suppress [ACK] banners in the stream.",
)
@click.option(
    "--tui/--no-tui",
    default=False,
    show_default=True,
    help="Launch the Textual stats dashboard (experimental).",
)
def cmd_run(
    agent_command:   tuple[str, ...],
    db:              Path | None,
    prune_threshold: int,
    no_annotate:     bool,
    tui:             bool,
) -> None:
    """Wrap AGENT_COMMAND with ACK's PTY interceptor.

    Example: ack run -- aider --model gpt-4o
    """
    storage = StorageEngine(db_path=db) if db else StorageEngine()
    storage.open()

    session = storage.create_session(agent_command=" ".join(agent_command))

    config = OrchestratorConfig(
        pruning_threshold_lines=prune_threshold,
        annotate_injections=not no_annotate,
    )
    orch = Orchestrator(
        command=list(agent_command),
        session_id=session.session_id,
        storage=storage,
        pruners=[ShellPruner()],
        config=config,
    )

    if tui:
        from .tui import AckDashboard

        exit_code = AckDashboard(orchestrator=orch).run() or 0
    else:
        exit_code = orch.run()
        if not no_annotate:
            _print_session_summary(storage, session.session_id, orch.stats)

    storage.close()
    sys.exit(exit_code)


_EXEC_ARCHIVE_UNPRUNED_MAX = 64 * 1024


def _exec_or_die(path: str, argv: list[str]) -> NoReturn:
    """Replace this process with argv, or report the failure like a shell would."""
    try:
        os.execv(path, argv)
    except OSError as exc:
        click.echo(f"ack: cannot run {path}: {exc.strerror}", err=True)
        sys.exit(127)


@main.command(name="exec")
@click.argument("command", nargs=-1, required=True)
@click.option(
    "--claude",
    "claude_script",
    is_flag=True,
    help="COMMAND is one script from Claude Code's shell prefix (set by `ack hook install`).",
)
@click.option("--session", "session_id", default=None, metavar="ID",
              help="Archive under this session id.")
@click.option("--db", default=None, type=click.Path(path_type=Path, resolve_path=True),
              help="Path to the ACK SQLite database.")
def cmd_exec(
    command:       tuple[str, ...],
    claude_script: bool,
    session_id:    str | None,
    db:            Path | None,
) -> None:
    """Run COMMAND and prune its output before the agent reads it.

    Example: ack exec -- pytest -x
    """
    if claude_script:
        script = command[-1]
        if not executor.is_bash_tool_script(script):
            # Claude's hooks run as Claude runs them.
            _exec_or_die("/bin/sh", ["/bin/sh", "-c", script])
        shell = executor.shell_for(script)
        argv  = [shell, "-c", script]
        if executor.invokes_ack_reader(script):
            _exec_or_die(shell, argv)  # ACK's own readers are never pruned again
        agent = "claude"
        command_text = extract_command(script) or script
    else:
        argv  = list(command)
        agent = WORKTREE_AGENT
        command_text = shlex.join(argv)

    try:
        db_path, fallback = (db, False) if db else executor.writable_archive(_DEFAULT_DB)
        storage = StorageEngine(db_path=db_path)
        storage.open()
        capture = CommandCapture.start(
            storage=storage, explicit_session=session_id, env=os.environ, cwd=Path.cwd(),
            command_text=command_text, data_dir=db_path.parent, agent=agent,
        )
        if capture is not None:
            session_id = capture.session_id
        else:
            session_id = session_id or (
                os.environ.get("CLAUDE_CODE_SESSION_ID") if claude_script else None)
            if session_id:
                storage.ensure_session(session_id, agent)
            else:
                session_id = storage.create_session(agent).session_id
        hint = executor.recall_hint(
            Path(sys.argv[0]), db_path, explicit_db=fallback or db is not None
        )
        orch = Orchestrator(
            command=argv,
            session_id=session_id,
            storage=storage,
            pruners=[ShellPruner()],
            config=OrchestratorConfig(
                color=False,
                recall_hint=hint,
                archive_unpruned_max_bytes=_EXEC_ARCHIVE_UNPRUNED_MAX,
            ),
        )
        orch.command_id = capture.row_id if capture else None
        if capture is not None:
            capture.restore_cmd = hint.replace(" recall", " restore --last-green", 1)
    except Exception:  # noqa: BLE001
        # ACK must never be the reason a command fails: run it unmodified.
        try:
            os.execvp(argv[0], argv)
        except OSError as exc:
            click.echo(f"ack: cannot run {argv[0]}: {exc.strerror}", err=True)
            sys.exit(127)

    code = executor.run_piped(argv, orch, sys.stdout.fileno(),
                              on_exit=capture.finish if capture else None)
    try:
        storage.close()
    except Exception:  # noqa: BLE001
        pass  # the command already ran; a close failure must not change its exit code
    sys.exit(code)


@main.group(name="hook")
def cmd_hook() -> None:
    """Connect ACK to Claude Code."""


@cmd_hook.command(name="install")
@click.option("--user", "user_scope", is_flag=True,
              help="Install for every project (~/.claude/settings.json).")
def cmd_hook_install(user_scope: bool) -> None:
    """Route Claude Code's Bash commands through `ack exec`."""
    try:
        target = claude_hook.install(
            Path.cwd(),
            user=user_scope,
            python=Path(sys.executable),
            ack_script=Path(sys.argv[0]).resolve(),
            env=os.environ,
        )
    except claude_hook.HookError as exc:
        click.echo(f"ack: {exc}", err=True)
        sys.exit(1)
    click.echo(f"Installed in {target}. Start a new Claude Code session to use it.")


@cmd_hook.command(name="uninstall")
@click.option("--user", "user_scope", is_flag=True, help="Remove the user-wide install.")
def cmd_hook_uninstall(user_scope: bool) -> None:
    """Stop routing Claude Code's Bash commands through ACK."""
    try:
        target = claude_hook.uninstall(Path.cwd(), user=user_scope)
    except claude_hook.HookError as exc:
        click.echo(f"ack: {exc}", err=True)
        sys.exit(1)
    click.echo(f"Removed from {target}." if target else "ACK was not installed there.")


def _ledger_scope(store: LedgerStore, storage: StorageEngine) -> str | None:
    """The session `ack log` and `ack restore` act on by default: Claude's or
    ACK_SESSION when set and known, else the newest session in this repo."""
    for name in (os.environ.get("CLAUDE_CODE_SESSION_ID"), os.environ.get("ACK_SESSION")):
        if name and storage.get_session(name) is not None:
            return name
    root = find_root(Path.cwd())
    if root is not None:
        latest = store.recent_session(repo_id(root), 0.0)
        if latest:
            return latest
    row = storage.conn.execute(
        "SELECT session_id FROM commands ORDER BY started_at DESC LIMIT 1").fetchone()
    return row[0] if row else None


def _first_handles(storage: StorageEngine, ids: list[int]) -> dict[int, int]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    return {
        r[0]: r[1] for r in storage.conn.execute(
            f"SELECT command_id, MIN(id) FROM log_entries WHERE was_pruned = 1 "  # noqa: S608
            f"AND command_id IN ({marks}) GROUP BY command_id", ids)
    }


@main.command(name="log")
@click.option("--session", "session_id", default=None, metavar="ID",
              help="Show this session (default: the current one).")
@click.option("--all", "all_sessions", is_flag=True,
              help="Every session that ran commands in this repo.")
@click.option("--failed", is_flag=True, help="Only failed tests and non-zero exits.")
@click.option("--json", "as_json", is_flag=True, help="Print the rows as JSON.")
@click.option("--db", default=None, type=click.Path(path_type=Path, resolve_path=True),
              help="Path to the ACK SQLite database.")
def cmd_log(session_id: str | None, all_sessions: bool, failed: bool, as_json: bool,
            db: Path | None) -> None:
    """Show what the agent ran: one line per command, with its real outcome."""
    storage = StorageEngine(db_path=_ledger_db(db))
    with storage:
        store = LedgerStore(storage)
        root = find_root(Path.cwd())
        if all_sessions and root is not None:
            rows = store.repo_rows(repo_id(root))
            header = f"all sessions · {root.name}"
        else:
            scope = session_id or _ledger_scope(store, storage)
            rows = store.session_rows(scope) if scope else []
            header = f"session {scope}" if scope else ""
        if failed:
            rows = [r for r in rows if r.outcome == "fail" or (r.exit_code or 0) != 0]
        if as_json:
            click.echo(json.dumps([r.as_dict() for r in rows], indent=2))
            return
        if not rows:
            click.echo("No commands recorded.", err=True)
            sys.exit(1)
        sessions = {r.session_id for r in rows}
        started = time.strftime("%H:%M", time.localtime(rows[0].started_at))
        repo_name = Path(rows[0].repo_root).name if rows[0].repo_root else "no repo"
        if not all_sessions:
            header = f"{header} · {repo_name} · started {started} · {len(rows)} commands"
        elif len(sessions) > 1:
            header += f" · {len(sessions)} sessions"
        click.echo(render_log(rows, header=header,
                              handles=_first_handles(storage, [r.id for r in rows]),
                              expired={r.id for r in rows if r.snapshot_note == "expired"}))


def _ledger_db(db: Path | None) -> Path:
    """The database `ack exec` writes to: the default, or inside Claude's
    sandbox the TMPDIR fallback."""
    return db if db else executor.writable_archive(_DEFAULT_DB)[0]


@main.command(name="restore")
@click.argument("command_id", required=False, type=int)
@click.option("--last-green", is_flag=True, help="Before the newest passing test run.")
@click.option("--undo", is_flag=True, help="Undo the last restore.")
@click.option("--dry-run", is_flag=True, help="Show what would change; change nothing.")
@click.option("--force", is_flag=True, help="Restore across a branch switch.")
@click.option("--any-session", is_flag=True, help="Look in every session in this repo.")
@click.option("--only", "only", multiple=True, metavar="PATH",
              help="Restore only this file or folder (repeatable).")
@click.option("--db", default=None, type=click.Path(path_type=Path, resolve_path=True),
              help="Path to the ACK SQLite database.")
def cmd_restore(command_id: int | None, last_green: bool, undo: bool, dry_run: bool,
                force: bool, any_session: bool, only: tuple[str, ...],
                db: Path | None) -> None:
    """Put the files back as they were before COMMAND_ID, or the last green run.

    Every restore saves the current files first, so `ack restore --undo` brings
    them back.
    """
    def refuse(message: str) -> NoReturn:
        click.echo(f"ack: {message}", err=True)
        sys.exit(1)

    if (command_id is not None) + last_green + undo != 1:
        refuse("give exactly one of COMMAND_ID, --last-green or --undo")
    if only and undo:
        refuse("--undo puts back exactly what the last restore changed; it takes no --only")
    repo = repo_info(Path.cwd())
    if repo is None:
        refuse("not inside a git repository, so there are no snapshots here")
    paths: list[str] | None = None
    if only:
        paths = []
        for raw in only:
            full = (Path.cwd() / raw).resolve()
            try:
                paths.append(full.relative_to(repo.root.resolve()).as_posix())
            except ValueError:
                refuse(f"{raw} is outside this repository")
    db_path = _ledger_db(db)
    storage = StorageEngine(db_path=db_path)
    with storage:
        store = LedgerStore(storage)
        session = _ledger_scope(store, storage)
        if session is None:
            refuse("no recorded commands yet, so there is nothing to restore")
        shadow = Shadow(db_path.parent, repo)
        try:
            if undo:
                result = undo_last(store, shadow, repo, session, dry_run=dry_run)
            else:
                target = find_target(store, session_id=session, repo_id=repo_id(repo.root),
                                     last_green=last_green, command_id=command_id,
                                     any_session=any_session, branch=repo.branch)
                label = "ack restore " + ("--last-green" if last_green else f"#{command_id}")
                result = restore(store=store, shadow=shadow, repo=repo, session_id=session,
                                 target_tree=target.pre_tree or "", target=target,
                                 dry_run=dry_run, force=force, label=label, only=paths)
        except RestoreRefused as exc:
            refuse(str(exc))
        except (GitError, OSError) as exc:
            refuse(f"restore did not run: {(str(exc).strip().splitlines() or ['error'])[0]}")
        done_to = result.target
        since = [r for r in store.repo_rows(repo_id(repo.root),
                                            done_to.started_at if done_to else None)
                 if r.id != result.row_id and done_to is not None and r.id != done_to.id]
        others = sorted({r.session_id for r in since if r.session_id != session})
        click.echo(render_note(
            result, rows_since=since, head_then=done_to.head_at_start if done_to else None,
            head_now=repo.head, other_sessions=others, dry_run=dry_run,
            # The same ack and database that ran this restore: a bare `ack`
            # may be another program on this PATH.
            undo_cmd=executor.recall_hint(Path(sys.argv[0]), db_path, explicit_db=db is not None)
            .replace(" recall", " restore --undo", 1),
        ))


@main.command(name="gc")
@click.option("--quiet", is_flag=True, help="Print nothing.")
@click.option("--keep-days", default=14, show_default=True, help="Keep snapshots this long.")
@click.option("--db", default=None, type=click.Path(path_type=Path, resolve_path=True),
              help="Path to the ACK SQLite database.")
def cmd_gc(quiet: bool, keep_days: int, db: Path | None) -> None:
    """Delete snapshots older than --keep-days. The command log is kept."""
    db_path = _ledger_db(db)
    storage = StorageEngine(db_path=db_path)
    with storage:
        counts = collect(db_path.parent, LedgerStore(storage), now=time.time(),
                         keep_days=keep_days)
    with contextlib.suppress(OSError):
        (db_path.parent / "last-gc").touch()
    if not quiet:
        click.echo(f"ack gc: {counts['expired']} expired, {counts['capped']} over the size cap, "
                   f"{counts['shadows']} repos checked"
                   + (f", {counts['errors']} errors" if counts["errors"] else ""))


def _default_base(root: Path) -> str | None:
    """Where this branch left the default branch: merge-base with origin/HEAD,
    else main, else master. None when HEAD has not left it."""
    head = git(["rev-parse", "HEAD"], cwd=root, check=False).stdout.decode().strip()
    for ref in ("origin/HEAD", "main", "master"):
        out = git(["merge-base", "HEAD", ref], cwd=root, check=False)
        base = out.stdout.decode().strip()
        if out.returncode == 0 and base:
            return None if base == head else base
    return None


def _gh(args: list[str], body: str | None = None) -> str:
    try:
        done = subprocess.run(["gh", *args], input=body, capture_output=True, text=True,  # noqa: S607
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise click.ClickException(f"gh did not run: {exc}") from None
    if done.returncode != 0:
        first = (done.stderr.strip().splitlines() or ["no message"])[0]
        raise click.ClickException(f"gh {args[0]} failed: {first}")
    return done.stdout


def _pr_head(pr: str) -> tuple[str, str]:
    """The PR's number and the commit it is at on GitHub."""
    if pr == "current":
        pr = _gh(["pr", "view", "--json", "number", "-q", ".number"]).strip()
    return pr, _gh(["pr", "view", pr, "--json", "headRefOid", "-q", ".headRefOid"]).strip()


def _post_receipt(pr: str, body: str) -> str:
    """Update the PR's existing receipt comment, or add one."""
    comments = json.loads(_gh(["api", f"repos/{{owner}}/{{repo}}/issues/{pr}/comments",
                               "--paginate"]) or "[]")
    for comment in comments if isinstance(comments, list) else []:
        if "<!-- ack-receipt:v1" in str(comment.get("body", "")):
            _gh(["api", "-X", "PATCH", f"repos/{{owner}}/{{repo}}/issues/comments/"
                 f"{comment['id']}", "-F", "body=@-"], body)
            return f"updated the receipt comment on PR #{pr}"
    _gh(["pr", "comment", pr, "--body-file", "-"], body)
    return f"added a receipt comment to PR #{pr}"


@main.command(name="receipt")
@click.option("--json", "as_json", is_flag=True, help="Print JSON instead of Markdown.")
@click.option("--base", default=None, help="Base ref (default: merge-base with main).")
@click.option("--head", default="HEAD", show_default=True, help="Commit to judge.")
@click.option("--session", default=None, help="Only this session's commands.")
@click.option("--since", default=None, help="Only commands since this ISO time.")
@click.option("--verify", is_flag=True, help="Recheck each session's hash chain.")
@click.option("--pr", is_flag=False, flag_value="current", default=None, metavar="[N]",
              help="Post to the PR (asks first).")
@click.option("--yes", is_flag=True, help="Post without asking.")
@click.option("--db", default=None, type=click.Path(path_type=Path, resolve_path=True),
              help="Path to the ACK SQLite database.")
def cmd_receipt(as_json: bool, base: str | None, head: str, session: str | None,
                since: str | None, verify: bool, pr: str | None, yes: bool,
                db: Path | None) -> None:
    """Say whether the code at HEAD is the code the agent's tests passed on."""
    def refuse(message: str) -> NoReturn:
        click.echo(f"ack: {message}", err=True)
        sys.exit(1)

    repo = repo_info(Path.cwd())
    if repo is None:
        refuse("not inside a git repository")
    since_ts = None
    if since:
        try:
            since_ts = datetime.fromisoformat(since).timestamp()
        except ValueError:
            refuse(f"--since wants an ISO time like 2026-12-06T14:00, not {since!r}")
    db_path = _ledger_db(db)
    storage = StorageEngine(db_path=db_path)
    with storage:
        store = LedgerStore(storage)
        try:
            receipt = build_receipt(
                store, Shadow(db_path.parent, repo), repo,
                base=base if base else (None if session or since else _default_base(repo.root)),
                head=head, session=session, since=since_ts, suites=load_suites(repo.root))
        except GitError as exc:
            refuse(str(exc).strip().splitlines()[0] if str(exc).strip() else "git failed")
    if verify:
        if not receipt.chain:
            click.echo("no recorded commands in scope")
        for sid, chain in receipt.chain.items():
            state = "ok" if chain["ok"] else "BROKEN"
            click.echo(f"{sid}: {state}, {chain['rows']} rows, head {str(chain['head'])[:12]}")
        sys.exit(0 if all(c["ok"] for c in receipt.chain.values()) else 1)
    body = render_json(receipt) if as_json else render_markdown(receipt)
    click.echo(body)
    if pr is None:
        return
    try:
        number, pr_head = _pr_head(pr)
    except click.ClickException as exc:
        refuse(exc.message)
    if not pr_head:
        refuse(f"could not read the commit PR #{number} is at (gh pr view)")
    if pr_head != receipt.head:
        # A receipt about code the PR does not show would mislead the reviewer.
        refuse(f"PR #{number} is at {pr_head[:7]}, but this receipt "
               f"judges {receipt.head[:7]}: push first, or pass --head {pr_head[:7]}")
    if not yes and not click.confirm(f"Post this to PR #{number}?", default=False):
        sys.exit(1)
    try:
        click.echo(f"ack: {_post_receipt(number, render_markdown(receipt))}")
    except click.ClickException as exc:
        refuse(exc.message)


@main.command(name="search")
@click.argument("query")
@click.option(
    "--session",
    "session_id",
    default=None,
    metavar="SESSION_ID",
    help="Restrict search to a specific session UUID.",
)
@click.option(
    "--limit",
    default=20,
    show_default=True,
    type=int,
    help="Maximum number of results.",
)
@click.option(
    "--db",
    default=None,
    type=click.Path(path_type=Path, resolve_path=True),
    help="Path to the ACK SQLite database.",
)
def cmd_search(
    query:      str,
    session_id: str | None,
    limit:      int,
    db:         Path | None,
) -> None:
    """Full-text search over stored agent output (QUERY is an FTS5 expression)."""
    storage = StorageEngine(db_path=db) if db else StorageEngine()
    with storage:
        rows = storage.search(query, session_id=session_id, limit=limit)

    if not rows:
        click.echo(f"No results for: {query!r}")
        return

    for row in rows:
        sid_short = row["session_id"][:8]
        etype     = row["entry_type"]
        ts        = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["timestamp"]))
        pruned    = " [pruned]" if row["was_pruned"] else ""
        click.echo(click.style(f"[{ts}] session={sid_short}… type={etype}{pruned}", fg="cyan"))

        content = _sanitize(row["compressed_summary"] or row["raw_content"])
        preview = content[:300].strip()
        if len(content) > 300:
            preview += "\n  …"
        click.echo(f"  {preview}\n")


@main.command(name="recall")
@click.argument("target")
@click.option(
    "--session",
    "session_id",
    default=None,
    metavar="SESSION_ID",
    help="Session to search when TARGET is a query (default: current Claude session, "
         "else most recent).",
)
@click.option(
    "--all",
    "all_sessions",
    is_flag=True,
    default=False,
    help="Search every session, not just the most recent.",
)
@click.option(
    "--limit",
    default=1,
    show_default=True,
    type=int,
    help="Max entries to return when TARGET is a query.",
)
@click.option(
    "--raw",
    is_flag=True,
    default=False,
    help="Print exact stored bytes without stripping escape sequences.",
)
@click.option(
    "--db",
    default=None,
    type=click.Path(path_type=Path, resolve_path=True),
    help="Path to the ACK SQLite database.",
)
def cmd_recall(
    target:       str,
    session_id:   str | None,
    all_sessions: bool,
    limit:        int,
    raw:          bool,
    db:           Path | None,
) -> None:
    """Page a stored log back into view by handle or query.

    TARGET is either a numeric recall handle (the "ack #N" shown on a pruned
    banner -> `ack recall N`) or an FTS5 query, in which case the best match
    from the current Claude session (or else the most recent one) is returned.
    Use --all to widen the search.
    """
    render: Callable[[str], str] = (lambda t: t) if raw else _sanitize
    storage = StorageEngine(db_path=db) if db else StorageEngine()
    with storage:
        if target.isdigit():
            row  = storage.get_entry(int(target))
            rows = [row] if row is not None else []
        else:
            scope = session_id
            if scope is None and not all_sessions:
                # Under `ack exec`, the latest session may be another Claude window.
                current = os.environ.get("CLAUDE_CODE_SESSION_ID")
                if current and storage.get_session(current) is not None:
                    scope = current
                else:
                    recent = storage.list_sessions(limit=1)
                    scope  = recent[0]["session_id"] if recent else None
            rows = storage.search(target, session_id=scope, limit=limit)

    if not rows:
        click.echo(f"No entry for: {target!r}", err=True)
        sys.exit(1)

    for row in rows:
        sid_short = row["session_id"][:8]
        ts        = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["timestamp"]))
        pruned    = " [pruned]" if row["was_pruned"] else ""
        click.echo(click.style(f"[ack #{row['id']}] session={sid_short}… {ts}{pruned}", fg="cyan"))
        click.echo(render(row["raw_content"]))


@main.command(name="toc")
@click.argument("file", type=click.Path(exists=True, path_type=Path))
def cmd_toc(file: Path) -> None:
    """Print the symbol table-of-contents for a source FILE."""
    from .memory.pager import Pager

    pager = Pager()
    try:
        fmap = pager.map_file(file)
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error parsing {file}: {exc}", err=True)
        sys.exit(1)

    click.echo(fmap.to_toc())


@main.command(name="sessions")
@click.option(
    "--limit",
    default=20,
    show_default=True,
    type=int,
    help="Number of sessions to list.",
)
@click.option(
    "--db",
    default=None,
    type=click.Path(path_type=Path, resolve_path=True),
    help="Path to the ACK SQLite database.",
)
def cmd_sessions(limit: int, db: Path | None) -> None:
    """List recent ACK sessions."""
    storage = StorageEngine(db_path=db) if db else StorageEngine()
    with storage:
        rows = storage.list_sessions(limit=limit)

    if not rows:
        click.echo("No sessions found.")
        return

    click.echo(f"{'SESSION ID':<38}  {'STARTED':<20}  {'CMD'}")
    click.echo("─" * 90)
    for row in rows:
        sid   = row["session_id"]
        cmd   = _sanitize(row["agent_command"])[:40]
        ts    = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["started_at"]))
        ended = " ✓" if row["ended_at"] else " …"
        click.echo(f"{sid}  {ts}  {cmd}{ended}")


if __name__ == "__main__":
    main()
