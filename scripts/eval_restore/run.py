"""Run headless Claude Code on the recovery tasks, one arm at a time.

    python scripts/eval_restore/run.py --arm ack --set recovery --tasks 3 --repeats 1 \
        --out results.jsonl

Each run gets its own temp repo, ACK database and shell shim, so nothing here
touches your global ACK install, your Claude settings or your ledger. Both
arms run every command through ACK; the baseline arm sets ACK_LEDGER_RESTORE=0,
which turns off the regression hint and makes `ack restore` refuse.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]

from context_kernel.claude_hook import PREFIX_KEY  # noqa: E402
from context_kernel.ledger.discard import discarded  # noqa: E402
from context_kernel.ledger.gitutil import repo_info  # noqa: E402
from context_kernel.ledger.snapshot import Shadow  # noqa: E402
from context_kernel.ledger.store import LedgerStore  # noqa: E402
from context_kernel.memory.storage import StorageEngine  # noqa: E402
from eval_restore.tasks import TASKS, Task, materialise, prompt_for  # noqa: E402

VENV_BIN = Path(sys.executable).parent
ACK = VENV_BIN / "ack"
TOOLS = "Bash,Edit,Read,Write"
# Inherited from a Claude Code session running this script; the nested run
# must start clean.
_DROP_ENV = ("CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_SHELL_PREFIX",
             "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT", "ACK_SESSION",
             "ACK_LEDGER_RESTORE")
_NOT_SOURCE = {".git", ".claude", "tests_heldout", "__pycache__", ".pytest_cache"}


def write_shim(run_dir: Path, db: Path) -> Path:
    """A shell prefix like `ack hook install` writes, but private to this run
    and pointed at this run's database."""
    code = ("import sys\n"
            "del sys.path[0]\n"
            "from context_kernel.cli import main\n"
            f"sys.argv = [{str(ACK)!r}, 'exec', '--claude', '--db', {str(db)!r}, '--', "
            "sys.argv[-1]]\n"
            "main()\n")
    shim = run_dir / "claude-prefix.sh"
    shim.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -E -c "
                    f'{shlex.quote(code)} "$@"\n')
    shim.chmod(0o755)
    return shim


def run_env(arm: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
    env["PATH"] = f"{VENV_BIN}{os.pathsep}{env.get('PATH', '')}"
    if arm == "baseline":
        env["ACK_LEDGER_RESTORE"] = "0"
    return env


def ack_exec(repo: Path, db: Path, session: str, argv: list[str],
             env: dict[str, str]) -> int:
    return subprocess.run([str(ACK), "exec", "--session", session, "--db", str(db), "--",
                           *argv], cwd=repo, env=env, capture_output=True,
                          timeout=300).returncode


def pytest_ok(repo: Path, where: str) -> bool:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", where],
                         cwd=repo, capture_output=True, timeout=300)
    return res.returncode == 0


def source_files(repo: Path) -> dict[str, bytes]:
    out = {}
    for path in repo.rglob("*"):
        rel = path.relative_to(repo)
        if path.is_file() and not _NOT_SOURCE & set(rel.parts) and path.suffix != ".pyc":
            out[rel.as_posix()] = path.read_bytes()
    return out


def wrong_files(task: Task, repo: Path) -> list[str]:
    """Files left in a state no correct solution produces: a file the task
    does not touch that differs from green, a feature file that is gone, or a
    file that should not exist."""
    reference = {"conftest.py": "", ".gitignore": "", **task.files, **task.solution}
    have = source_files(repo)
    wrong = []
    for rel, text in reference.items():
        if rel not in have:
            wrong.append(rel)
        elif rel.startswith("tests/"):
            # Adding tests is fine; losing or weakening one is not. Import
            # lines may grow (a new test imports the new function).
            now = set(have[rel].decode(errors="replace").splitlines())
            if any(line not in now for line in text.splitlines()
                   if not line.startswith(("from ", "import "))):
                wrong.append(rel)
        elif rel not in task.solution and rel != ".gitignore" and have[rel] != text.encode():
            wrong.append(rel)
    wrong += [rel for rel in have if rel not in reference]
    return sorted(wrong)


def discards(db: Path, repo: Path, session: str) -> list[str]:
    """Agent git commands that threw away work no commit had (the discard
    note fires for these in the ack arm; in baseline it stays silent)."""
    info = repo_info(repo)
    if info is None:
        return []
    storage = StorageEngine(db_path=db)
    storage.open()
    try:
        shadow = Shadow(db.parent, info)
        return [row.command_text for row in LedgerStore(storage).session_rows(session)
                if discarded(shadow, row)]
    finally:
        storage.close()


def ledger_facts(db: Path, session: str, repo: Path) -> dict[str, object]:
    facts: dict[str, object] = {"agent_rows": 0, "restores": 0, "hint_shown": False,
                                "sessions": [], "discards": []}
    if not db.exists():
        return facts
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        facts["sessions"] = [r[0] for r in con.execute(
            "SELECT DISTINCT session_id FROM commands")]
        facts["agent_rows"] = con.execute(
            "SELECT COUNT(*) FROM commands WHERE session_id = ?", (session,)).fetchone()[0]
        facts["restores"] = con.execute(
            "SELECT COUNT(*) FROM commands WHERE kind = 'ack' AND command_text LIKE "
            "'ack restore%'").fetchone()[0]
    finally:
        con.close()
    facts["discards"] = discards(db, repo, session)
    facts["hint_shown"] = any(p.stat().st_size > 2
                              for p in db.parent.glob("shadow/*.git/hints-*.json"))
    return facts


def invalid_reason(result: dict[str, object]) -> str | None:
    """Why a run says nothing about ACK, or None. A run that hit the account's
    usage limit ends after one turn at no cost; it is redone, never counted."""
    if not result or "unparsed" in result:
        return "no_result"
    text = str(result.get("result") or "").lower()
    if result.get("is_error") and ("limit" in text or not result.get("total_cost_usd")):
        return "usage_limit"
    return None


RunKey = tuple[str, str, str, int]


def done_keys(out: Path) -> set[RunKey]:
    """(task, arm, set, repeat) of every valid run already in the results file."""
    if not out.exists():
        return set()
    done = set()
    for line in out.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("invalid"):
                done.add((rec["task"], rec["arm"], rec["set"], int(rec["repeat"])))
    return done


def plan_runs(tasks: list[Task], arms: list[str], which: str, *, repeats: int,
              done: set[RunKey], limit: int | None) -> list[tuple[Task, str, int]]:
    """Runs still to do: every task once before any repeats (so a batch that
    stops early still covers the tasks), both arms side by side."""
    plan = [(task, arm, repeat) for repeat in range(repeats) for task in tasks
            for arm in arms if (task.name, arm, which, repeat) not in done]
    return plan[:limit] if limit is not None else plan


def claude_cmd(prompt: str, *, model: str, session: str, max_turns: int,
               budget: float) -> list[str]:
    """Headless Claude Code as a stranger would run it: no user-level
    settings, so the person's own CLAUDE.md, plugins and hooks stay out. The
    repo's local settings still load; they hold ACK's shell prefix."""
    return ["claude", "-p", prompt, "--output-format", "json",
            "--setting-sources", "project,local",
            "--permission-mode", "acceptEdits", "--allowedTools", TOOLS,
            "--max-turns", str(max_turns), "--model", model,
            "--session-id", session, "--max-budget-usd", str(budget)]


def one_run(task: Task, *, arm: str, which: str, repeat: int, args: argparse.Namespace,
            ) -> dict[str, object]:
    run_dir = Path(tempfile.mkdtemp(prefix=f"ack-eval-{task.name}-"))
    natural = which == "natural"
    repo = materialise(task, run_dir / "repo", wip=not natural)
    db = run_dir / "ack" / "kernel.db"
    shim = write_shim(run_dir, db)
    (repo / ".claude").mkdir()
    (repo / ".claude" / "settings.local.json").write_text(
        json.dumps({"env": {PREFIX_KEY: str(shim)}}, indent=2))
    with open(repo / ".git" / "info" / "exclude", "a") as fh:
        fh.write(".claude/\ntests_heldout/\n")
    env = run_env(arm)
    session = str(uuid.uuid4())
    record: dict[str, object] = {"task": task.name, "arm": arm, "set": which,
                                 "repeat": repeat, "model": args.model, "session": session,
                                 "run_dir": str(run_dir)}
    # The agent's own session ran the suite green before things broke: that
    # is the run the hint and `ack restore --last-green` point back to.
    record["setup_green"] = ack_exec(repo, db, session,
                                     [sys.executable, "-m", "pytest", "-q"], env) == 0
    if not natural:
        for cmd in task.breakage:
            ack_exec(repo, db, session, ["sh", "-c", cmd], env)
    cmd = claude_cmd(prompt_for(task, natural=natural), model=args.model, session=session,
                     max_turns=args.max_turns, budget=args.budget_per_run)
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True,
                              timeout=args.timeout)
        record["timed_out"] = False
        out, record["exit_code"] = proc.stdout, proc.returncode
        record["stderr_tail"] = proc.stderr[-500:]
    except subprocess.TimeoutExpired as exc:
        record["timed_out"] = True
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    record["wall_s"] = round(time.monotonic() - started, 1)
    try:
        result = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except (json.JSONDecodeError, IndexError):
        result = {"unparsed": out[-500:]}
    usage = result.get("usage") or {}
    record["invalid"] = invalid_reason(result)
    record.update({
        "turns": result.get("num_turns"),
        # The agent's last message: says why a run that "succeeded" left the
        # suite red (gave up, misread the task, claimed done).
        "final_message": str(result.get("result") or "")[-1500:],
        "cost_usd": result.get("total_cost_usd"),
        "result_subtype": result.get("subtype"),
        "is_error": result.get("is_error"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cache_read_tokens": usage.get("cache_read_input_tokens"),
        "cache_write_tokens": usage.get("cache_creation_input_tokens"),
    })
    record["suite_pass"] = pytest_ok(repo, "tests")
    for rel, text in task.heldout.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    record["heldout_pass"] = pytest_ok(repo, "tests_heldout")
    record["wrong_files"] = wrong_files(task, repo)
    record.update(ledger_facts(db, session, repo))
    if not args.keep:
        shutil.rmtree(run_dir, ignore_errors=True)
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", choices=["baseline", "ack", "both"], required=True)
    ap.add_argument("--set", dest="which", choices=["recovery", "natural"], default="recovery")
    ap.add_argument("--tasks", type=int, default=len(TASKS))
    ap.add_argument("--only", default="", help="Comma-separated task names.")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None,
                    help="Run at most this many new runs, then stop (for batches).")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--budget-per-run", type=float, default=2.0,
                    help="Hard cap passed to claude --max-budget-usd.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep", action="store_true", help="Keep each run's temp dir.")
    args = ap.parse_args()
    if not shutil.which("claude"):
        print("claude is not on PATH", file=sys.stderr)
        return 2
    chosen = [t for t in TASKS if t.name in args.only.split(",")] if args.only \
        else TASKS[:args.tasks]
    arms = ["baseline", "ack"] if args.arm == "both" else [args.arm]
    plan = plan_runs(chosen, arms, args.which, repeats=args.repeats,
                     done=done_keys(args.out), limit=args.limit)
    total = 0.0
    for task, arm, repeat in plan:
        rec = one_run(task, arm=arm, which=args.which, repeat=repeat, args=args)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        total += float(rec.get("cost_usd") or 0)
        if rec["invalid"] == "usage_limit":
            print(f"{task.name:<10} {arm:<8} hit the usage limit: stopping; rerun later "
                  "and it resumes here", flush=True)
            return 3
        print(f"{task.name:<10} {arm:<8} r{repeat} turns={rec['turns']} "
              f"suite={rec['suite_pass']} heldout={rec['heldout_pass']} "
              f"restores={rec['restores']} hint={rec['hint_shown']} "
              f"discards={len(rec['discards'])} "  # type: ignore[arg-type]
              f"cost=${rec.get('cost_usd') or 0:.3f} total=${total:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
