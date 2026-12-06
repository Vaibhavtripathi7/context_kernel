
# ACK: Agent Context Kernel

**Deterministic output pruning for AI coding agents, with the full log one command away.**

ACK sits between a terminal AI agent and the commands it runs. It collapses the noisy, high-token output that pollutes the context window (stack traces, build-error walls, log floods) into its actionable signal before the model reads it, and archives the full untouched output to a local searchable database. For Claude Code it plugs in with one command, `ack hook install`; any other agent can run its commands through `ack exec`.

Your agent sees the signal. The full log is one `ack recall` away, for you *and* the agent itself.

[![Website](https://img.shields.io/badge/website-ack--context--kernel.vercel.app-4f6f4c.svg)](https://ack-context-kernel.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Platform](https://img.shields.io/badge/platform-POSIX-lightgrey.svg)
![Tests](https://img.shields.io/badge/tests-497%20passing-brightgreen.svg)

---

<div align="center">

![ACK compressing a log flood and a traceback in real time](./assets/context_kernel.gif)

</div>

---

## Results

Measured on a realistic corpus of tracebacks, Rust/GCC builds, and log floods. No LLM in the loop, reproducible, and run in CI on every push.

| Suite | Token compression | Signature fidelity |
| --- | :---: | :---: |
| Python tracebacks | **93%** | **100%** |
| Rust + GCC builds | **91%** | **100%** |
| Log floods | **99%** | **100%** |
| Mixed realistic | **80%** | **100%** |
| **Global** | **~95%** | **100%** |

**62,772 of 66,158 corpus tokens removed with zero loss of error signatures.** Every exception class, error code, and `file:line` survives compression.

```bash
poetry run python scripts/run_benchmarks.py
```

---

## Why it matters

A single failed test can dump a 60-frame traceback. A broken build repeats the same `error[E0308]` once per crate. A runaway logger floods 400 identical lines. Those tokens do two costly things:

1. **They drown the signal** the model reasons over. The real information (one exception, two user frames, a unique error code) is tiny.
2. **They invalidate the prompt cache.** Inject a 2,000-token wall and the cached prefix shifts, so the next turn is recomputed from scratch: slower and more expensive.

ACK keeps the signal, drops the noise, and never loses the original. The pruning is regex/structural, deterministic, and free. There is no second LLM.

---

## How it works

**Where it plugs in.** Coding agents run shell commands in their own subprocesses and read the output directly, so ACK sits on that path. For Claude Code, `ack hook install` makes ACK its shell prefix (`CLAUDE_CODE_SHELL_PREFIX`): every Bash command runs through `ack exec`, after Claude's permission checks and inside its sandbox when that is on. Output reaches the agent after a short pause, or every five seconds at most, so long-running servers stay visible.

`ack run` is the other mode. It wraps a program's terminal, which is handy for watching output yourself and for programs that print straight to the terminal, but it does not change what an agent's model reads.

`ack run` spawns the program inside a real pseudo-terminal (`openpty` + `fork` + `setsid`), so prompts, colors, and cursor movement behave exactly as if you launched it directly. A single `select()` loop multiplexes your keyboard, the agent, the screen, and the database.

![Arch diagram](./assets/context-kernel.drawio.png)


---

Every flushed buffer is handled in order:

1. **Small output passes through verbatim** (below `--prune-threshold`, default 30 lines).
2. **Interactive prompts are never pruned.** A `[Y/n]`, `(yes/no)`, or `Continue?` tail means the agent is waiting, so you always see it.
3. **Large blobs run through ordered pruners.** First match wins: a hit injects a compact summary, a miss passes through.
4. **Everything is persisted.** The summary is a view, never a deletion.

When a pruner fires you see exactly what happened, and a stable handle to page the original back:

```
[ACK] Compressed 63 lines → 4 lines  (recall: ack #42)
── Traceback ──
  at /app/src/views/checkout.py:201 in post
  at /app/src/models/cart.py:88 in checkout
  ↳ KeyError: 'card_token'
```

Through `ack exec` the banner names the exact command instead, for example `(full log: ack recall 42)`, so a model that has never heard of ACK knows how to get the rest.

### Recall: the archive is readable, not just written

Pruning that you can't undo is just lossy compression. ACK stamps every pruned injection with a handle (`ack #42`) and exposes `ack recall` as a plain shell command, so when the summary isn't enough, the exact original bytes come back on demand, by handle or by search:

```bash
ack recall 42                     # page back the full log behind that banner
ack recall "card_token"           # or find it by content, scoped to this session
```

Because it's an ordinary command, the **agent** can run it too: it drops the 60-frame wall, keeps working from the summary, and pulls the verbatim detail back only if it actually needs it. A [benchmark](scripts/run_recall_benchmark.py) shows this recovers every dropped detail at ~80% fewer tokens than never pruning at all.

---

## Install

POSIX only (uses `pty`, `fork`, `termios`), Python 3.10+. macOS and Linux native; on Windows use WSL.

```bash
git clone https://github.com/Vaibhavtripathi7/context_kernel
cd context_kernel
poetry install        # or: pip install .
poetry run ack --help
```

`tree-sitter` powers `ack toc`; without it, ACK falls back to a regex parser automatically.

---

## Quick start

```bash
# Claude Code: route every Bash command it runs through ACK (once per project)
ack hook install              # all projects: ack hook install --user; undo: ack hook uninstall

# Any other agent or script: run a command through ACK
ack exec -- pytest -x

# Search the full archive of every session (FTS5 syntax, BM25 ranked)
ack search "ImportError OR ModuleNotFoundError"

# Page a pruned log back (by its `ack #N` handle, or by content)
ack recall 42
ack recall "ImportError"

# Symbol map of a file instead of dumping the whole thing
ack toc context_kernel/core/orchestrator.py

# Recent sessions
ack sessions
```

**Try it in 10 seconds, no agent required.** A bundled script emits a 200-line flood plus a deep traceback:

```bash
ack run -- python examples/crashing_agent.py
ack recall "KeyError"        # page the full traceback back by content
```

The flood collapses to a one-line frequency table, the traceback to its two user frames plus the exception, and the original is still recoverable verbatim. When the agent exits, ACK prints exactly what it saved:

```
[ACK] Session summary
  Chunks intercepted :        8
  Chunks pruned      :        4
  Tokens saved       :    3,438  (~97% of pruned output)
  Est. cost saved    : $   0.01  (at $3/M input tokens)
  Elapsed            :       6s
```

---

## What gets compressed

The built-in `ShellPruner` targets the three biggest offenders. The original bytes on disk are never modified.

| Input | Strategy | Result |
| --- | --- | --- |
| **Python tracebacks** | Keep the exception + 3 deepest user frames; drop stdlib/venv noise. Chained exceptions each summarized. | `── Traceback ──` with only the frames that matter. |
| **Rust / GCC / Clang errors** | Deduplicate by error code or diagnostic line; surface counts and the unique set. | `[Rust build: 32 errors → 8 unique]` |
| **Log floods** | Detect when one line dominates (≥ 60%) and replace it with a frequency table. | `× 400  WARNING:root:retrying…` |

---

## Use cases

- **Long refactors that hit failing tests.** The agent sees the exception and the 3 user frames it needs, not the 60-frame async wall.
- **Large Rust / C++ builds.** One type error re-emitted per crate becomes "8 unique errors," not 200 lines.
- **Noisy services.** Repetitive retry/heartbeat spam collapses to a frequency table so the rare line stays visible.
- **A searchable audit log.** `ack search` finds output across all sessions, weeks later, even after it scrolled off screen.

---

## What ACK records

Every command that goes through `ack exec` gets one row in a local ledger: the
command, the folder, the exit code, how long it took, and the real outcome. For
test runs the outcome comes from the runner's own summary line (pytest,
unittest, jest, vitest, go, cargo), so `pytest | tail -3` is recorded as the
failure it was, not as `tail`'s exit code 0. A run that collects no tests is
`empty`, never a pass. Rows are hash-chained per session.

Before any command that can write, ACK also snapshots the worktree into a
private git repo of its own (under the data directory, never in your `.git`).
A snapshot costs about 20 ms on a 1,000-file repo and about 180 ms on a
60,000-file repo (`scripts/run_ledger_benchmark.py`).

```text
$ ack log
12:44  python -m pytest -q           pass 3/3         1.6s   last green
12:44  sh -c 'rm -f bank/statemen..  other 2 files    0.1s
12:44  sh -c 'sed -i '"'"'s/self...  other 1 file     0.2s
12:45  git status --short && git ..  fail 1/1         2.2s   regression
```

**When a passing test starts failing**, the agent sees one line under the
output: when it last passed, which files changed since, which of those exist
in no commit (only in ACK's snapshot), and the command to go back. It is shown
once per regression.

**When a git command throws away work no commit has**, such as `git restore`,
`git checkout -- .`, `git reset --hard` or `git clean`, the agent sees which
files were lost and the `ack restore <id>` that brings them back. `git stash`
keeps its work, so it gets no line.

**`ack restore --last-green`** puts the files back as they were before the
last passing run. It snapshots the current state first, so `ack restore --undo`
always brings your files back. It writes only the files that differ, never
touches HEAD, branches, your index or ignored files, refuses during a merge or
rebase or across a branch switch (unless `--force`), and refuses rather than
half-restoring if any object it needs is gone. After a restore it prints the
facts the agent needs: what changed, what it cannot undo (commits made since,
packages installed outside the repo), and how to undo.

**`ack receipt`** answers one question for a pull request: is the code in this
commit the code the tests passed on? It compares the tree of the head commit
with the snapshot taken before each full passing run, by content, so an amend,
squash or rebase that kept the files keeps the verdict. The result is one of
tested as committed, changed after the last passing run (with the files),
mixed (a later run on the same code failed), no passing run, or unknown. It
holds command lines and counts, never output, and redacts tokens and home
paths. `ack receipt --pr` shows the comment and asks before posting it.

Whether restore helps an agent recover is measured in `scripts/eval_restore/`:
15 tasks, each breaking uncommitted work with a bad Bash command. Both arms
passed all 15 in a median of 3 turns. Agents mostly fixed things by hand,
and one restored, so treat restore as a safety net, not a measured speedup.

## Command reference

**`ack run -- <agent command>`**

| Option | Default | Description |
| --- | --- | --- |
| `--db PATH` | `~/.local/share/ack/kernel.db` | SQLite database path. |
| `--prune-threshold N` | `30` | Output lines buffered before pruners activate. |
| `--no-annotate` | off | Suppress the `[ACK]` banners. |
| `--tui` | off | Experimental Textual stats dashboard. |

**`ack exec -- <command>`** runs a command and prunes its output before the agent reads it. Options: `--session ID`, `--db`. `--claude` is the form Claude Code's shell prefix uses; you do not call it yourself. Exit codes pass through unchanged, and if ACK itself hits a problem the command runs unmodified.

**`ack hook install`** / **`ack hook uninstall`** add or remove ACK as Claude Code's shell prefix in `.claude/settings.local.json` (or `~/.claude/settings.json` with `--user`). Install refuses if a different prefix is already set, and checks that the prefix works before saving.

**`ack search "<query>"`** takes an FTS5 expression (`AND`/`OR`/`NOT`, prefix, phrase) and ranks results by BM25. Options: `--session`, `--limit` (default 20), `--db`.

**`ack recall <id|query>`** pages a stored log back. A numeric argument is an `ack #N` handle (exact lookup); anything else is a search, scoped by default to the current Claude Code session, or the most recent session outside Claude. Options: `--session`, `--all` (search every session), `--limit` (default 1), `--raw` (skip escape-sequence sanitisation), `--db`.

**`ack log`** shows this session's commands with their outcomes. Options: `--session`, `--all` (every session in this repo), `--failed`, `--json`, `--db`.

**`ack restore [ID]`** restores the files to before command `ID`, or use `--last-green` or `--undo`. `--only PATH` (repeatable) restores just those files or folders. `--undo` puts back exactly the files the last restore changed, and leaves later work alone. Options: `--dry-run`, `--force` (across a branch switch), `--any-session`, `--db`. Set `ACK_LEDGER_RESTORE=0` to turn restore, the regression hint and the discard line off.

**`ack receipt`** prints the receipt as Markdown. Options: `--json`, `--base REF`, `--head REF`, `--session ID`, `--since ISO`, `--verify` (recheck the hash chains), `--pr [N]`, `--yes`, `--db`. Commands listed under `[receipt] suites` in `.ack.toml` count as full runs.

**`ack gc`** deletes snapshots older than 14 days (`--keep-days`) and keeps each snapshot repo under 2 GB. The command log is kept. `ack exec` starts it in the background at most once a day.

**`ack toc <file>`** prints a symbol table-of-contents (Python today).

**`ack sessions`** lists recent sessions. Options: `--limit`, `--db`.

---

## Architecture

No second LLM, no pipes (PTY only), no heavy database.

| Module | Responsibility |
| --- | --- |
| `core/orchestrator.py` | PTY spawn, `select()` loop, buffering, stream injection, raw/cooked mode, `SIGWINCH` forwarding. |
| `memory/storage.py` | SQLite (WAL) + FTS5 content table kept in sync by triggers (text stored once), BM25 search, per-session stats. |
| `memory/pager.py` | tree-sitter symbol mapper with regex fallback. |
| `pruners/base.py` | `BasePruner` ABC: cheap `matches()` gate + `compress()`. |
| `pruners/shell_pruner.py` | Built-in traceback / build-error / log-flood pruner. |
| `cli.py` | `click` CLI plus the experimental Textual dashboard. |

WAL mode lets the orchestrator write while readers query without blocking. The archive lives at `~/.local/share/ack/kernel.db` (override with `--db`).

---

## Writing your own pruner

```python
from context_kernel.pruners.base import BasePruner, PrunerMetadata


class MyPruner(BasePruner):
    metadata = PrunerMetadata(name="my_pruner", description="Collapses my tool's output")

    def matches(self, text: str) -> bool:
        return "my-pattern" in text          # cheap gate, runs on every flush

    def compress(self, text: str) -> str | None:
        return summarize(text)               # return a summary, or None to pass through
```

Register with `pruners=[MyPruner(), ShellPruner()]` on the `Orchestrator`. Pruners run in order; first non-`None` wins, so list specific pruners before general ones.

---

## Development

```bash
poetry install
poetry run pytest                        # 190 tests (unit + integration)
poetry run pytest -m "not integration"   # fast unit tests only
poetry run python scripts/run_benchmarks.py          # L1 compression / fidelity
poetry run python scripts/run_recall_benchmark.py    # L2 needle recovery
poetry run ruff check context_kernel scripts
poetry run mypy context_kernel           # strict
```

CI runs ruff, mypy `--strict`, the full suite, and the benchmark on every push and PR.

---

## Roadmap

The goal is a kernel for coding agents: a deterministic layer between the model
and the machine that handles what doesn't need a model and keeps the ground truth
of what actually ran. A token should reach the model only when producing or
reading it needs judgment. Pruning is the first of three layers.

- **L1: output reduction** *(shipped).* Collapse deterministic noise (tracebacks,
  build-error walls, log floods) to its signal before the model reads it, through
  `ack hook install` for Claude Code or `ack exec` for any agent. Next:
  - **More agents**: native hooks for Codex and Gemini CLI.
  - **More formats**: pytest's own failure output, and `\r` progress bars collapsed to their last state.
- **L2: memory paging** *(in progress).* The archive plus `ack recall`. Pruned
  detail is recoverable on demand, so compression is never a one-way loss.
  Shipped: stable `ack #N` handles, recall by id or content scoped to the current
  agent session, and a banner the model follows on its own. Next:
  - **Ground-truth state**: `ack state` prints what is failing now, what changed since the last green run, and which commands ran, built from what actually executed rather than what the model remembers.
  - **Claim checks**: flag an agent saying "tests pass" when the last recorded run failed.
  - **Proactive dedup**: content-hash repeated output so the same error isn't re-paged across turns.
  - **Pager narrowing**: recall just the errored function, not the whole log.
  - **A context-health signal**: detect repetition and loops that re-run the same failing command, as a deterministic paging trigger instead of a fixed token threshold.
- **L3: execution offload** *(exploring).* Keep deterministic work out of the model entirely:
  - **Skip unchanged re-runs**: when a test or build command runs again and none of its inputs changed, return the recorded result instead of running it.
  - **Deltas**: report what changed since the last run ("2 fixed, 1 new failure") instead of the full output.
  - **Offload**: run well-specified sub-tasks outside the model and hand back only the result.

Layers compound: L1 shrinks what enters the window, L2 makes that shrink safe to
undo and gives the model facts it can trust, L3 keeps whole tasks out of the
window to begin with. Issues and PRs against any layer are welcome.

---

## Limitations

- **POSIX only** (uses `pty`/`fork`/`termios`); use WSL on Windows.
- **`ack toc` is Python-only** today; tree-sitter is structured to add languages.
- **`--tui` is experimental:** Textual and the PTY interceptor both want the terminal, so the agent runs non-interactively in that mode. Plain `ack run` is the recommended interactive path.
- **Heuristic by design.** Pruners are fast, deterministic, and free; a new output format needs a new pruner (easy to write, see above).
- **Claude Code first.** `ack hook install` targets Claude Code. Other agents can use `ack exec`.
- **pytest's own failure format is not pruned yet.** Plain Python tracebacks, Rust/GCC errors and log floods are.
- **Snapshots skip files over 8 MB and folders with more than 5,000 untracked files (counted through subfolders)**, plus caches and virtualenvs (`__pycache__`, `node_modules`, `.venv`). Restore leaves such files as they are and says so.
- **Restore cannot undo what happened outside the repo**: commits, pushed branches, installed packages, databases. The note after a restore lists the commands it knows about.
- **Snapshots on very large repos cost about 0.2 s per writing command** (60,000 files). A snapshot that takes over 1.5 s is skipped, and after two skipped or failed snapshots they stay off for the session.
- **Sandboxed Claude sessions** archive to `$TMPDIR/ack/kernel.db`, because the home directory is read-only there; the banner's recall command points at it.

---

## License

[MIT](LICENSE) © Vaibhav Tripathi
