<div align="center">

# ACK: Agent Context Kernel

**Prunes what coding agents read. Records what they run.**

[![CI](https://github.com/Vaibhavtripathi7/context_kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaibhavtripathi7/context_kernel/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-504%20passing-brightgreen.svg)
![Python](https://img.shields.io/badge/python-3.10%20to%203.14-blue.svg)
![Platform](https://img.shields.io/badge/platform-POSIX-lightgrey.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Vaibhavtripathi7/context_kernel/blob/main/LICENSE)
[![Website](https://img.shields.io/badge/website-ack--context--kernel.vercel.app-4f6f4c.svg)](https://ack-context-kernel.vercel.app)

<img src="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/demo.gif" alt="A recorded ACK session: a log flood pruned to 8 lines, a git checkout that throws away uncommitted work, the regression hint, ack restore bringing the work back, ack log and ack receipt" width="860">

</div>

ACK sits between a coding agent and the shell. It does two jobs on every command
the agent runs:

- **It prunes the output.** Tracebacks, build error walls and log floods are cut
  down to the lines that matter before the model reads them. The full log is kept
  and is one `ack recall` away, for you and for the agent.
- **It records the command.** Each one gets a row with its real outcome, and the
  files are snapshotted before anything that can write. So you can see what the
  agent did (`ack log`), get back work it threw away (`ack restore`), and check
  that the tests passed on the exact code in a pull request (`ack receipt`).

For Claude Code it plugs in with one command, `ack hook install`. Any other agent
or script can run its commands through `ack exec`. Everything is local: one SQLite
file and a private git repo, no server, and no LLM anywhere in the path.

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Command reference](#command-reference)
- [Architecture](#architecture)
- [Development](#development)
- [Roadmap](#roadmap)
- [Limitations](#limitations)

## Results

Every number here comes from a script in this repo, and you can rerun it.

### Pruning: 94.9% fewer tokens, every error signature kept

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/compression-dark.svg">
  <img src="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/compression-light.svg" alt="Tokens before and after ACK per suite: tracebacks 8,083 to 586, Rust and GCC builds 22,331 to 1,908, log floods 32,300 to 214, mixed output 3,444 to 678" width="800">
</picture>

Across the corpus, **62,772 of 66,158 tokens are removed** and every exception
class, error code and `file:line` survives. CI runs this on every push.

```bash
poetry run python scripts/run_benchmarks.py
```

### Recall: the pruned detail is still there when it's needed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/recall-dark.svg">
  <img src="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/recall-light.svg" alt="Over 8 turns: keeping everything costs 41,984 tokens and finds 3 of 3 details, pruning with no recall costs 2,720 and finds 0, pruning with ack recall costs 7,968 and finds 3 of 3" width="800">
</picture>

Three details are buried in pruned output. Pruning alone loses all three. With
`ack recall` the agent gets all three back, for **81% fewer tokens** than never
pruning.

```bash
poetry run python scripts/run_recall_benchmark.py
```

### What the ledger costs per command

Measured on one Linux laptop with `scripts/run_ledger_benchmark.py`, 30 runs each.

| What | p50 | p95 |
| --- | ---: | ---: |
| Snapshot, 1,000-file repo | 23 ms | 32 ms |
| Snapshot, 60,000-file repo | 152 ms | 179 ms |
| Read-only command (no snapshot) | 1.0 ms | 1.8 ms |
| Writing one ledger row | 0.4 ms | 0.8 ms |
| Restoring 50 files in a 60,000-file repo | 390 ms | 390 ms |

Snapshots share objects with your repo: 1,000 of them, each after a one-file edit in the
1,000-file repo, added 3.1 MB.

### Does restore help an agent recover?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/restore-dark.svg">
  <img src="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/results/restore-light.svg" alt="Turns per task for 15 tasks, with and without ACK's hint and restore. Equal on 12, ACK took 1, 1 and 3 more turns on 3 tasks. Both arms passed all 15." width="800">
</picture>

Not on these tasks. In 15 small tasks, a bad Bash command breaks uncommitted
work, and a real `claude -p` agent has to finish the job. Both arms passed all 15
in a median of 3 turns. Agents mostly fixed things by hand, and the one agent
that restored took longer than rewriting the work. So treat restore as a safety
net for work you can't easily redo, not as a speedup. The method, the gate set
before the runs and the audit are in [`scripts/eval_restore/`](https://github.com/Vaibhavtripathi7/context_kernel/tree/main/scripts/eval_restore).

## Quick start

POSIX only, Python 3.10 or newer. CI runs on Linux; macOS should work but isn't tested.
On Windows use WSL.

```bash
pip install context-kernel     # or pipx install context-kernel
```

The package is `context-kernel`; the command it installs is `ack`. If you also
have the `ack` grep tool, whichever comes first on your `PATH` wins.

Then, in the project your agent works on:

```bash
ack hook install           # Claude Code: every Bash command now runs through ACK
                           # all projects: ack hook install --user · undo: ack hook uninstall

ack log                    # what the agent ran, with real outcomes
ack restore --last-green   # put the files back as they were when the tests last passed
ack receipt                # did the tests pass on the code in HEAD?
ack recall 42              # page a pruned log back by its handle
```

Not using Claude Code? Run a command through ACK yourself:

```bash
ack exec -- pytest -x
```

**Try the pruning in ten seconds, no agent needed.** A bundled script prints a
200-line flood and a deep traceback:

```bash
ack run -- python examples/crashing_agent.py
ack recall "KeyError"      # the full traceback, by content
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/how-it-works-dark.svg">
  <img src="https://raw.githubusercontent.com/Vaibhavtripathi7/context_kernel/main/assets/how-it-works-light.svg" alt="Claude Code runs a Bash command through ack exec. Its output goes through the pruners and back to the agent as a summary with a recall handle, and the full output is archived. ACK also snapshots the files before writes and writes a ledger row, which ack log, ack restore and ack receipt read." width="800">
</picture>

Coding agents run shell commands in their own subprocesses and read the output
directly, so ACK sits on that path. `ack hook install` makes it Claude Code's
shell prefix (`CLAUDE_CODE_SHELL_PREFIX`). Every Bash command then runs through
`ack exec`, after Claude's permission checks and inside its sandbox when that is
on. Exit codes pass through unchanged, and if ACK itself can't start, the command
runs as if ACK weren't there.

### Pruning

Each chunk of output is handled in order:

1. **Small output passes through as is** (under 30 lines by default).
2. **Prompts are never pruned.** A `[Y/n]`, `(yes/no)` or `Continue?` at the end
   means something is waiting for an answer.
3. **Large output runs through the pruners.** The first one that matches writes a
   short summary. If none match, the output passes through.
4. **The full output is archived** in SQLite with full-text search. The summary
   is a view, never a deletion.

| Input | What ACK keeps | Looks like |
| --- | --- | --- |
| **Python tracebacks** | the exception and the 3 deepest frames in your code; library frames go | `── Traceback ──` with only the frames that matter |
| **Rust, GCC, Clang errors** | each unique error once, with a count | `[Rust build: 32 errors → 8 unique]` |
| **Log floods** | a frequency table when one line is 60% or more of the output | `× 400  WARNING:root:retrying…` |

The banner names the exact command that brings the rest back, so a model that
has never heard of ACK knows what to run:

```text
[ACK] Compressed 256 lines → 8 lines  (full log: ack recall 1)
[Repetitive output: 240 total line(s), 1 unique]
  ×   240  WARNING:sync:retrying payments API (connection reset)

── Traceback ──
  at ~/shop/tools/sync.py:14 in pull
  at ~/shop/tools/sync.py:13 in pull
  at ~/shop/tools/sync.py:8 in fetch
  ↳ ConnectionResetError: payments API closed the connection
```

### The ledger

Every command that goes through `ack exec` gets one row: the command, the folder,
the exit code, how long it took and the real outcome. For tests, the outcome
comes from the runner's own summary line (pytest, unittest, jest, vitest, go,
cargo), so `pytest | tail -3` is recorded as the failure it was, not as `tail`'s
exit code 0. A run that collects no tests is `empty`, never a pass. Rows are hash
chained per session, and secrets such as tokens are redacted before a row is written.

Before any command that can write, ACK snapshots the worktree into a private git
repo under its data folder, never into your `.git`. Commands known to only read
skip the snapshot. Anything ACK doesn't recognise gets one, so a mistake costs a
snapshot, never lost work. `node_modules`, virtualenvs and caches are skipped,
and lock files are kept.

```text
$ ack log
session 7f3a9c · shop · started 12:39 · 8 commands
12:39  python tools/sync.py          exit 1           0.2s   #1
12:39  git status --short                             0.0s
12:39  pytest -q                     pass 4/4         0.4s
12:39  git checkout -- shop/cart.py  vcs 1 file       0.0s
12:39  pytest -q                     fail 1/4         0.4s   regression
12:39  ack restore #4                ack 1 file       0.0s
12:39  pytest -q                     pass 4/4         0.4s   last green
12:39  git commit -qam 'Add tax t..                   0.0s
```

### What the agent is told, and when

ACK prints one line under a command's output in two cases. Both lines are plain
facts plus the command to run, so any model can act on them.

**A git command threw away work that no commit has**, such as `git restore`,
`git checkout -- .`, `git reset --hard` or `git clean`:

```text
ack: this discarded uncommitted work in 1 file that no commit has: shop/cart.py.
     It was saved just before. Bring it back: ack restore 4 --only shop/cart.py
```

**A test that passed now fails.** The line says what changed since, which of
those files exist only in ACK's snapshot and what was installed since. It shows
once per regression.

```text
ack: `pytest` passed at 12:39 and fails now (1 failing).
     Changed since: shop/cart.py. In no commit, only in that snapshot: shop/cart.py. Go back: ack restore --last-green
```

`git stash` keeps its work, so it gets no line. `ACK_LEDGER_RESTORE=0` turns off
both lines and restore.

### Restore

`ack restore --last-green` puts the files back as they were before the last
passing run. `ack restore ID` goes back to before command `ID`, and `--only PATH`
limits it to some files or folders. Before it writes anything, it snapshots the
current state, so `ack restore --undo` puts back exactly the files the restore
changed and leaves later work alone.

It writes only the files that differ. It never touches HEAD, branches, your index
or ignored files. It refuses during a merge or rebase and across a branch switch
(unless `--force`), and it refuses rather than half restoring if anything it
needs is missing. Afterwards it says what it can't undo: commits made since, and
packages installed outside the repo.

### Receipt

`ack receipt` answers one question for a pull request: **is the code in this
commit the code the tests passed on?** It compares the head commit's tree with
the snapshot taken before each full passing run. The comparison is by content, so
an amend, squash or rebase that kept the files keeps the verdict.

```text
$ ack receipt
**ACK receipt** for `25cc6af` · 1 session · 8 commands · 12:39 to 12:39

- **Tested as committed:** `pytest -q` passed 4/4 at 12:39 on this exact code.
- Path to green: 1 failing run, 1 restore.
- Ledger: 8 rows, hash chain intact on the author's machine (head 4f8db8)
```

The verdict is one of: **tested as committed**, **changed after the last pass**
(with the files), **mixed** (a later run on the same code failed), **no pass**
or **unknown**. If the passing run ran fewer tests than the largest run recorded
in the repo, both numbers are shown. A receipt holds command lines and counts,
never output, and redacts tokens and home paths.

`ack receipt --pr` posts it as a comment through the GitHub CLI (`gh`). It shows
you the comment and asks first, and it refuses if the PR is at a different
commit than the one judged.

## Command reference

<details>
<summary><b>All commands and options</b></summary>

**`ack hook install`** / **`ack hook uninstall`** add or remove ACK as Claude
Code's shell prefix in `.claude/settings.local.json`, or `~/.claude/settings.json`
with `--user`. Install refuses if a different prefix is already set, and checks
that the prefix works before saving.

**`ack exec -- <command>`** runs a command, prunes its output and records it.
Options: `--session ID`, `--db`. `--claude` is the form Claude Code's shell
prefix uses; you don't call it yourself.

**`ack log`** shows this session's commands with their outcomes. Options:
`--session`, `--all` (every session in this repo), `--failed`, `--json`, `--db`.

**`ack restore [ID]`** restores the files to before command `ID`, or use
`--last-green` or `--undo`. `--only PATH` (repeatable) restores just those files
or folders. Options: `--dry-run`, `--force` (across a branch switch),
`--any-session`, `--db`.

**`ack receipt`** prints the receipt as Markdown. Options: `--json`,
`--base REF`, `--head REF`, `--session ID`, `--since ISO`, `--verify` (recheck
the hash chains), `--pr [N]`, `--yes`, `--db`. Commands listed under
`[receipt] suites` in `.ack.toml` count as full runs.

**`ack recall <id|query>`** pages a stored log back. A number is an exact handle;
anything else is a search, by default in the current Claude Code session.
Options: `--session`, `--all`, `--limit` (default 1), `--raw` (skip the
escape-sequence cleanup), `--db`.

**`ack search "<query>"`** searches every archived log with FTS5 syntax
(`AND`, `OR`, `NOT`, prefix, phrase), best match first. Options: `--session`,
`--limit` (default 20), `--db`.

**`ack gc`** deletes snapshots older than 14 days (`--keep-days`) and keeps each
snapshot repo under 2 GB. The command log is kept. `ack exec` starts it in the
background at most once a day.

**`ack run -- <command>`** wraps a program's terminal in a pseudo-terminal and
prunes what it prints. It is handy for watching output yourself, but it does not
change what an agent's model reads; use the hook for that. Options:
`--prune-threshold N` (default 30), `--no-annotate`, `--tui` (experimental),
`--db`.

**`ack toc <file>`** prints a file's symbols instead of the whole file (Python
today). **`ack sessions`** lists recent sessions.

The archive lives at `~/.local/share/ack/kernel.db`. Snapshot repos sit next to
it.

</details>

## Architecture

No second LLM, no server, no heavy database.

| Module | Job |
| --- | --- |
| `core/executor.py` | `ack exec`: runs the command on a pipe and streams its output through the pruners |
| `core/orchestrator.py` | `ack run`: the pseudo-terminal wrapper |
| `pruners/shell_pruner.py` | the traceback, build error and log flood pruners |
| `memory/storage.py` | SQLite in WAL mode with an FTS5 index kept in sync by triggers |
| `ledger/capture.py` | the glue between `ack exec` and the ledger; best effort, so a ledger problem never fails a command |
| `ledger/commands.py` | sorts commands into read, test, build, write, install, network, vcs and other |
| `ledger/outcome.py` | reads the test runner's own summary line |
| `ledger/snapshot.py` | the private git repo: alternates to your objects, one index per session |
| `ledger/restore.py`, `ledger/receipt.py` | restore and undo; the receipt and its verdict |
| `cli.py` | the `click` CLI |

### Writing your own pruner

```python
from context_kernel.pruners.base import BasePruner, PrunerMetadata


class MyPruner(BasePruner):
    metadata = PrunerMetadata(name="my_pruner", description="Collapses my tool's output")

    def matches(self, text: str) -> bool:
        return "my-pattern" in text          # cheap check, runs on every chunk

    def compress(self, text: str) -> str | None:
        return summarize(text)               # a summary, or None to pass through
```

Pruners run in order and the first non-`None` result wins, so list specific
pruners before general ones.

## Development

```bash
poetry install
poetry run pytest                                   # 504 tests
poetry run pytest -m "not integration"              # fast unit tests only
poetry run ruff check context_kernel scripts
poetry run mypy context_kernel                      # strict
poetry run python scripts/run_benchmarks.py         # pruning
poetry run python scripts/run_recall_benchmark.py   # recall
poetry run python scripts/run_ledger_benchmark.py   # ledger cost
```

CI runs ruff, mypy, the full suite and the pruning benchmark on Python 3.10 to
3.14, on every push and pull request.

## Roadmap

The goal is a kernel for coding agents: a deterministic layer between the model
and the machine that handles what doesn't need a model and keeps the ground truth
of what actually ran.

- **L1: output reduction** *(shipped)*. Pruning, through the Claude Code hook or
  `ack exec`. Next: native hooks for Codex and Gemini CLI, pytest's own failure
  format, and `\r` progress bars collapsed to their last state.
- **L2: memory and ground truth** *(shipped, growing)*. The archive and
  `ack recall`, so pruning is never a one-way loss. The ledger, so what ran is a
  record and not the model's memory: `ack log`, the regression hint and the
  discard line, `ack restore` and `ack receipt`. Next: flag an agent that says
  "tests pass" when the last recorded run failed, and stop re-paging the same
  error across turns.
- **L3: execution offload** *(exploring)*. Return the recorded result when a test
  or build runs again with nothing changed, report deltas ("2 fixed, 1 new
  failure") instead of full output, and run well-specified sub-tasks outside the
  model.

Issues and PRs against any layer are welcome.

## Limitations

- **POSIX only** (it uses `pty`, `fork` and `termios`). On Windows use WSL.
- **Claude Code first.** `ack hook install` targets Claude Code. Other agents can
  use `ack exec`.
- **pytest's own failure format isn't pruned yet.** Plain Python tracebacks,
  Rust and GCC errors and log floods are.
- **Pruners are heuristics.** They are fast, deterministic and free, and a new
  output format needs a new pruner.
- **Snapshots skip files over 8 MB and folders with more than 5,000 untracked
  files** (counted through subfolders), plus caches and virtualenvs. Restore
  leaves those as they are and says so.
- **Big repos cost more.** A snapshot takes about 0.2 s at 60,000 files. One that
  takes over 1.5 s is skipped, and after two skipped or failed snapshots they stay
  off for the session.
- **Restore can't undo what happened outside the repo:** commits, pushed
  branches, installed packages, databases. It lists the commands it knows about.
- **The receipt is checked on the author's machine.** The hash chain shows the
  ledger wasn't edited after the fact; it is not a signature a reviewer can
  verify on their own.
- **Sandboxed Claude sessions** archive to `$TMPDIR/ack/kernel.db`, because the
  home folder is read only there. The banner's recall command points at it.

## License

[MIT](https://github.com/Vaibhavtripathi7/context_kernel/blob/main/LICENSE) © Vaibhav Tripathi
