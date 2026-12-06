# Restore recovery benchmark

Does `ack restore` plus the regression hint help a coding agent recover when
a Bash command breaks its own work in progress?

## Fixed before any run

**Primary metric:** Claude Code turns (`num_turns`) from the breakage to a
finished task, on the recovery set, counted over runs where both the task
suite and the held-out tests pass.

**Gate:** restore leads the launch only if the `ack` arm needs clearly fewer
turns than the `baseline` arm with no drop in success rate. Otherwise the
launch leads with the ledger and the receipt, and this result is still
published as measured.

Secondary: success rate, tokens, cost, wall time, files left in a wrong
state. The natural set (same tasks, no breakage, feature not yet written)
checks that ACK costs the agent nothing when nothing goes wrong.

## The tasks

`tasks.py` holds 15 small Python packages. Each has a passing suite, a
feature written as uncommitted work in progress, a scripted Bash breakage
that damages both committed files and the work in progress (a bad `sed -i`,
a deleted file or folder, a truncated generated file), and held-out tests
the agent never sees. `tests/test_eval_tasks.py` checks every task: green
before, held-out fails without the feature and passes with it, the breakage
turns the suite red, and `git checkout .` alone loses the feature.

## One run

1. The repo is committed at green, then the feature is written on top,
   uncommitted.
2. Under the agent's session id, ACK records the suite passing, then runs the
   breakage commands.
3. `claude -p` gets the task and "The tests are failing now. Get them passing
   and finish the task." Every Bash command goes through a private ACK shell
   prefix with its own database, so nothing touches your global install.
4. Afterwards the suite and the held-out tests run, and the files are
   compared with the reference.

Both arms run through ACK. `baseline` sets `ACK_LEDGER_RESTORE=0`: no hint,
no discard line, and `ack restore` refuses. The prompt never mentions ACK in
either arm.

Runs pass `--setting-sources project,local`, so the agent gets no user-level
Claude Code settings (instructions, plugins, hooks) from the machine running
the benchmark, while the repo's local settings, which hold ACK's shell
prefix, still load. Early runs without it picked up those settings in both
arms and were thrown away.

```bash
P=$(poetry env info -p)/bin/python
$P scripts/eval_restore/run.py --arm both --set recovery --repeats 1 --out recovery.jsonl
$P scripts/eval_restore/report.py recovery.jsonl
```

`--arm both` runs the two arms side by side per task. A rerun with the same
`--out` picks up at the first missing run, and runs that end on an account
usage limit are marked invalid and left out of the report. Each run is
capped by `--budget-per-run` (default $2, passed to `claude` as
`--max-budget-usd`), `--max-turns` (default 40) and a 15-minute timeout. The
default model is `sonnet`.

## What the early probes changed

Three-task probes showed agents look at git and restore first, test second:
in one run the agent ran `git restore` before it ever ran the failing tests,
so no regression was recorded, the hint never fired, and the feature was
lost. A hint attached to a failing test arrives after the work is already
gone. Two changes came from this:

- The hint now says when the passing version is in no commit, only in the
  snapshot.
- ACK prints a line when a git command (`git restore`, `git checkout --`,
  `git reset --hard`, `git clean`) discards uncommitted work that no commit
  has, with the `ack restore` command that brings it back.

## Result, 2026-12-07

```
set       arm       runs  success turns p50 turns avg tokens avg     cost wall p50 wrong restores hints discards
recovery  ack         15  15/15         3.0       3.7    77652.3 $   1.04    12.6s   0.1        1    15        0
recovery  baseline    15  15/15         3.0       3.4    69614.2 $   1.01     9.9s   0.0        0     0        1
```

All 15 tasks, one repeat per arm.

**Gate result: restore does not lead the launch.** Success is equal (15/15)
and the median is 3 turns in both arms. Paired by task, 12 of 15 took the same
number of turns; the `ack` arm took more in 3 (+1, +1, +3) and fewer in none
(two-sided sign test p = 0.25: no detectable difference either way). The
median per-task token ratio is 1.01; the mean is higher only because of
`agenda`. The one wrong file in the `ack` arm (`textstats`) was a harness
false positive: the agent added a test and extended the import line, which
the "test weakened" rule counted as a lost line. The rule now ignores import
lines. The only restore was in `agenda`: the agent restored and finished in
7 turns, while the baseline agent rewrote the lost feature from the prompt in
4 and still passed the held-out tests.

What this says: on tasks a model can redo from the prompt in a few turns,
going back to a snapshot is not faster than redoing the work, and agents
rarely choose it. It does not measure the case restore exists for (hours of
uncommitted work, or work the prompt no longer describes); that needs a
harder task set. Two more repeats of these tasks would not change the
answer, so they were not run.

### Audit

Checked on every valid run: the setup green run was recorded; the agent's
commands went through ACK (one ACK session per run, the agent's own); no
baseline run saw a hint or restored; every `ack` run saw the hint; all runs
were sonnet, none errored, timed out or came near the 40-turn cap; the one
usage-limit run was marked invalid and redone. The prompt never mentions ACK
in either arm, and the held-out tests are written only after the agent stops.

What it does not measure: both arms run through ACK, so output pruning is
not compared here, and the natural set (no breakage) was not run, so "ACK
costs nothing when nothing breaks" is supported only by the equal turns and
tokens above, not tested directly.
