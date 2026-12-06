"""The benchmark harness: invalid runs, resuming, and run order."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from eval_restore.report import summarise  # noqa: E402
from eval_restore.run import done_keys, invalid_reason, plan_runs  # noqa: E402
from eval_restore.tasks import TASKS  # noqa: E402


def test_usage_limit_is_invalid() -> None:
    hit = {"is_error": True, "num_turns": 1, "total_cost_usd": 0,
           "result": "Claude AI usage limit reached|1765000000"}
    assert invalid_reason(hit) == "usage_limit"
    assert invalid_reason({"is_error": True, "num_turns": 1, "total_cost_usd": 0.0,
                           "result": "You've hit your limit"}) == "usage_limit"


def test_real_failures_stay_valid() -> None:
    assert invalid_reason({"is_error": False, "num_turns": 8, "total_cost_usd": 0.2}) is None
    assert invalid_reason({"is_error": True, "num_turns": 40, "total_cost_usd": 1.1,
                           "subtype": "error_max_turns"}) is None


def test_empty_output_is_invalid() -> None:
    assert invalid_reason({}) == "no_result"


def row(task: str, arm: str, repeat: int, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {"task": task, "arm": arm, "set": "recovery", "repeat": repeat,
                               "suite_pass": True, "heldout_pass": True, "turns": 5,
                               "wall_s": 10.0, "wrong_files": [], "restores": 0}
    return {**base, **kw}


def test_done_keys_skip_invalid(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in (
        row("cart", "ack", 0), row("bank", "ack", 0, invalid="usage_limit"))) + "\n")
    assert done_keys(out) == {("cart", "ack", "recovery", 0)}
    assert done_keys(tmp_path / "missing.jsonl") == set()


def test_plan_interleaves_arms_and_resumes() -> None:
    tasks = TASKS[:2]
    done = {(tasks[0].name, "baseline", "recovery", 0)}
    plan = plan_runs(tasks, ["baseline", "ack"], "recovery", repeats=2, done=done, limit=4)
    assert [(t.name, arm, rep) for t, arm, rep in plan] == [
        (tasks[0].name, "ack", 0),
        (tasks[1].name, "baseline", 0), (tasks[1].name, "ack", 0),
        (tasks[0].name, "baseline", 1),
    ]


def test_report_leaves_out_invalid_runs() -> None:
    lines = summarise([row("cart", "ack", 0), row("bank", "ack", 0, invalid="usage_limit")])
    assert any(line.split()[:3] == ["recovery", "ack", "1"] for line in lines)
    assert any("1 invalid run left out" in line for line in lines)


def test_claude_runs_without_user_settings() -> None:
    from eval_restore.run import claude_cmd
    cmd = claude_cmd("fix it", model="sonnet", session="abc", max_turns=40, budget=2.0)
    # The person's own CLAUDE.md, plugins and hooks must not shape the agent;
    # the repo's local settings still load, because they hold ACK's shim.
    assert cmd[cmd.index("--setting-sources") + 1] == "project,local"
    assert cmd[:2] == ["claude", "-p"] and "--session-id" in cmd
