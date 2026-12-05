"""Did a test command pass? Read the runner's own summary before the exit code.

Agents pipe test output through `tail`, so the exit code they get back is
tail's. The summary line the runner printed is the honest record; the exit
code is used only when nothing follows the test command in its pipeline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .commands import _parse, _stage_kind

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_PYTEST_LINE = re.compile(
    r"(?:^|=\s)\s*((?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|"
    r"rerun)(?:, )?)+) in [\d.]+s\b.*$",
    re.MULTILINE,
)
_PYTEST_EMPTY = re.compile(r"(?:^|=\s)\s*no tests ran in [\d.]+s", re.MULTILINE)
_PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|errors?)")
_UNITTEST = re.compile(r"^Ran (\d+) tests? in [\d.]+s\s*\n\s*\n(OK|FAILED)([^\n]*)",
                       re.MULTILINE)
_UNITTEST_BAD = re.compile(r"(?:failures|errors)=(\d+)")
_JEST = re.compile(r"^\s*Tests:?\s+(.*)$", re.MULTILINE)
_GO_OK = re.compile(r"^ok[ \t]+\S", re.MULTILINE)
_GO_FAIL = re.compile(r"^FAIL[ \t]+\S", re.MULTILINE)
_CARGO = re.compile(r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed")


@dataclass(frozen=True)
class Summary:
    passed: int
    failed: int


@dataclass(frozen=True)
class Outcome:
    outcome: str
    passed:  int | None
    failed:  int | None
    source:  str


def parse_summaries(tail: bytes) -> list[Summary]:
    text = _ANSI.sub("", tail.decode("utf-8", errors="replace"))
    found: list[Summary] = []
    for match in _PYTEST_LINE.finditer(text):
        counts = {"passed": 0, "failed": 0}
        for num, word in _PYTEST_COUNT.findall(match.group(1)):
            counts["passed" if word == "passed" else "failed"] += int(num)
        found.append(Summary(counts["passed"], counts["failed"]))
    found.extend(Summary(0, 0) for _ in _PYTEST_EMPTY.finditer(text))
    for match in _UNITTEST.finditer(text):
        bad = sum(int(n) for n in _UNITTEST_BAD.findall(match.group(3)))
        found.append(Summary(int(match.group(1)) - bad, bad))
    for match in _JEST.finditer(text):
        line = match.group(1)
        failed = re.search(r"(\d+) failed", line)
        passed = re.search(r"(\d+) passed", line)
        if failed or passed:
            found.append(Summary(int(passed.group(1)) if passed else 0,
                                 int(failed.group(1)) if failed else 0))
    go_ok, go_fail = len(_GO_OK.findall(text)), len(_GO_FAIL.findall(text))
    if go_ok or go_fail:
        found.append(Summary(go_ok, go_fail))
    found.extend(Summary(int(p), int(f)) for p, f in _CARGO.findall(text))
    return found


def exit_code_trustworthy(cmd: str) -> bool:
    """True when the exit code is the test runner's own: the test stage is the
    last thing the command runs."""
    try:
        stages = [s for s in _parse(cmd) if s.words or s.redirects]
    except ValueError:
        return False
    return bool(stages) and _stage_kind(stages[-1]) == "test"


def decide(cmd: str, kind: str, exit_code: int | None, tail: bytes) -> Outcome | None:
    if kind != "test":
        return None
    summaries = parse_summaries(tail)
    if summaries:
        passed = sum(s.passed for s in summaries)
        failed = sum(s.failed for s in summaries)
        if failed:
            verdict = "fail"
        elif passed == 0 or any(s.passed == 0 and s.failed == 0 for s in summaries):
            verdict = "empty" if passed == 0 else "pass"
        else:
            verdict = "pass"
        return Outcome(verdict, passed, failed, "summary")
    if exit_code is None or exit_code >= 128 or not exit_code_trustworthy(cmd):
        return Outcome("unknown", None, None, "none")
    if exit_code == 0:
        return Outcome("pass", None, None, "exit_code")
    if exit_code == 5 and "pytest" in cmd:
        return Outcome("empty", None, None, "exit_code")
    return Outcome("fail", None, None, "exit_code")
