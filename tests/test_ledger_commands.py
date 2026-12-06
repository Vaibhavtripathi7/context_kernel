from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from context_kernel.ledger.commands import (
    classify,
    extract_command,
    is_full_run,
    leading_cd,
    signature,
)


def claude(cmd: str) -> str:
    return (f"source /t/snapshot-bash-1.sh 2>/dev/null || true && eval {shlex.quote(cmd)} "
            "< /dev/null && pwd -P >| /t/cwd")


@pytest.mark.parametrize("cmd", [
    "pytest -x",
    "echo 'hi' | wc -c",
    "python3 -c \"print('a b')\"",
    "for f in *.py; do echo \"$f\"; done",
])
def test_extract_command_round_trips(cmd: str) -> None:
    assert extract_command(claude(cmd)) == cmd


def test_extract_command_without_eval() -> None:
    assert extract_command("pytest -x") is None
    assert extract_command("eval 'unterminated") is None


@pytest.mark.parametrize(("cmd", "kind"), [
    ("ls -la", "read"),
    ("git status", "read"),
    ("git diff HEAD~1", "read"),
    ("pytest -x 2>&1 | tail -20", "test"),
    ("cd a && pytest", "test"),
    ("uv run pytest", "test"),
    ("poetry run pytest -q", "test"),
    ("python -m pytest", "test"),
    ("python3 -m unittest discover", "test"),
    ("npm test", "test"),
    ("pnpm run test", "test"),
    ("go test ./...", "test"),
    ("cargo test", "test"),
    ("make test", "test"),
    ("CI=1 timeout 60 pytest", "test"),
    ("make", "build"),
    ("cargo build --release", "build"),
    ("pip install requests", "install"),
    ("uv add httpx", "install"),
    ("npm install", "install"),
    ("curl -s https://example.com", "network"),
    ("git push origin main", "network"),
    ("git commit -m x", "vcs"),
    ("git checkout -- app.py", "vcs"),
    ("rm -rf build", "write"),
    ("sed -i s/a/b/ f", "write"),
    ("sed s/a/b/ f", "read"),
    ("grep x f > out", "write"),
    ("grep x f > /dev/null", "read"),
    ("grep x f 2>/dev/null", "read"),
    ("find . -name x -delete", "write"),
    ("find . -name '*.py'", "read"),
    ("ruff format .", "write"),
    ("ack recall 3", "ack"),
    ("ack recall 3 | tee f", "write"),
    ("pytest && git commit -am wip", "vcs"),
    ("weird-tool --go", "other"),
    ("echo 'unterminated", "other"),
])
def test_classify(cmd: str, kind: str) -> None:
    assert classify(cmd) == kind


@pytest.mark.parametrize(("cmd", "sig"), [
    ("pytest -x tests/ 2>&1 | tail -5", "pytest tests/"),
    ("pytest tests/ -q", "pytest tests/"),
    ("pytest -k cart", "pytest -k cart"),
    ("python -m pytest -q --tb=short", "pytest"),
    ("python3 -m pytest -x", "pytest"),
    ("/x/.venv/bin/python -m pytest tests", "pytest tests"),
    ("uv run pytest -q", "pytest"),
    ("poetry run pytest -v", "pytest"),
    ("/x/.venv/bin/pytest", "pytest"),
    ("npx vitest run", "vitest run"),
    ("go test ./...", "go test ./..."),
    ("cd sub && pytest -v", "pytest"),
    ("npm test", "npm test"),
    ("ls", None),
])
def test_signature(cmd: str, sig: str | None) -> None:
    assert signature(cmd) == sig


@pytest.mark.parametrize(("sig", "full"), [
    ("pytest", True),
    ("pytest tests/", True),
    ("pytest -k cart", False),
    ("pytest -m slow", False),
    ("pytest tests/test_a.py", False),
    ("pytest tests/test_a.py::test_x", False),
    ("npm test", True),
    ("go test ./...", True),
    ("go test -run TestX ./...", False),
])
def test_is_full_run(sig: str, full: bool) -> None:
    assert is_full_run(sig) is full


def test_leading_cd() -> None:
    assert leading_cd("cd sub/repo && pytest") == "sub/repo"
    assert leading_cd("cd 'my dir'; ls") == "my dir"
    assert leading_cd("pytest") is None
    assert leading_cd("cd") is None


@pytest.mark.parametrize(("cmd", "kind"), [
    ("awk -i inplace '{print}' f", "write"),
    ("gawk -i inplace '{print}' f", "write"),
    ("awk '{print $1}' f", "read"),
    ("sort -o f f", "write"),
    ("sort --output=f f", "write"),
    ("sort f", "read"),
    ("source ./setup.sh", "other"),
    (". ./setup.sh", "other"),
])
def test_classify_hidden_writes(cmd: str, kind: str) -> None:
    assert classify(cmd) == kind


@pytest.mark.parametrize(("sig", "full"), [
    ("pytest tests", True),
    ("pytest test/", True),
    ("pytest tests/unit", False),
    ("pytest tests/unit/", False),
    ("pytest src/pkg/tests", False),
])
def test_is_full_run_nested_dirs(sig: str, full: bool) -> None:
    assert is_full_run(sig) is full


def test_claude_wrapper_source_does_not_count(tmp_path: Path) -> None:
    from context_kernel.ledger.commands import extract_command
    from tests.conftest import claude_script
    assert classify(extract_command(claude_script("ls -la", tmp_path)) or "") == "read"
