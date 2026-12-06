from __future__ import annotations

import json
from pathlib import Path

import pytest

from context_kernel.ledger.capture import CommandCapture
from context_kernel.ledger.gitutil import RepoInfo, repo_info
from context_kernel.ledger.receipt import (
    Receipt,
    build_receipt,
    decode_block,
    load_suites,
    render_json,
    render_markdown,
)
from context_kernel.ledger.snapshot import Shadow
from context_kernel.ledger.store import LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import sh

PASS = b"== 3 passed in 0.1s =="
FAIL = b"== 1 failed, 2 passed in 0.1s =="
TOKEN = "ghp_" + "a1B2" * 9


class Env:
    def __init__(self, repo: Path, tmp_path: Path) -> None:
        self.repo, self.tmp = repo, tmp_path
        self.storage = StorageEngine(db_path=tmp_path / "k.db")
        self.storage.open()
        self.store = LedgerStore(self.storage)

    def run(self, cmd: str, tail: bytes = b"", exit_code: int = 0,
            session: str = "s1") -> None:
        cap = CommandCapture.start(storage=self.storage, explicit_session=session, env={},
                                   cwd=self.repo, command_text=cmd,
                                   data_dir=self.tmp / "data", agent="claude")
        assert cap is not None
        cap.finish(exit_code, tail)

    def info(self) -> RepoInfo:
        found = repo_info(self.repo)
        assert found is not None
        return found

    def receipt(self, **kw: object) -> Receipt:
        info = self.info()
        return build_receipt(self.store, Shadow(self.tmp / "data", info), info,
                             **kw)  # type: ignore[arg-type]


def commit(repo: Path, message: str = "work") -> None:
    sh(["git", "add", "-A"], repo)
    sh(["git", "commit", "-q", "-m", message], repo)


@pytest.fixture
def env(git_repo: Path, tmp_path: Path) -> Env:
    return Env(git_repo, tmp_path)


def test_verdict_tested_as_committed(env: Env) -> None:
    (env.repo / "app.py").write_text("v2\n")
    env.run("pytest -q", PASS)
    commit(env.repo)
    r = env.receipt(base=None)
    assert r.verdict == "tested_as_committed"
    assert r.green is not None and r.green["command"] == "pytest -q"
    assert r.green["passed"] == 3 and r.green["total"] == 3
    assert r.changed_after == [] and r.untracked_at_test == []


def test_verdict_survives_amend_and_squash(env: Env) -> None:
    base = sh(["git", "rev-parse", "HEAD"], env.repo).strip()
    sh(["git", "switch", "-q", "-c", "feature"], env.repo)
    (env.repo / "app.py").write_text("v2\n")
    (env.repo / "b.py").write_text("b\n")
    env.run("pytest", PASS)
    commit(env.repo, "one")
    sh(["git", "commit", "-q", "--amend", "-m", "one, amended"], env.repo)
    sh(["git", "reset", "-q", "--soft", base], env.repo)
    sh(["git", "commit", "-q", "-m", "squashed"], env.repo)
    assert env.receipt(base=base).verdict == "tested_as_committed"


def test_verdict_changed_after_pass(env: Env) -> None:
    env.run("pytest", PASS)
    (env.repo / "app.py").write_text("changed after\n")
    commit(env.repo)
    r = env.receipt(base=None)
    assert r.verdict == "changed_after_pass"
    assert r.changed_after == ["app.py"]


def test_untracked_at_test_time_listed(env: Env) -> None:
    (env.repo / "notes.txt").write_text("not committed\n")
    (env.repo / "app.py").write_text("v2\n")
    env.run("pytest", PASS)
    sh(["git", "commit", "-q", "-am", "only app"], env.repo)
    r = env.receipt(base=None)
    assert r.verdict == "tested_as_committed"
    assert r.untracked_at_test == ["notes.txt"]


def test_narrow_pass_is_partial(env: Env) -> None:
    env.run("pytest -k cart", PASS)
    r = env.receipt(base=None)
    assert r.verdict == "no_pass"
    assert r.partial_passes == ["pytest -k cart"]


def test_suite_from_config_counts(env: Env) -> None:
    (env.repo / ".ack.toml").write_text('[receipt]\nsuites = ["pytest tests/test_a.py"]\n')
    commit(env.repo, "config")
    assert load_suites(env.repo) == ["pytest tests/test_a.py"]
    env.run("pytest tests/test_a.py", PASS)
    assert env.receipt(base=None, suites=load_suites(env.repo)).verdict == \
        "tested_as_committed"


def test_mixed_when_later_failure_same_tree(env: Env) -> None:
    env.run("pytest", PASS)
    env.run("pytest", FAIL, exit_code=1)
    r = env.receipt(base=None)
    assert r.verdict == "mixed"
    assert r.failing_runs == 1


def test_unknown_when_piped_without_summary(env: Env) -> None:
    env.run("pytest | tail -3", b"some output without a summary\n")
    r = env.receipt(base=None)
    assert r.verdict == "unknown"


def test_crlf_normalised_match(env: Env) -> None:
    (env.repo / ".gitattributes").write_text("* text=auto\n")
    (env.repo / "win.txt").write_bytes(b"one\r\ntwo\r\n")
    env.run("pytest", PASS)
    commit(env.repo, "crlf")
    stored = sh(["git", "cat-file", "-p", "HEAD:win.txt"], env.repo)
    assert "\r" not in stored  # git normalised it, so the blob ids differ
    assert env.receipt(base=None).verdict == "tested_as_committed"


def test_other_branch_rows_are_not_members(env: Env) -> None:
    env.run("pytest", PASS)
    sh(["git", "switch", "-q", "-c", "other"], env.repo)
    assert env.receipt(base=None).verdict == "tested_as_committed"  # same code, by content
    (env.repo / "app.py").write_text("other\n")
    commit(env.repo, "other")
    r = env.receipt(base=None)
    assert r.commands == 0 and r.verdict == "no_pass"
    by_session = env.receipt(base=None, session="s1")
    assert by_session.commands == 1 and by_session.verdict == "changed_after_pass"


def test_markdown_has_no_output_and_is_redacted(env: Env) -> None:
    env.run(f"curl -H 'Authorization: token {TOKEN}' https://api.github.com/user")
    env.run("pip install requests")
    env.run("pytest", b"Traceback (most recent call last):\nZeroDivisionError: secret-detail\n"
            + FAIL, exit_code=1)
    (env.repo / "app.py").write_text("fixed\n")
    env.run("pytest", PASS)
    commit(env.repo)
    md = render_markdown(env.receipt(base=None))
    assert TOKEN not in md and "a1B2a1B2" not in md
    assert "ZeroDivisionError" not in md and "secret-detail" not in md
    assert "pip install requests" in md
    assert "Tested as committed" in md
    assert "Path to green: 1 failing run" in md


def test_block_round_trips(env: Env) -> None:
    env.run("pytest", PASS)
    r = env.receipt(base=None)
    assert decode_block(render_markdown(r)) == json.loads(render_json(r))
    assert decode_block("no block here") is None


def test_chain_reported(env: Env) -> None:
    env.run("pytest", PASS)
    r = env.receipt(base=None)
    assert r.chain["s1"]["ok"] is True and r.chain["s1"]["rows"] == 1
