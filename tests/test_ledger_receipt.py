from __future__ import annotations

import base64
import json
import re
import sqlite3
from pathlib import Path

import pytest

from context_kernel.ledger.capture import CommandCapture
from context_kernel.ledger.gitutil import RepoInfo, repo_info
from context_kernel.ledger.receipt import (
    Receipt,
    _suites_line,
    build_receipt,
    load_suites,
    render_json,
    render_markdown,
)
from context_kernel.ledger.restore import restore
from context_kernel.ledger.snapshot import Shadow
from context_kernel.ledger.store import LedgerStore
from context_kernel.memory.storage import StorageEngine
from tests.conftest import run_ack, sh

PASS = b"== 3 passed in 0.1s =="
FAIL = b"== 1 failed, 2 passed in 0.1s =="
TOKEN = "ghp_" + "a1B2" * 9


class Env:
    def __init__(self, repo: Path, tmp_path: Path) -> None:
        self.repo, self.tmp = repo, tmp_path
        # The database sits in the data dir, as it does for `ack exec`.
        self.db = tmp_path / "data" / "k.db"
        self.storage = StorageEngine(db_path=self.db)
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


def decode_block(markdown: str) -> object:
    """The receipt's machine-readable block, as a bot reading the PR would."""
    match = re.search(r"<!-- ack-receipt:v1 ([A-Za-z0-9+/=]+) -->", markdown)
    return json.loads(base64.b64decode(match.group(1))) if match else None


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


# ── ack receipt (task 17) ──────────────────────────────────────────────────

FAKE_GH = """#!/bin/sh
printf '%s\\n' "$*" >> "$GH_LOG"
case "$*" in
  "api repos/{owner}/{repo}/issues/7/comments"*) printf '%s' "$GH_COMMENTS" ;;
  "pr view 7 --json headRefOid"*) printf '%s\n' "$GH_HEAD" ;;
  *) cat > /dev/null ;;
esac
"""


def fake_gh(tmp_path: Path, comments: str = "[]", head: str = "") -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH)
    (bin_dir / "gh").chmod(0o755)
    import os
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}", "GH_LOG": str(tmp_path / "gh.log"),
            "GH_COMMENTS": comments, "GH_HEAD": head}


def head_of(repo: Path) -> str:
    return sh(["git", "rev-parse", "HEAD"], repo).strip()


def gh_calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "gh.log"
    return log.read_text().splitlines() if log.exists() else []


@pytest.mark.integration
def test_cli_receipt_markdown(env: Env) -> None:
    (env.repo / "app.py").write_text("v2\n")
    env.run("pytest", PASS)
    commit(env.repo)
    res = run_ack(["receipt", "--db", str(env.db)], env.repo)
    assert res.returncode == 0, res.stderr
    assert "**Tested as committed:**" in res.stdout
    assert decode_block(res.stdout)["verdict"] == "tested_as_committed"  # type: ignore[index]
    data = json.loads(run_ack(["receipt", "--json", "--db", str(env.db)], env.repo).stdout)
    assert data["verdict"] == "tested_as_committed" and data["commands"] == 1


@pytest.mark.integration
def test_cli_receipt_verify_detects_tamper(env: Env) -> None:
    env.run("pytest", PASS)
    env.run("ls")
    ok = run_ack(["receipt", "--verify", "--db", str(env.db)], env.repo)
    assert ok.returncode == 0 and "s1: ok, 2 rows" in ok.stdout
    con = sqlite3.connect(env.db)
    con.execute("UPDATE commands SET command_text = 'pytest -k nothing' WHERE seq = 1")
    con.commit()
    bad = run_ack(["receipt", "--verify", "--db", str(env.db)], env.repo)
    assert bad.returncode == 1 and "s1: BROKEN" in bad.stdout


@pytest.mark.integration
def test_cli_receipt_pr_requires_confirmation(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    res = run_ack(["receipt", "--pr", "7", "--db", str(env.db)], env.repo, input="n\n",
                  env=fake_gh(tmp_path, head=head_of(env.repo)))
    assert "Post this to PR #7?" in res.stdout
    assert "ACK receipt" in res.stdout
    assert not any(c.startswith(("pr comment", "api -X PATCH")) for c in gh_calls(tmp_path))
    assert res.returncode == 1


@pytest.mark.integration
def test_cli_receipt_pr_creates_comment(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    res = run_ack(["receipt", "--pr", "7", "--yes", "--db", str(env.db)], env.repo,
                  env=fake_gh(tmp_path, head=head_of(env.repo)))
    assert res.returncode == 0, res.stderr
    assert "pr comment 7 --body-file -" in gh_calls(tmp_path)


@pytest.mark.integration
def test_cli_receipt_pr_updates_existing_comment(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    existing = json.dumps([{"id": 11, "body": "hello"},
                           {"id": 42, "body": "old\n<!-- ack-receipt:v1 e30= -->"}])
    res = run_ack(["receipt", "--pr", "7", "--yes", "--db", str(env.db)], env.repo,
                  env=fake_gh(tmp_path, existing, head=head_of(env.repo)))
    assert res.returncode == 0, res.stderr
    calls = gh_calls(tmp_path)
    assert any(c.startswith("api -X PATCH repos/{owner}/{repo}/issues/comments/42") for c in calls)
    assert not any(c.startswith("pr comment") for c in calls)


@pytest.mark.integration
def test_cli_receipt_pr_gh_failing(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    gh_env = fake_gh(tmp_path)
    (tmp_path / "bin" / "gh").write_text("#!/bin/sh\necho 'HTTP 401: Bad credentials' >&2\n"
                                         "exit 1\n")
    res = run_ack(["receipt", "--pr", "7", "--yes", "--db", str(env.db)], env.repo,
                  env=gh_env)
    assert res.returncode == 1
    assert res.stderr.startswith("ack: ") and "401" in res.stderr


def test_mixed_despite_untracked_artifact(env: Env) -> None:
    env.run("pytest", PASS)
    (env.repo / ".coverage").write_text("artifact from the run\n")
    env.run("pytest", FAIL, exit_code=1)
    assert env.receipt(base=None).verdict == "mixed"


def test_markdown_names_the_commit_it_judged(env: Env) -> None:
    env.run("pytest", PASS)
    md = render_markdown(env.receipt(base=None))
    assert f"`{head_of(env.repo)[:7]}`" in md.splitlines()[0]


def test_markdown_does_not_offer_reader_a_check_they_cannot_run(env: Env) -> None:
    env.run("pytest", PASS)
    md = render_markdown(env.receipt(base=None))
    assert "--verify" not in md and "on the author's machine" in md


@pytest.mark.integration
def test_cli_receipt_pr_refuses_when_pr_is_at_another_commit(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    res = run_ack(["receipt", "--pr", "7", "--yes", "--db", str(env.db)], env.repo,
                  env=fake_gh(tmp_path, head="f" * 40))
    assert res.returncode == 1
    assert "push" in res.stderr and "fffffff" in res.stderr
    assert not any(c.startswith(("pr comment", "api -X PATCH")) for c in gh_calls(tmp_path))


@pytest.mark.integration
def test_cli_receipt_pr_head_unknown(env: Env, tmp_path: Path) -> None:
    env.run("pytest", PASS)
    res = run_ack(["receipt", "--pr", "7", "--yes", "--db", str(env.db)], env.repo,
                  env=fake_gh(tmp_path))
    assert res.returncode == 1 and "could not read the commit PR #7 is at" in res.stderr


def test_receipt_shows_a_smaller_run_than_usual(env: Env) -> None:
    env.run("pytest", b"== 487 passed in 9.0s ==")
    env.run("pytest tests", b"== 40 passed in 0.4s ==")
    r = env.receipt(base=None)
    assert r.verdict == "tested_as_committed" and r.green is not None
    assert r.green["total"] == 40 and r.green["largest"] == 487
    assert "the largest run recorded in this repo ran 487" in render_markdown(r)


def test_receipt_quiet_when_run_is_the_largest(env: Env) -> None:
    env.run("pytest", PASS)
    assert "largest run" not in render_markdown(env.receipt(base=None))


@pytest.mark.parametrize(("text", "suites"), [
    ('[receipt]\nsuites = ["pytest tests/test_a.py", "make test"]\n',
     ["pytest tests/test_a.py", "make test"]),
    ('[other]\nsuites = ["no"]\n[receipt]  # full runs\nsuites = ["tox"]  # all envs\n',
     ["tox"]),
    ("[receipt]\n", []),
])
def test_python310_suites_reader(text: str, suites: list[str]) -> None:
    assert _suites_line(text) == suites


def test_python310_suites_reader_rejects_garbage() -> None:
    with pytest.raises((ValueError, SyntaxError)):
        _suites_line("[receipt]\nsuites = [unclosed\n")


def test_restore_run_through_ack_exec_counts_once(env: Env) -> None:
    env.run("pytest -q", PASS)
    (env.repo / "app.py").write_text("broken\n")
    env.run("pytest -q", FAIL, exit_code=1)
    green = next(r for r in env.store.session_rows("s1") if r.outcome == "pass")
    # An agent's `ack restore` goes through `ack exec` (one row for the command it
    # typed) and the restore writes its own row with the undo point.
    env.run("ack restore --last-green")
    restore(store=env.store, shadow=Shadow(env.tmp / "data", env.info()), repo=env.info(),
            session_id="s1", target_tree=green.pre_tree or "", target=green,
            dry_run=False, force=False, label="ack restore --last-green")
    assert env.receipt(base=None).restores == 1


def test_receipt_counts_read_commands(env: Env) -> None:
    # Reads skip the git lookups, so they store no branch; they still ran here.
    env.run("pytest -q", PASS)
    env.run("git status --short")
    env.run("cat app.py")
    receipt = env.receipt(base=None)
    assert receipt.commands == 3
    assert "3 commands" in render_markdown(receipt)
