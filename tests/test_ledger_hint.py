from __future__ import annotations

import sys
from pathlib import Path

import pytest

from context_kernel.ledger.capture import CommandCapture
from context_kernel.ledger.hint import regression_hint
from context_kernel.memory.storage import StorageEngine
from tests.conftest import claude_script, run_ack

PASS = b"== 3 passed in 0.1s =="
FAIL = b"== 1 failed, 2 passed in 0.1s =="


def run(repo: Path, tmp_path: Path, cmd: str, tail: bytes = b"") -> tuple[CommandCapture, bytes]:
    storage = StorageEngine(db_path=tmp_path / "k.db")
    storage.open()
    cap = CommandCapture.start(storage=storage, explicit_session="s", env={}, cwd=repo,
                               command_text=cmd, data_dir=tmp_path / "data", agent="claude")
    assert cap is not None
    return cap, cap.finish(0, tail)


def test_hint_after_regression(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest -x", PASS)
    (git_repo / "app.py").write_text("broken\n")
    (git_repo / "new.py").write_text("n\n")
    _, out = run(git_repo, tmp_path, "pytest -q 2>&1 | tail -3", FAIL)
    text = out.decode()
    assert text.startswith("ack: `pytest` passed at ")
    assert "and fails now (1 failing)." in text
    assert "Changed since: app.py, new.py." in text
    assert "Go back: ack restore --last-green" in text


def test_hint_once_per_green(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest", PASS)
    (git_repo / "app.py").write_text("broken\n")
    _, first = run(git_repo, tmp_path, "pytest", FAIL)
    _, second = run(git_repo, tmp_path, "pytest", FAIL)
    assert first and second == b""


def test_hint_says_when_nothing_changed(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest", PASS)
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert b"No files changed since that run." in out


def test_no_hint_without_earlier_pass(git_repo: Path, tmp_path: Path) -> None:
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert out == b""


def test_no_hint_for_different_signature(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest -k cart", PASS)
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert out == b""


def test_hint_lists_at_most_five_files(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest", PASS)
    for i in range(7):
        (git_repo / f"m{i}.py").write_text(str(i))
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert b"m4.py (7 files)." in out and b"m5.py" not in out


def test_regression_hint_none_for_pass(git_repo: Path, tmp_path: Path) -> None:
    cap, _ = run(git_repo, tmp_path, "pytest", PASS)
    row = cap.store.get(cap.row_id)
    assert row is not None
    assert regression_hint(cap.store, cap.shadow, row, set()) is None


@pytest.mark.integration
def test_hint_written_before_handoff(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "test_app.py").write_text(
        "from app import total\n\ndef test_total():\n    assert total([1, 2]) == 3\n")
    db = str(tmp_path / "k.db")
    py = f"{sys.executable} -m pytest -q -p no:cacheprovider"
    for cmd in (f"{py} 2>&1 | tail -2", "sed -i 's/sum(xs)/sum(xs) - 1/' app.py",
                f"{py} 2>&1 | tail -2; (sleep 1; echo late) &"):
        res = run_ack(["exec", "--claude", "--db", db, claude_script(cmd, tmp_path)], git_repo)
    out = res.stdout
    assert "fails now" in out and "late" in out
    assert out.index("fails now") < out.index("late")
    assert f"restore --last-green --db {db}" in out


def test_no_hint_when_restore_disabled(git_repo: Path, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACK_LEDGER_RESTORE", "0")
    run(git_repo, tmp_path, "pytest", PASS)
    (git_repo / "app.py").write_text("broken\n")
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert out == b""


def test_hint_matches_across_runners(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest -q", PASS)
    (git_repo / "app.py").write_text("broken\n")
    _, out = run(git_repo, tmp_path, "python3 -m pytest -x 2>&1 | tail -3", FAIL)
    assert b"`pytest` passed at" in out


def test_hint_names_work_only_the_snapshot_has(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / "app.py").write_text("def total(xs):\n    return sum(xs)\n\n# wip\n")
    (git_repo / "feature.py").write_text("new work\n")
    (git_repo / "README").write_text("committed\n")
    run(git_repo, tmp_path, "pytest", PASS)
    (git_repo / "app.py").unlink()
    (git_repo / "feature.py").unlink()
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    text = out.decode()
    assert "In no commit, only in that snapshot: app.py, feature.py." in text
    assert "README" not in text.split("only in that snapshot")[1]


def test_hint_omits_snapshot_line_when_all_committed(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest", PASS)
    (git_repo / "app.py").write_text("broken\n")
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert b"only in that snapshot" not in out


def test_hint_names_installs_since_green(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pytest", PASS)
    run(git_repo, tmp_path, "pip install requests==2.0")
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    text = out.decode()
    assert "No files changed since that run." in text
    assert "Installed since: pip install requests==2.0." in text


def test_hint_without_installs_has_no_install_line(git_repo: Path, tmp_path: Path) -> None:
    run(git_repo, tmp_path, "pip install requests")
    run(git_repo, tmp_path, "pytest", PASS)
    (git_repo / "app.py").write_text("broken\n")
    _, out = run(git_repo, tmp_path, "pytest", FAIL)
    assert b"Installed since" not in out
