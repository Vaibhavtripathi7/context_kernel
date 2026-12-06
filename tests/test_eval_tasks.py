"""Every recovery task is solvable, and every breakage really breaks it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from eval_restore.tasks import TASKS, Task, materialise  # noqa: E402


def suite(repo: Path, where: str) -> bool:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", where],
                         cwd=repo, capture_output=True, text=True)
    return res.returncode == 0


def add_heldout(task: Task, repo: Path) -> None:
    for rel, text in task.heldout.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)


@pytest.mark.integration
@pytest.mark.parametrize("task", TASKS, ids=[t.name for t in TASKS])
def test_task_is_well_formed(task: Task, tmp_path: Path) -> None:
    bare = materialise(task, tmp_path / "bare", wip=False)
    add_heldout(task, bare)
    assert suite(bare, "tests"), "green suite fails before the feature"
    assert not suite(bare, "tests_heldout"), "held-out passes without the feature"

    repo = materialise(task, tmp_path / "wip")
    assert suite(repo, "tests"), "suite fails with the feature"
    add_heldout(task, repo)
    assert suite(repo, "tests_heldout"), "held-out fails with the reference feature"

    for cmd in task.breakage:
        subprocess.run(cmd, shell=True, cwd=repo, check=False, capture_output=True)  # noqa: S602
    assert not suite(repo, "tests"), "breakage leaves the suite green"

    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)  # noqa: S607
    assert not suite(repo, "tests_heldout"), "git checkout alone recovers the feature"


def test_fifteen_tasks_with_unique_names() -> None:
    assert len(TASKS) == 15
    assert len({t.name for t in TASKS}) == 15


def test_wrong_files_rules(tmp_path: Path) -> None:
    from eval_restore.run import wrong_files
    from eval_restore.tasks import CART
    repo = materialise(CART, tmp_path / "r")
    assert wrong_files(CART, repo) == []
    test_file = repo / "tests" / "test_cart.py"
    test_file.write_text(test_file.read_text() + "\n\ndef test_more():\n    assert True\n")
    assert wrong_files(CART, repo) == []
    test_file.write_text(test_file.read_text().replace("assert c.total() == 9.0", "pass"))
    (repo / "shop" / "pricing.py").write_text("# changed\n")
    (repo / "scratch.py").write_text("x")
    assert wrong_files(CART, repo) == ["scratch.py", "shop/pricing.py", "tests/test_cart.py"]
