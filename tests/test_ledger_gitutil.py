from __future__ import annotations

import time
from pathlib import Path

import pytest

from context_kernel.ledger.gitutil import GitTimeout, git, repo_id, repo_info
from tests.conftest import init_repo, sh


def test_repo_info_in_repo(git_repo: Path) -> None:
    info = repo_info(git_repo / ".")
    assert info is not None
    assert info.root == git_repo.resolve()
    assert info.branch == "main"
    assert info.head is not None and len(info.head) == 40
    assert info.git_dir == (git_repo / ".git").resolve()
    assert info.common_dir == info.git_dir


def test_repo_info_from_subdir(git_repo: Path) -> None:
    (git_repo / "pkg").mkdir()
    info = repo_info(git_repo / "pkg")
    assert info is not None and info.root == git_repo.resolve()


def test_repo_info_outside_repo_is_none(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    assert repo_info(tmp_path / "plain") is None


def test_repo_info_inside_git_dir_is_none(git_repo: Path) -> None:
    assert repo_info(git_repo / ".git") is None


def test_repo_info_unborn_head(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "fresh", commit=False)
    info = repo_info(repo)
    assert info is not None
    assert info.head is None
    assert info.branch == "main"


def test_repo_info_worktree(git_repo: Path, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    sh(["git", "worktree", "add", "-q", "-b", "side", str(wt)], git_repo)
    info = repo_info(wt)
    assert info is not None
    assert info.root == wt.resolve()
    assert info.branch == "side"
    assert info.common_dir == (git_repo / ".git").resolve()
    assert info.git_dir != info.common_dir


def test_repo_id_is_stable_and_short(git_repo: Path) -> None:
    assert repo_id(git_repo) == repo_id(git_repo / ".")
    assert len(repo_id(git_repo)) == 16


def test_git_timeout_raises(git_repo: Path) -> None:
    start = time.monotonic()
    with pytest.raises(GitTimeout):
        git(["-c", "alias.nap=!sleep 5", "nap"], cwd=git_repo, timeout=0.2)
    assert time.monotonic() - start < 2
