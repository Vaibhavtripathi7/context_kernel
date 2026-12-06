"""Run git with a hard timeout, and find the repo a directory belongs to.

Every git call the ledger makes goes through git() so a slow or stuck git can
never hold up the agent's command for longer than the caller allows.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_QUIET_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}


class GitError(Exception):
    """git exited non-zero, or could not start."""


def first_line(exc: BaseException) -> str:
    """The first line of an error's message, or its type when it has none."""
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0]


class GitTimeout(GitError):  # noqa: N818
    """git ran past its timeout and was killed."""


def git(
    args: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = 5.0,
    input: bytes | None = None,  # noqa: A002
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    full_env = {**(env if env is not None else os.environ), **_QUIET_ENV}
    try:
        proc = subprocess.Popen(
            ["git", *args], cwd=cwd, env=full_env, start_new_session=True,  # noqa: S607
            stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise GitError(f"cannot run git: {exc.strerror}") from exc
    try:
        out, err = proc.communicate(input, timeout=max(timeout, 0.001))
    except subprocess.TimeoutExpired:
        # Kill the whole group: aliases and hooks can leave children holding
        # the pipes open, and communicate() would wait for them.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise GitTimeout(f"git {args[0]} timed out after {timeout:.1f}s") from None
    result = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    if check and proc.returncode != 0:
        first = err.decode(errors="replace").strip().splitlines()
        raise GitError(first[0] if first else f"git {args[0]} exited {proc.returncode}")
    return result


@dataclass(frozen=True)
class RepoInfo:
    root:       Path
    git_dir:    Path
    common_dir: Path
    head:       str | None
    branch:     str | None


def repo_info(cwd: Path, timeout: float = 1.0) -> RepoInfo | None:
    """The worktree cwd is in, or None outside a repo, inside .git, or without git."""
    try:
        out = git(
            ["rev-parse", "--path-format=absolute", "--show-toplevel", "--git-dir",
             "--git-common-dir"],
            cwd=cwd, timeout=timeout, check=False,
        )
        if out.returncode != 0:
            return None
        lines = out.stdout.decode().splitlines()
        if len(lines) != 3:
            return None
        head = git(["rev-parse", "-q", "--verify", "HEAD"], cwd=cwd, timeout=timeout,
                   check=False)
        branch = git(["symbolic-ref", "-q", "--short", "HEAD"], cwd=cwd, timeout=timeout,
                     check=False)
    except GitError:
        return None
    return RepoInfo(
        root=Path(lines[0]).resolve(),
        git_dir=Path(lines[1]).resolve(),
        common_dir=Path(lines[2]).resolve(),
        head=head.stdout.decode().strip() or None,
        branch=branch.stdout.decode().strip() or None,
    )


def repo_id(root: Path) -> str:
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
