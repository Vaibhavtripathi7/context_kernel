"""What an agent's shell command is: its text, its kind, and its test signature.

Classification is a fixed table, no model. When a command is not understood it
is "other", which still gets snapshots: wrong in the safe direction.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["read", "test", "build", "write", "install", "network", "vcs", "ack", "other"]

# Least to most dangerous; a command is the worst kind among its stages.
_RANK: dict[str, int] = {
    "read": 0, "ack": 0, "test": 1, "build": 2, "other": 3, "vcs": 4, "network": 5,
    "install": 6, "write": 7,
}

# (pre, post): snapshot before the command, and after it.
SNAPSHOT: dict[str, tuple[bool, bool]] = {
    "read": (False, False), "ack": (False, False),
    "test": (True, False), "build": (True, False),
    "install": (True, True), "network": (True, True), "vcs": (True, True),
    "write": (True, True), "other": (True, True),
}

_SEPARATORS = {"|", "||", "&&", ";", "&", "|&", "(", ")", ";;"}
_REDIRECTS  = {">", ">>", "<", "<<", "<<<", ">|", ">&", "&>", "&>>", "<&", "<>"}
_WRITE_REDIRECTS = {">", ">>", ">|", "&>", "&>>", ">&"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON     = re.compile(r"^(?:.*/)?python(?:\d+(?:\.\d+)?)?$")

_READ = {
    "ls", "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "ag", "fd", "wc", "less",
    "more", "file", "stat", "du", "df", "tree", "uniq", "cut", "jq", "yq",
    "diff", "cmp", "basename", "dirname", "realpath", "readlink", "printenv", "date",
    "whoami", "id", "uname", "ps", "sleep", "xxd", "od", "hexdump", "man", "which", "type",
    "echo", "printf", "pwd", "cd", "true", "false", "test", "[", "export", "set", "unset",
    "column", "nl", "tac", "strings", "env", "history", "alias", "tr",
}
_WRITE = {
    "rm", "rmdir", "mv", "cp", "mkdir", "touch", "ln", "chmod", "chown", "truncate", "dd",
    "tee", "install", "unlink", "patch", "black", "isort", "autopep8", "rustfmt", "gofmt",
    "shred",
}
_NETWORK = {
    "curl", "wget", "ssh", "scp", "rsync", "nc", "ncat", "http", "https", "gh", "ping",
    "dig", "nslookup", "telnet", "ftp", "sftp",
}
_SYSTEM_INSTALL = {"apt", "apt-get", "brew", "dnf", "yum", "pacman", "apk", "zypper", "snap"}
_TEST_TOOLS = {
    "pytest", "py.test", "tox", "nox", "jest", "vitest", "mocha", "ava", "phpunit", "rspec",
    "ctest", "unittest", "nose2", "behave", "karma", "playwright",
}
_BUILD_TOOLS = {"cmake", "ninja", "tsc", "gcc", "g++", "clang", "clang++", "cc", "javac",
                "webpack", "vite", "esbuild", "rollup"}
_JS_PM = {"npm", "pnpm", "yarn", "bun"}

_GIT_READ = {
    "status", "log", "diff", "show", "rev-parse", "ls-files", "blame", "describe",
    "shortlog", "grep", "reflog", "remote", "for-each-ref", "cat-file", "ls-tree",
    "show-ref", "rev-list", "merge-base", "name-rev", "whatchanged", "help", "version",
}
_GIT_NETWORK = {"push", "fetch", "pull", "clone", "ls-remote", "send-email"}

_VERBOSITY_FLAGS = {
    "-q", "-qq", "-v", "-vv", "-vvv", "-x", "-s", "--quiet", "--verbose", "--exitfirst",
    "--no-header", "--color", "--colour", "-l", "--showlocals", "--disable-warnings",
}
_SELECTION_FLAGS = {"-k", "-m", "--run", "-run", "-t", "--testNamePattern",
                    "--test-name-pattern", "--grep", "-g", "--filter", "--lf", "--ff",
                    "--last-failed", "--failed-first", "--deselect"}
_SOURCE_SUFFIXES = (".py", ".ts", ".js", ".go", ".rs", ".tsx", ".jsx", ".mjs", ".cjs",
                    ".rb", ".php", ".java", ".kt")


@dataclass
class _Stage:
    words:     list[str] = field(default_factory=list)
    redirects: list[tuple[str, str]] = field(default_factory=list)
    sep_after: str | None = None


def extract_command(script: str) -> str | None:
    """The command inside a Claude Bash tool script: the argument of its `eval`."""
    try:
        tokens = _tokens(script, comments=False)
    except ValueError:
        return None
    for i, tok in enumerate(tokens[:-1]):
        if tok == "eval" and (i == 0 or tokens[i - 1] in _SEPARATORS):
            return tokens[i + 1]
    return None


def classify(cmd: str) -> Kind:
    try:
        stages = _parse(cmd)
    except ValueError:
        return "other"
    kinds = [_stage_kind(stage) for stage in stages if stage.words or stage.redirects]
    if not kinds:
        return "read"
    if all(k == "ack" for k in kinds):
        return "ack"
    worst = max(kinds, key=lambda k: _RANK[k])
    return "read" if worst == "ack" else worst


def runs_git_stash(cmd: str) -> bool:
    """Whether any stage of the command is `git stash`, which keeps the work
    it takes off the disk."""
    try:
        stages = _parse(cmd)
    except ValueError:
        return False
    for stage in stages:
        prog, args = _program(stage.words)
        if prog == "git" and "stash" in args:
            return True
    return False


def signature(cmd: str) -> str | None:
    """The test command with output plumbing and verbosity flags removed, so two
    runs of the same tests compare equal."""
    try:
        stages = _parse(cmd)
    except ValueError:
        return None
    for stage in stages:
        if _stage_kind(stage) != "test":
            continue
        # Look through runners (`python -m`, `uv run`, a venv path), so every
        # way of starting the same suite gets the same signature.
        prog, args = _program(stage.words)
        words = [prog, *args]
        kept: list[str] = []
        skip_next = False
        for i, word in enumerate(words):
            if skip_next:
                skip_next = False
                continue
            if word in _VERBOSITY_FLAGS or re.match(r"^(--tb=|--color=|--colour=|-r[a-zA-Z]+$"
                                                    r"|-pno:|--durations)", word):
                continue
            if word in ("--tb", "-p") and i + 1 < len(words) and (
                word == "--tb" or words[i + 1].startswith("no:")
            ):
                skip_next = True
                continue
            kept.append(word)
        return " ".join(kept) if kept else None
    return None


def is_full_run(sig: str) -> bool:
    """False when the run selects a subset of the suite."""
    try:
        words = shlex.split(sig)
    except ValueError:
        return False
    if len(words) >= 3 and _PYTHON.match(words[0]) and words[1] == "-m":
        words = words[3:]
    else:
        words = words[1:]
    for word in words:
        if word in _SELECTION_FLAGS or "::" in word:
            return False
        if re.match(r"^-[km]\S", word) or word.startswith(("--run=", "-run=", "--filter=")):
            return False
        if not word.startswith("-") and word.endswith(_SOURCE_SUFFIXES):
            return False
        # A nested test folder (tests/unit) is one part of the suite; a
        # top-level one (tests, test/) is usually all of it.
        if not word.startswith("-") and "/" in word.strip("/") and not word.startswith("."):
            return False
    return True


def leading_cd(cmd: str) -> str | None:
    """The directory of a first-stage `cd X &&` or `cd X;`."""
    try:
        stages = _parse(cmd)
    except ValueError:
        return None
    first = stages[0] if stages else None
    if (first is None or len(first.words) != 2 or first.words[0] != "cd"
            or first.sep_after not in ("&&", ";")):
        return None
    return first.words[1]


def _tokens(text: str, *, comments: bool) -> list[str]:
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    if not comments:
        lexer.commenters = ""
    return list(lexer)


def _split_lines(cmd: str) -> list[str]:
    """Split on newlines outside quotes; a newline ends a command like `;`."""
    parts: list[str] = []
    current: list[str] = []
    quote, escaped = "", False
    for ch in cmd:
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "\n":
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return [p for p in parts if p.strip()]


def _parse(cmd: str) -> list[_Stage]:
    stages: list[_Stage] = []
    for line in _split_lines(cmd):
        stage = _Stage()
        tokens = _tokens(line, comments=True)
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in _SEPARATORS:
                stage.sep_after = tok
                stages.append(stage)
                stage = _Stage()
            elif tok in _REDIRECTS:
                target = tokens[i + 1] if i + 1 < len(tokens) else ""
                stage.redirects.append((tok, target))
                i += 1
            elif (tok.isdigit() and i + 1 < len(tokens) and tokens[i + 1] in _REDIRECTS):
                pass  # the fd number of `2>file`
            else:
                stage.words.append(tok)
            i += 1
        stage.sep_after = stage.sep_after or ";"
        stages.append(stage)
    return stages


def _strip_env_wrappers(words: list[str]) -> list[str]:
    """Drop VAR=x, sudo, env, nice, timeout N, time, command, nohup in front."""
    i = 0
    while i < len(words):
        word = words[i]
        if _ASSIGNMENT.match(word):
            i += 1
        elif word in ("sudo", "env", "command", "nohup", "time", "exec"):
            i += 1
            while i < len(words) and (words[i].startswith("-") or _ASSIGNMENT.match(words[i])):
                i += 1
        elif word == "nice":
            i += 1
            if i < len(words) and words[i] == "-n":
                i += 2
            elif i < len(words) and words[i].startswith("-"):
                i += 1
        elif word == "timeout":
            i += 1
            while i < len(words) and words[i].startswith("-"):
                i += 1
            i += 1  # the duration
        else:
            break
    return words[i:]


def _program(words: list[str]) -> tuple[str, list[str]]:
    """The program a stage runs, looking through runners like `uv run` and
    `python -m`, and its arguments."""
    words = _strip_env_wrappers(words)
    while words:
        head = words[0]
        if head in ("uv", "poetry", "pdm", "hatch", "rye", "pipenv") and len(words) > 1 \
                and words[1] == "run":
            words = words[2:]
            while words and words[0].startswith("-"):
                words = words[1:]
        elif head in ("npx", "bunx", "pnpx") or (head in ("pnpm", "yarn") and len(words) > 1
                                                  and words[1] == "dlx"):
            words = words[2:] if head in ("pnpm", "yarn") else words[1:]
            while words and words[0].startswith("-"):
                words = words[1:]
        elif (head == "pnpm" and len(words) > 1 and words[1] == "exec") or (
            _PYTHON.match(head) and len(words) > 2 and words[1] == "-m"
        ):
            words = words[2:]
        elif head == "xargs":
            words = words[1:]
            while words and words[0].startswith("-"):
                words = words[1:]
        else:
            break
    if not words:
        return "", []
    prog = words[0].rsplit("/", 1)[-1] if words[0] != "." else "."
    if prog in ("gradlew", "mvnw"):
        prog = prog[:-1]
    return prog, words[1:]


def _positional(args: list[str]) -> list[str]:
    return [a for a in args if not a.startswith("-")]


def _stage_kind(stage: _Stage) -> Kind:
    kind = _program_kind(*_program(stage.words)) if stage.words else "read"
    for op, target in stage.redirects:
        if op in _WRITE_REDIRECTS and target != "/dev/null" and not target.isdigit() \
                and not target.startswith("&"):
            return "write"
    return kind


def _program_kind(prog: str, args: list[str]) -> Kind:  # noqa: C901
    pos = _positional(args)
    first = pos[0] if pos else ""
    if not prog:
        return "read"
    if prog == "ack":
        return "ack"
    if prog == "git":
        return _git_kind(args)
    if prog in _TEST_TOOLS:
        return "test"
    if prog in ("awk", "gawk"):
        in_place = any(a == "inplace" for a in args) and "-i" in args
        return "write" if in_place else "read"
    if prog == "sort":
        out = any(a in ("-o", "--output") or a.startswith(("--output=", "-o")) for a in args)
        return "write" if out else "read"
    if prog in ("source", "."):
        return "other"  # runs a script in this shell: it can do anything
    if prog in ("sed", "perl"):
        in_place = any(a == "-i" or a.startswith(("-i", "--in-place")) for a in args)
        return "write" if in_place else ("read" if prog == "sed" else "other")
    if prog == "find":
        return "write" if {"-delete", "-exec", "-execdir", "-ok", "-okdir"} & set(args) \
            else "read"
    if prog in ("ruff", "eslint", "prettier", "stylelint"):
        if first == "format" or {"--fix", "-w", "--write", "--fix-only"} & set(args):
            return "write"
        return "read" if prog == "ruff" else "other"
    if prog in _READ:
        return "read"
    if prog in _WRITE:
        return "write"
    if prog in _NETWORK:
        return "network"
    if prog in _SYSTEM_INSTALL or prog in ("pipx", "gem", "conda", "mamba"):
        return "install"
    if prog in ("pip", "pip3"):
        return "install" if first in ("install", "uninstall", "download") else "read"
    if prog in ("uv", "poetry", "pdm", "pipenv", "hatch", "rye"):
        if first in ("add", "remove", "sync", "install", "update", "lock", "pip", "upgrade"):
            return "install"
        return "other"
    if prog in _JS_PM:
        if first in ("install", "i", "add", "remove", "rm", "uninstall", "ci", "update", "up",
                     "upgrade", "link"):
            return "install"
        if first in ("test", "t") or (first == "run" and len(pos) > 1 and "test" in pos[1]):
            return "test"
        if first == "run" and len(pos) > 1 and "build" in pos[1]:
            return "build"
        if first == "build":
            return "build"
        return "other"
    if prog == "go":
        return {"test": "test", "build": "build", "vet": "build", "get": "install",
                "install": "install", "fmt": "write", "mod": "install"}.get(first, "other")  # type: ignore[return-value]
    if prog == "cargo":
        return {"test": "test", "nextest": "test", "build": "build", "check": "build",
                "clippy": "build", "add": "install", "install": "install",
                "remove": "install", "update": "install", "fmt": "write"}.get(first, "other")  # type: ignore[return-value]
    if prog == "make":
        if first in ("test", "tests", "check"):
            return "test"
        return "build" if not first or first in ("all", "build") else "other"
    if prog in ("mvn", "gradle"):
        if first in ("test", "verify", "check"):
            return "test"
        return "build" if first in ("compile", "package", "build", "assemble") else "other"
    if prog in ("dotnet", "deno", "swift"):
        return "test" if first == "test" else ("build" if first == "build" else "other")
    if prog in _BUILD_TOOLS:
        return "build"
    return "other"


def _git_kind(args: list[str]) -> Kind:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-C", "-c", "--git-dir", "--work-tree") else 1
    if i >= len(args):
        return "read"
    sub, rest = args[i], args[i + 1:]
    if sub in _GIT_READ:
        return "read"
    if sub in _GIT_NETWORK:
        return "network"
    if sub == "branch":
        changing = {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy",
                    "-u", "--set-upstream-to"}
        return "vcs" if changing & set(rest) or _positional(rest) else "read"
    if sub == "stash":
        return "read" if rest[:1] in (["list"], ["show"]) else "vcs"
    if sub == "tag":
        return "read" if not _positional(rest) or "-l" in rest or "--list" in rest else "vcs"
    if sub == "config":
        reads = {"--get", "--get-all", "--list", "-l", "--get-regexp"}
        return "read" if reads & set(rest) else "vcs"
    return "vcs"
