"""Make stored text safe to print to a terminal."""
from __future__ import annotations

import re

_ANSI_OSC   = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI   = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OTHER = re.compile(r"\x1b[@-Z\\-_]")
_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def short_command(command_text: str) -> str:
    """A command on one line, with an absolute program path shown by its name."""
    words = sanitize(command_text).split()
    if words and words[0].startswith("/"):
        words[0] = words[0].rsplit("/", 1)[-1]
    return " ".join(words)


def sanitize(text: str) -> str:
    """Strip escape sequences and control chars from stored output before echo."""
    text = _ANSI_OSC.sub("", text)
    text = _ANSI_CSI.sub("", text)
    text = _ANSI_OTHER.sub("", text)
    return _CTRL_CHARS.sub("", text)


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")
