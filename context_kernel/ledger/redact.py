"""Remove secrets from recorded commands.

redact_secrets runs before a command is written to the ledger: tokens and
passwords never help a log or a restore. redact_export runs again on anything
that leaves the machine, such as a receipt.
"""
from __future__ import annotations

import re
from pathlib import Path

_MASK = "[redacted]"
# A secret word must be a whole segment of the name: GITHUB_TOKEN, --api-key,
# DB_PASSWORD, but not --author.
_SECRET_NAME = (
    r"(?:[A-Za-z0-9]+[_-])*(?:tokens?|secret|secrets|passw(?:or)?d|pwd|api[_-]?key|apikey|"  # noqa: S105
    r"auth|credentials?|private[_-]?key|keys?)(?:[_-][A-Za-z0-9]+)*"
)
_VALUE = r"(?:'[^']*'|\"[^\"]*\"|[^\s'\";&|]+)"

_ASSIGN = re.compile(rf"(?i)\b({_SECRET_NAME})=({_VALUE})")
_FLAG   = re.compile(rf"(?i)(--{_SECRET_NAME})(=|\s+)({_VALUE})")
_HEADER = re.compile(r"(?i)\b(authorization|cookie|proxy-authorization"
                     r"|x-[a-z-]*(?:token|key|secret|auth)[a-z-]*)\s*:\s*([^'\"\n]+)")
_USERPASS = re.compile(r"((?:^|\s)(?:-u|--user)(?:\s+|=)['\"]?[^\s:'\"]+):([^\s'\"]+)")
_URL_CREDS = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^\s:/@]+):([^\s@/]+)@")
_TOKENS = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"
    r"|sk-(?:ant-)?[A-Za-z0-9_-]{20,}"
    r"|[sr]k_(?:live|test)_[A-Za-z0-9]{10,}"
    r"|eyJ[\w-]+\.[\w-]+\.[\w-]+"
)


def redact_secrets(text: str) -> str:
    text = _TOKENS.sub(_MASK, text)
    text = _HEADER.sub(lambda m: f"{m.group(1)}: {_MASK}", text)
    text = _URL_CREDS.sub(rf"\1:{_MASK}@", text)
    text = _USERPASS.sub(rf"\1:{_MASK}", text)
    text = _ASSIGN.sub(lambda m: f"{m.group(1)}={_MASK}", text)
    return _FLAG.sub(lambda m: f"{m.group(1)}{m.group(2)}{_MASK}", text)


def redact_export(text: str, home: Path) -> str:
    text = redact_secrets(text)
    prefix = str(home).rstrip("/")
    return text.replace(prefix + "/", "~/") if prefix else text
