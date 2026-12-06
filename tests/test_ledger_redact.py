from __future__ import annotations

from pathlib import Path

import pytest

from context_kernel.ledger.redact import redact_export, redact_secrets

GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6"


@pytest.mark.parametrize(("text", "secret"), [
    (f"GITHUB_TOKEN={GH} gh pr list", GH),
    ("export API_KEY=abc123def456 && run", "abc123def456"),
    ("DB_PASSWORD='hunter2 2' ./migrate", "hunter2 2"),
    ("tool --token s3cr3tvalue --verbose", "s3cr3tvalue"),
    ("tool --api-key=s3cr3tvalue", "s3cr3tvalue"),
    ("curl -H 'Authorization: Bearer abc.def.ghi' https://x", "Bearer abc.def.ghi"),
    ("curl -H 'Cookie: session=zz9' https://x", "session=zz9"),
    ("git clone https://user:pa55w0rd@github.com/o/r", "pa55w0rd"),
    (f"echo {GH}", GH),
    ("echo github_pat_" + "A" * 30, "github_pat_" + "A" * 30),
    ("aws s3 ls AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    ("SLACK=xoxb-123456789012-abcdefghij", "xoxb-123456789012-abcdefghij"),
    ("ANTHROPIC=sk-ant-" + "x" * 30, "sk-ant-" + "x" * 30),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig_part-1", "eyJhbGciOiJIUzI1NiJ9"),
])
def test_redacts(text: str, secret: str) -> None:
    out = redact_secrets(text)
    assert secret not in out
    assert "[redacted]" in out


@pytest.mark.parametrize("text", [
    "pytest -k token_parser",
    "grep TOKEN file.py",
    "git log --author=me",
    "ls -la",
    "python -c 'print(1)'",
])
def test_keeps_ordinary_commands(text: str) -> None:
    assert redact_secrets(text) == text


def test_export_rewrites_home() -> None:
    home = Path("/home/someone")
    assert redact_export("cat /home/someone/proj/a.py", home) == "cat ~/proj/a.py"


@pytest.mark.parametrize(("text", "secret"), [
    ("STRIPE_KEY=sk_live_abcdef1234567890 ./deploy", "abcdef1234567890"),
    ("SIGNING_KEY=abc123xyz make release", "abc123xyz"),
    ("curl -u admin:hunter2 https://x.example", "hunter2"),
    ("curl --user admin:hunter2 https://x.example", "hunter2"),
    ("curl -H 'X-Auth-Token: tok987654' https://x.example", "tok987654"),
    ("curl -H 'X-Api-Key: key987654' https://x.example", "key987654"),
    ("stripe charge --key rk_live_abcdef1234567890", "abcdef1234567890"),
])
def test_review_redaction_corpus(text: str, secret: str) -> None:
    assert secret not in redact_secrets(text)
