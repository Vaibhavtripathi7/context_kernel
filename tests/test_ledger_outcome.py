from __future__ import annotations

from context_kernel.ledger.outcome import (
    Outcome,
    Summary,
    decide,
    exit_code_trustworthy,
    parse_summaries,
)

PYTEST_FAIL = b"""
FAILED tests/test_cart.py::test_total - assert 3 == 4
\x1b[31m========================= 2 failed, 38 passed in 2.31s =========================\x1b[0m
"""
PYTEST_PASS = b"============================== 40 passed in 1.02s ==============================\n"
PYTEST_ERRORS = b"=========== 1 failed, 3 passed, 2 errors in 0.50s ===========\n"
UNITTEST_OK = b"....\n----------------------------------------------------------------------\nRan 4 tests in 0.001s\n\nOK\n"  # noqa: E501
UNITTEST_FAIL = b"Ran 5 tests in 0.002s\n\nFAILED (failures=2, errors=1)\n"
JEST = b"Tests:       1 failed, 5 passed, 6 total\nTime: 1.2s\n"
GO = b"ok  \texample.com/a\t0.01s\n--- FAIL: TestB (0.00s)\nFAIL\texample.com/b\t0.02s\nFAIL\n"
CARGO = b"test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured\n"


def test_pytest_failed_through_tail() -> None:
    assert decide("pytest -x | tail -3", "test", 0, PYTEST_FAIL) == Outcome("fail", 38, 2,
                                                                             "summary")


def test_pytest_pass() -> None:
    assert decide("pytest", "test", 0, PYTEST_PASS) == Outcome("pass", 40, 0, "summary")


def test_pytest_errors_count_as_failed() -> None:
    assert parse_summaries(PYTEST_ERRORS) == [Summary(3, 3)]


def test_pytest_no_tests_is_empty() -> None:
    out = decide("pytest", "test", 5, b"=== no tests ran in 0.01s ===\n")
    assert out is not None and out.outcome == "empty"


def test_pytest_exit5_is_empty() -> None:
    assert decide("pytest", "test", 5, b"") == Outcome("empty", None, None, "exit_code")


def test_unittest_ok_and_failed() -> None:
    assert parse_summaries(UNITTEST_OK) == [Summary(4, 0)]
    assert parse_summaries(UNITTEST_FAIL) == [Summary(2, 3)]


def test_jest_summary() -> None:
    assert parse_summaries(JEST) == [Summary(5, 1)]


def test_go_summary() -> None:
    out = decide("go test ./...", "test", 1, GO)
    assert out == Outcome("fail", 1, 1, "summary")


def test_cargo_summary() -> None:
    assert parse_summaries(CARGO) == [Summary(3, 1)]


def test_two_suites_any_fail_fails() -> None:
    out = decide("make test", "test", 0, PYTEST_PASS + PYTEST_FAIL)
    assert out == Outcome("fail", 78, 2, "summary")


def test_exit_code_used_when_trustworthy() -> None:
    assert decide("pytest", "test", 0, b"weird output") == Outcome("pass", None, None,
                                                                  "exit_code")
    assert decide("cd x && pytest", "test", 2, b"") == Outcome("fail", None, None, "exit_code")


def test_pipe_without_summary_is_unknown() -> None:
    assert decide("pytest | tail", "test", 0, b"") == Outcome("unknown", None, None, "none")


def test_or_true_is_unknown() -> None:
    assert decide("pytest || true", "test", 0, b"").outcome == "unknown"  # type: ignore[union-attr]
    assert decide("pytest; echo done", "test", 0, b"").outcome == "unknown"  # type: ignore[union-attr]


def test_killed_without_summary_is_unknown() -> None:
    assert decide("pytest", "test", 137, b"").outcome == "unknown"  # type: ignore[union-attr]
    assert decide("pytest", "test", None, b"").outcome == "unknown"  # type: ignore[union-attr]


def test_non_test_kind_is_none() -> None:
    assert decide("ls", "read", 0, PYTEST_PASS) is None


def test_exit_code_trustworthy() -> None:
    assert exit_code_trustworthy("pytest -x")
    assert exit_code_trustworthy("cd a && pytest")
    assert not exit_code_trustworthy("pytest | tail")
    assert not exit_code_trustworthy("pytest && echo ok")


def test_parse_summary_survives_binary_tail() -> None:
    tail = b"\xff\xfe" * 9000 + b"== 1 passed in 0.1s =="
    assert parse_summaries(tail) == [Summary(1, 0)]
