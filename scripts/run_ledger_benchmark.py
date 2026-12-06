"""Measure the ledger's overhead against the budgets in the design (section 9).

Builds throwaway repos of 1,000 and 60,000 files, then times what an agent's
command pays: a snapshot (no change, one edit, one new file), a read command's
capture, a ledger row, and a 50-file restore. Exits 1 if a budget is missed.

    python scripts/run_ledger_benchmark.py
"""
from __future__ import annotations

import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from context_kernel.ledger.capture import CommandCapture  # noqa: E402
from context_kernel.ledger.gitutil import RepoInfo, repo_info  # noqa: E402
from context_kernel.ledger.restore import restore  # noqa: E402
from context_kernel.ledger.snapshot import Shadow  # noqa: E402
from context_kernel.ledger.store import LedgerStore  # noqa: E402
from context_kernel.memory.storage import StorageEngine  # noqa: E402

RUNS = 30
BUDGETS_MS = {  # p95, from the design's section 9
    "snapshot, 1,000 files": 30.0,
    "snapshot, 60,000 files": 150.0,
    "read command capture": 5.0,
    "ledger row": 5.0,
    "restore 50 files, 60,000 files": 500.0,
}
GROWTH_BUDGET_MB = 50.0


def make_repo(root: Path, files: int) -> RepoInfo:
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)  # noqa: S607
    per_dir = 100
    for i in range(files):
        folder = root / f"pkg{i // per_dir:04d}"
        folder.mkdir(exist_ok=True)
        (folder / f"mod{i % per_dir:03d}.py").write_text(f"VALUE = {i}\n")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)  # noqa: S607
    subprocess.run(["git", "-c", "user.name=b", "-c", "user.email=b@b", "commit", "-qm",  # noqa: S607
                    "init"], cwd=root, check=True)
    info = repo_info(root)
    assert info is not None
    return info


def timed(fn: Callable[[], object]) -> float:
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1000


def p95(samples: list[float]) -> float:
    return statistics.quantiles(samples, n=20)[-1] if len(samples) > 1 else samples[0]


def snapshot_samples(repo: RepoInfo, data: Path) -> list[float]:
    shadow = Shadow(data, repo)
    shadow.snapshot("warmup", timeout=120)
    files = sorted(repo.root.glob("pkg*/mod*.py"))
    samples = []
    for i in range(RUNS):
        if i % 3 == 1:
            files[i].write_text(f"EDITED = {i}\n")
        elif i % 3 == 2:
            (repo.root / f"new{i}.py").write_text("x\n")
        samples.append(timed(lambda: shadow.snapshot("warmup", timeout=120)))
    return samples


def main() -> int:
    results: dict[str, list[float]] = {}
    tmp = Path(tempfile.mkdtemp(prefix="ack-bench-"))
    try:
        # Each repo is built, flushed, then measured before the next is built:
        # writing 60,000 files is the benchmark's own cost, not the agent's.
        small = make_repo(tmp / "small", 1_000)
        os.sync()
        results["snapshot, 1,000 files"] = snapshot_samples(small, tmp / "data")
        print("building the 60,000-file repo...", flush=True)
        big = make_repo(tmp / "big", 60_000)
        os.sync()
        results["snapshot, 60,000 files"] = snapshot_samples(big, tmp / "data")

        storage = StorageEngine(db_path=tmp / "data" / "kernel.db")
        storage.open()
        reads = []
        for _ in range(RUNS):
            def capture_read() -> None:
                cap = CommandCapture.start(storage=storage, explicit_session="bench", env={},
                                           cwd=small.root, command_text="ls -la",
                                           data_dir=tmp / "data", agent="claude")
                assert cap is not None
                cap.finish(0, b"")
            reads.append(timed(capture_read))
        results["read command capture"] = reads

        store = LedgerStore(storage)
        rows = []
        for _ in range(RUNS):
            def ledger_row() -> None:
                rid = store.begin(session_id="bench", cwd="/", repo=small, command_text="x",
                                  kind="other", signature=None, ack_pid=1, ack_pid_start=None)
                store.finish(rid, exit_code=0, status="done", outcome=None, tests_passed=None,
                             tests_failed=None, outcome_source=None, post_tree=None,
                             files_changed=None, note=None)
            rows.append(timed(ledger_row))
        results["ledger row"] = rows

        shadow = Shadow(tmp / "data", big)
        target = shadow.snapshot("restore", timeout=120).tree or ""
        for path in sorted(big.root.glob("pkg*/mod*.py"))[:50]:
            path.write_text("broken\n")
        storage.ensure_session("restore", "bench")
        results["restore 50 files, 60,000 files"] = [timed(lambda: restore(
            store=store, shadow=shadow, repo=big, session_id="restore", target_tree=target,
            target=None, dry_run=False, force=True))]

        rng = random.Random(7)  # noqa: S311
        growth_shadow = Shadow(tmp / "growth", small)
        growth_shadow.snapshot("g", timeout=60)
        before = du(growth_shadow.path)
        files = sorted(small.root.glob("pkg*/mod*.py"))
        for i in range(1_000):
            rng.choice(files).write_text(f"V = {i}\n")
            growth_shadow.snapshot("g", timeout=60)
        growth_mb = (du(growth_shadow.path) - before) / 1e6
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = False
    print(f"\n{'measure':<34} {'p50':>9} {'p95':>9} {'budget':>9}")
    for name, samples in results.items():
        value = p95(samples)
        ok = value <= BUDGETS_MS[name]
        failed |= not ok
        print(f"{name:<34} {statistics.median(samples):>7.1f}ms {value:>7.1f}ms "
              f"{BUDGETS_MS[name]:>7.0f}ms  {'ok' if ok else 'MISS'}")
    ok = growth_mb <= GROWTH_BUDGET_MB
    failed |= not ok
    print(f"{'shadow growth, 1,000 snapshots':<34} {'':>9} {growth_mb:>7.1f}MB "
          f"{GROWTH_BUDGET_MB:>7.0f}MB  {'ok' if ok else 'MISS'}")
    return 1 if failed else 0


def du(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


if __name__ == "__main__":
    os.environ.setdefault("GIT_CONFIG_NOSYSTEM", "1")
    sys.exit(main())
