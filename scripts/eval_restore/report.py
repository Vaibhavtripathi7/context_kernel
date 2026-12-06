"""Summarise run.py results per set and arm.

    python scripts/eval_restore/report.py results.jsonl [more.jsonl ...]
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(paths: list[Path]) -> list[dict[str, object]]:
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def _num(values: list[float], fn: str) -> str:
    if not values:
        return "-"
    value = statistics.median(values) if fn == "median" else statistics.fmean(values)
    return f"{value:.1f}"


def summarise(rows: list[dict[str, object]]) -> list[str]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    invalid = [row for row in rows if row.get("invalid")]
    rows = [row for row in rows if not row.get("invalid")]
    for row in rows:
        groups[(str(row["set"]), str(row["arm"]))].append(row)
    lines = [f"{'set':<9} {'arm':<9} {'runs':>4} {'success':>8} {'turns p50':>9} "
             f"{'turns avg':>9} {'tokens avg':>10} {'cost':>8} {'wall p50':>8} "
             f"{'wrong':>5} {'restores':>8} {'hints':>5} {'discards':>8}"]
    for (which, arm), group in sorted(groups.items()):
        ok = [r for r in group if r["suite_pass"] and r["heldout_pass"]]
        turns = [float(r["turns"]) for r in ok if r.get("turns") is not None]  # type: ignore[arg-type]
        tokens = [float(sum(int(r.get(k) or 0) for k in (  # type: ignore[call-overload]
            "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")))
            for r in group]
        cost = sum(float(r.get("cost_usd") or 0) for r in group)  # type: ignore[arg-type]
        wall = [float(r["wall_s"]) for r in group]  # type: ignore[arg-type]
        wrong = statistics.fmean(len(r["wrong_files"]) for r in group)  # type: ignore[arg-type]
        lines.append(
            f"{which:<9} {arm:<9} {len(group):>4} {len(ok):>3}/{len(group):<4} "
            f"{_num(turns, 'median'):>9} {_num(turns, 'mean'):>9} {_num(tokens, 'mean'):>10} "
            f"${cost:>7.2f} {_num(wall, 'median'):>7}s {wrong:>5.1f} "
            f"{sum(int(r.get('restores') or 0) for r in group):>8} "  # type: ignore[call-overload]
            f"{sum(1 for r in group if r.get('hint_shown')):>5} "
            f"{sum(1 for r in group if r.get('discards')):>8}")
    if invalid:
        lines.append(f"({len(invalid)} invalid run{'s' if len(invalid) != 1 else ''} left out: "
                     "usage limit or no result)")
    return lines


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    print("\n".join(summarise(load([Path(p) for p in sys.argv[1:]]))))
    print("\nsuccess = task suite and held-out tests both pass. Turns count only "
          "successful runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
