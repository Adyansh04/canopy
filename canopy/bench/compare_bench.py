#!/usr/bin/env python3
"""Compares two runs of canopy's benchmarks and fails when one got slower than a threshold.

    compare_bench.py BASELINE.json CANDIDATE.json [--threshold 0.10]

Both files are Google Benchmark JSON output written with --benchmark_repetitions and
--benchmark_report_aggregates_only, so each benchmark has a median. Prints one line per benchmark
and exits 1 when a candidate median is more than the threshold slower than the baseline's, 0
otherwise. A benchmark in only one file is listed and does not fail the comparison.

Python rather than C++: a CI step over two JSON files, outside canopy's build.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Google Benchmark's time units, in nanoseconds.
_UNIT_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def medians(path: Path) -> dict[str, float]:
    """Read the median real time of each benchmark in a Google Benchmark JSON file.

    Args:
        path: The JSON file.

    Returns:
        The median of each benchmark by name, in nanoseconds.

    Raises:
        ValueError: If an entry has a time unit Google Benchmark does not write.
    """
    report = json.loads(path.read_text())
    found: dict[str, float] = {}
    for entry in report.get("benchmarks", []):
        if entry.get("aggregate_name") != "median":
            continue
        unit = _UNIT_NS.get(entry.get("time_unit", "ns"))
        if unit is None:
            raise ValueError(f"{path}: unknown time unit {entry.get('time_unit')!r}")
        found[entry["run_name"]] = float(entry["real_time"]) * unit
    return found


def compare(
    baseline: dict[str, float], candidate: dict[str, float], *, threshold: float
) -> tuple[list[str], bool]:
    """Compare two sets of medians.

    Args:
        baseline: Medians of the reference run by benchmark, in nanoseconds.
        candidate: Medians of the run under test, in nanoseconds.
        threshold: The largest allowed slowdown, as a share (0.10 is 10 %).

    Returns:
        One report line per benchmark in either run, and whether any candidate is slower than
        the threshold allows.
    """
    lines: list[str] = []
    slower = False
    for name in sorted(baseline.keys() | candidate.keys()):
        if name not in candidate:
            lines.append(f"{name}: only in the baseline")
            continue
        if name not in baseline:
            lines.append(f"{name}: new, {candidate[name] / 1e6:.3f} ms")
            continue
        change = candidate[name] / baseline[name] - 1.0 if baseline[name] > 0.0 else 0.0
        too_slow = change > threshold
        slower = slower or too_slow
        lines.append(
            f"{name}: {baseline[name] / 1e6:.3f} ms -> {candidate[name] / 1e6:.3f} ms "
            f"({change:+.1%}) {'SLOWER' if too_slow else 'ok'}"
        )
    return lines, slower


def main(argv: list[str]) -> int:
    """Run the comparison the command line asks for.

    Args:
        argv: The command-line arguments, without the program name.

    Returns:
        The exit status: 1 when a benchmark got slower than the threshold, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="largest allowed slowdown, as a share (0.10 is 10 %%)",
    )
    args = parser.parse_args(argv)
    lines, slower = compare(
        medians(args.baseline), medians(args.candidate), threshold=args.threshold
    )
    print("\n".join(lines))
    return 1 if slower else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
