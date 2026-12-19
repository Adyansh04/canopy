#!/usr/bin/env python3
"""Times two builds of canopy's benchmarks by turns, and fails when the second is slower.

    compare_bench.py BASELINE CANDIDATE [--rounds 5] [--filter REGEX] [--threshold 0.10] [--out DIR]

BASELINE and CANDIDATE are the folders with each build's bench_canopy, such as colcon's
build/canopy. They run by turns on this machine, so whatever slows it down slows both. Prints one
line per benchmark and exits 1 when the median and the fastest run of one are both more than the
threshold slower in the candidate, 0 otherwise: noise slows some runs, slower code all of them. A
benchmark in only one of the builds is listed and does not fail the comparison.

Python rather than C++: it starts two builds of canopy, so it can be part of neither.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

# Google Benchmark's time units, in nanoseconds.
_UNIT_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def times(report: Path) -> dict[str, float]:
    """Read the time of each benchmark from the Google Benchmark JSON of one run.

    Args:
        report: The JSON file.

    Returns:
        The real time of each benchmark by name, in nanoseconds.

    Raises:
        ValueError: If an entry has a time unit Google Benchmark does not write.
    """
    found: dict[str, float] = {}
    for entry in json.loads(report.read_text()).get("benchmarks", []):
        unit = _UNIT_NS.get(entry.get("time_unit", "ns"))
        if unit is None:
            raise ValueError(f"{report}: unknown time unit {entry.get('time_unit')!r}")
        found[entry["run_name"]] = float(entry["real_time"]) * unit
    return found


def run(build: Path, report: Path, *, only: str) -> dict[str, float]:
    """Run the benchmarks of one build once.

    Args:
        build: The folder with its bench_canopy.
        report: Where its JSON goes.
        only: A regular expression for the benchmarks to run; empty for all.

    Returns:
        What times() reads from the report.

    Raises:
        RuntimeError: If the benchmarks fail, with what they said.
    """
    # In a sourced workspace the installed libcanopy_core.so would be timed, not the build's own.
    libraries = [str(build), *filter(None, [os.environ.get("LD_LIBRARY_PATH")])]
    done = subprocess.run(
        [
            build / "bench_canopy",
            f"--benchmark_filter={only}",
            f"--benchmark_out={report}",
            "--benchmark_out_format=json",
        ],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(libraries)},
    )
    if done.returncode != 0:
        raise RuntimeError(f"{build / 'bench_canopy'} failed:\n{done.stderr}")
    return times(report)


def measure(
    baseline: Path, candidate: Path, *, rounds: int, only: str, out: Path
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Run two builds by turns, each first in every other round.

    Args:
        baseline: The folder with the reference build's bench_canopy.
        candidate: The folder with the bench_canopy under test.
        rounds: How often each runs.
        only: A regular expression for the benchmarks to run; empty for all.
        out: The folder for each run's JSON.

    Returns:
        The times of each benchmark by name, in nanoseconds: the baseline's, then the candidate's.
    """
    sides = [("baseline", baseline, {}), ("candidate", candidate, {})]
    for turn in range(rounds):
        for name, build, found in sides if turn % 2 == 0 else reversed(sides):
            report = out / f"{name}-{turn + 1}.json"
            for benchmark, time_ns in run(build, report, only=only).items():
                found.setdefault(benchmark, []).append(time_ns)
    return sides[0][2], sides[1][2]


def compare(
    baseline: dict[str, list[float]], candidate: dict[str, list[float]], *, threshold: float
) -> tuple[list[str], bool]:
    """Compare the times of two builds.

    Args:
        baseline: Times of the reference build by benchmark, in nanoseconds.
        candidate: Times of the build under test, in nanoseconds.
        threshold: The largest allowed slowdown, as a share (0.10 is 10 %).

    Returns:
        One report line per benchmark in either build, and whether any is slower in the candidate
        than the threshold allows, by its median and by its fastest run.
    """
    lines: list[str] = []
    slower = False
    for name in sorted(baseline.keys() | candidate.keys()):
        if name not in candidate:
            lines.append(f"{name}: only in the baseline")
            continue
        if name not in baseline:
            lines.append(f"{name}: new, {_text(median(candidate[name]))}")
            continue
        before, after = median(baseline[name]), median(candidate[name])
        change = after / before - 1.0
        fastest = min(candidate[name]) / min(baseline[name]) - 1.0
        too_slow = min(change, fastest) > threshold
        slower = slower or too_slow
        lines.append(
            f"{name}: {_text(before)} -> {_text(after)} ({change:+.1%}, fastest {fastest:+.1%}) "
            f"{'SLOWER' if too_slow else 'ok'}"
        )
    return lines, slower


def _text(time_ns: float) -> str:
    """A time in the largest unit that leaves it at 1 or more."""
    unit = next((unit for unit in ("s", "ms", "us") if time_ns >= _UNIT_NS[unit]), "ns")
    return f"{time_ns / _UNIT_NS[unit]:.3f} {unit}"


def main(argv: list[str]) -> int:
    """Run the comparison the command line asks for.

    Args:
        argv: The command-line arguments, without the program name.

    Returns:
        The exit status: 1 when a benchmark got slower than the threshold, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path, help="folder with the reference bench_canopy")
    parser.add_argument("candidate", type=Path, help="folder with the bench_canopy under test")
    parser.add_argument("--rounds", type=int, default=5, help="how often each build runs")
    parser.add_argument("--filter", default="", help="regular expression for the benchmarks to run")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="largest allowed slowdown, as a share (0.10 is 10 %%)",
    )
    parser.add_argument("--out", type=Path, help="keep each run's JSON in this folder")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        out = args.out or Path(scratch)
        out.mkdir(parents=True, exist_ok=True)
        baseline, candidate = measure(
            args.baseline.resolve(),
            args.candidate.resolve(),
            rounds=args.rounds,
            only=args.filter,
            out=out,
        )
    lines, slower = compare(baseline, candidate, threshold=args.threshold)
    print("\n".join(lines))
    return 1 if slower else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
