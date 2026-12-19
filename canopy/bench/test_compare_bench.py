"""Tests of compare_bench.py: two builds run by turns, and the verdict on their times."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_bench  # noqa: E402

# Stands in for bench_canopy: writes the next of its times, and notes whose turn it was.
_STUB = """#!/usr/bin/env python3
import json, pathlib, sys
here = pathlib.Path(__file__).parent
options = dict(arg[2:].split("=", 1) for arg in sys.argv[1:])
turns = here.parent / "turns.txt"
with turns.open("a") as stream:
    print(here.name, file=stream)
turn = turns.read_text().split().count(here.name) - 1
entries = [
    {"run_name": name, "real_time": values[turn], "time_unit": "ms"}
    for name, values in json.loads((here / "times.json").read_text()).items()
]
pathlib.Path(options["benchmark_out"]).write_text(json.dumps({"benchmarks": entries}))
"""


def _build(folder: str, name: str, times_ms: dict[str, list[float]]) -> Path:
    build = Path(folder) / name
    build.mkdir()
    (build / "times.json").write_text(json.dumps(times_ms))
    program = build / "bench_canopy"
    program.write_text(_STUB)
    program.chmod(0o755)
    return build


class TimesTest(unittest.TestCase):
    def _report(self, folder: str, **entry: object) -> Path:
        path = Path(folder) / "run.json"
        path.write_text(json.dumps({"context": {}, "benchmarks": [entry]}))
        return path

    def test_times_are_read_in_nanoseconds(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = self._report(folder, run_name="search", real_time=583.0, time_unit="us")
            self.assertEqual(compare_bench.times(report), {"search": 583e3})

    def test_an_unknown_unit_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = self._report(folder, run_name="plan", real_time=1.0, time_unit="fortnights")
            with self.assertRaises(ValueError):
                compare_bench.times(report)


class CompareTest(unittest.TestCase):
    def _slower(self, baseline: list[float], candidate: list[float]) -> bool:
        lines, slower = compare_bench.compare(
            {"plan": baseline}, {"plan": candidate}, threshold=0.10
        )
        self.assertTrue(lines[0].endswith("SLOWER" if slower else "ok"), lines)
        return slower

    def test_a_slowdown_within_the_threshold_passes(self) -> None:
        self.assertFalse(self._slower([100.0, 101.0, 102.0], [109.0, 110.0, 111.0]))

    def test_a_slowdown_of_every_run_fails(self) -> None:
        self.assertTrue(self._slower([100.0, 101.0, 102.0], [112.0, 113.0, 114.0]))

    def test_runs_that_noise_slowed_pass(self) -> None:
        self.assertFalse(self._slower([100.0, 101.0, 102.0], [100.0, 130.0, 140.0]))

    def test_new_and_removed_benchmarks_are_listed_without_failing(self) -> None:
        lines, slower = compare_bench.compare({"old": [1.0]}, {"new": [1.0]}, threshold=0.10)
        self.assertFalse(slower)
        self.assertEqual(len(lines), 2)


class MainTest(unittest.TestCase):
    def _compare(self, folder: str, before: list[float], after: list[float]) -> tuple[int, str]:
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            status = compare_bench.main(
                [
                    str(_build(folder, "before", {"plan": before})),
                    str(_build(folder, "after", {"plan": after})),
                    "--rounds=3",
                    f"--out={folder}/out",
                ]
            )
        return status, report.getvalue()

    def test_the_builds_run_by_turns_and_each_goes_first(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            status, report = self._compare(folder, [2.0, 3.0, 1.0], [2.0, 1.0, 3.0])
            turns = (Path(folder) / "turns.txt").read_text().split()
            self.assertEqual(len(list((Path(folder) / "out").glob("*.json"))), 6)
        self.assertEqual(turns, ["before", "after", "after", "before", "before", "after"])
        self.assertEqual(status, 0)
        self.assertIn("plan: 2.000 ms -> 2.000 ms (+0.0%, fastest +0.0%) ok", report)

    def test_benchmarks_that_fail_say_why(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            build = _build(folder, "before", {})
            (build / "bench_canopy").write_text("#!/bin/sh\necho no maps >&2\nexit 3\n")
            with self.assertRaisesRegex(RuntimeError, "no maps"):
                compare_bench.run(build, Path(folder) / "run.json", only="")

    def test_slower_code_fails(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            status, report = self._compare(folder, [1.0, 1.0, 1.0], [1.5, 1.5, 1.5])
        self.assertEqual(status, 1)
        self.assertIn("SLOWER", report)


if __name__ == "__main__":
    unittest.main()
