"""Tests of compare_bench.py: medians read from Google Benchmark JSON, and the slowdown verdict."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_bench  # noqa: E402


def _median(name: str, real_time: float, unit: str = "ms") -> dict[str, object]:
    return {"run_name": name, "aggregate_name": "median", "real_time": real_time, "time_unit": unit}


def _write_report(folder: str, entries: list[dict[str, object]]) -> Path:
    path = Path(folder) / "run.json"
    path.write_text(json.dumps({"context": {}, "benchmarks": entries}))
    return path


class MediansTest(unittest.TestCase):
    def test_medians_reads_only_medians_in_nanoseconds(self) -> None:
        entries = [
            _median("plan", 170.0),
            _median("search", 583.0, "us"),
            {"run_name": "plan", "aggregate_name": "mean", "real_time": 999.0, "time_unit": "ms"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            found = compare_bench.medians(_write_report(folder, entries))
        self.assertEqual(found, {"plan": 170e6, "search": 583e3})

    def test_medians_refuses_an_unknown_unit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = _write_report(folder, [_median("plan", 1.0, "fortnights")])
            with self.assertRaises(ValueError):
                compare_bench.medians(path)


class CompareTest(unittest.TestCase):
    def test_compare_passes_a_slowdown_within_the_threshold(self) -> None:
        lines, slower = compare_bench.compare({"plan": 100.0}, {"plan": 109.0}, threshold=0.10)
        self.assertFalse(slower)
        self.assertTrue(lines[0].endswith("ok"))

    def test_compare_fails_a_slowdown_beyond_the_threshold(self) -> None:
        lines, slower = compare_bench.compare({"plan": 100.0}, {"plan": 111.0}, threshold=0.10)
        self.assertTrue(slower)
        self.assertTrue(lines[0].endswith("SLOWER"))

    def test_compare_lists_new_and_removed_benchmarks_without_failing(self) -> None:
        lines, slower = compare_bench.compare({"old": 1.0}, {"new": 1.0}, threshold=0.10)
        self.assertFalse(slower)
        self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
