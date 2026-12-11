"""Tests of upgrade_world.py: the magic rewritten in place, and nothing written on a bad world."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import upgrade_world  # noqa: E402


def _write_world(folder: str, objects: bytes, coverage: bytes) -> Path:
    directory = Path(folder)
    (directory / "objects.bin").write_bytes(objects + b"\x01\x00\x00\x00rest")
    (directory / "coverage.bin").write_bytes(coverage + b"\x02\x00\x00\x00rest")
    return directory


def _magics(directory: Path) -> tuple[bytes, bytes]:
    return (
        (directory / "objects.bin").read_bytes()[:4],
        (directory / "coverage.bin").read_bytes()[:4],
    )


class UpgradeTest(unittest.TestCase):
    def test_upgrade_rewrites_only_the_magic(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"G1WM", b"G1WM")
            upgrade_world.upgrade(directory, check=False)
            self.assertEqual(_magics(directory), (b"CNPY", b"CNPY"))
            self.assertEqual((directory / "objects.bin").read_bytes()[4:], b"\x01\x00\x00\x00rest")

    def test_upgrade_with_check_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"G1WM", b"G1WM")
            lines = upgrade_world.upgrade(directory, check=True)
            self.assertEqual(_magics(directory), (b"G1WM", b"G1WM"))
            self.assertTrue(all("would upgrade" in line for line in lines))

    def test_upgrade_leaves_a_current_world_alone(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"CNPY", b"CNPY")
            lines = upgrade_world.upgrade(directory, check=False)
            self.assertEqual(_magics(directory), (b"CNPY", b"CNPY"))
            self.assertTrue(all("already" in line for line in lines))

    def test_upgrade_refuses_a_bad_file_before_writing_any(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"G1WM", b"JUNK")
            with self.assertRaises(ValueError):
                upgrade_world.upgrade(directory, check=False)
            self.assertEqual(_magics(directory), (b"G1WM", b"JUNK"))


if __name__ == "__main__":
    unittest.main()
