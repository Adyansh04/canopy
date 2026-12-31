"""Tests of upgrade_world.py: the magic rewritten in place, the floor plan and the map told apart, and
nothing written on a bad world."""

from __future__ import annotations

import struct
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

    def test_upgrade_tells_the_map_from_its_floor_plan(self) -> None:
        # A 4 x 3 cupboard in the lower corner of a 6 x 4 map, drawn solid in both.
        cells = bytes(2 if x < 4 and y < 3 else 1 for y in range(4) for x in range(6))
        plan = b"P5\n6 4\n255\n" + bytes(24)
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"CNPY", b"CNPY")
            header = b"CNPY" + struct.pack("<II", 2, len(cells))
            (directory / "coverage.bin").write_bytes(header + cells + b"rest")
            (directory / "map.pgm").write_bytes(plan)
            (directory / "map.yaml").write_text("image: map.pgm\nresolution: 0.05\n")
            upgrade_world.upgrade(directory, check=True)
            self.assertFalse((directory / "floor_plan.yaml").exists())
            upgrade_world.upgrade(directory, check=False)
            self.assertEqual((directory / "floor_plan.pgm").read_bytes(), plan)
            self.assertIn("image: floor_plan.pgm", (directory / "floor_plan.yaml").read_text())
            self.assertIn("image: map.pgm", (directory / "map.yaml").read_text())
            rows = (directory / "map.pgm").read_bytes()[len(b"P5\n6 4\n255\n") :]
            self.assertEqual(
                rows[18:24], bytes([205, 205, 205, 0, 254, 254])
            )  # The map's lowest row.
            self.assertEqual(rows[6:12], bytes([0, 0, 0, 0, 254, 254]))
            # Once is enough.
            self.assertFalse(
                any("split" in line for line in upgrade_world.upgrade(directory, check=False))
            )

    def test_upgrade_refuses_a_bad_file_before_writing_any(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = _write_world(folder, b"G1WM", b"JUNK")
            with self.assertRaises(ValueError):
                upgrade_world.upgrade(directory, check=False)
            self.assertEqual(_magics(directory), (b"G1WM", b"JUNK"))


if __name__ == "__main__":
    unittest.main()
