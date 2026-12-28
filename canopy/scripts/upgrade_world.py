#!/usr/bin/env python3
"""Upgrades a world an earlier canopy saved, in place.

    upgrade_world.py WORLD_DIR [--check]

- The retired G1WM format becomes CNPY: the four-byte magic at the start of objects.bin and
  coverage.bin, the only part that changed.
- A world without a floor_plan.yaml has its floor plan in map.pgm, whose filled-in furniture draws a
  localiser into it. The plan becomes floor_plan.pgm, and map.pgm the map the world was built on, by
  its surfaces, which coverage.bin holds.

Everything is checked before anything is written, so a world is never left half upgraded. --check
reports what would change and writes nothing. Exits 1 when a file is missing or in neither format.

Python rather than C++: a one-off fix of two files, run by hand on a saved world.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

# The magic as world_format.hpp writes it: a little-endian uint32.
RETIRED = b"G1WM"
CURRENT = b"CNPY"
FILES = ("objects.bin", "coverage.bin")

# Cell classes in coverage.bin, and what map_saver writes for each.
FREE, OCCUPIED = 1, 2
GREY = {FREE: 254, OCCUPIED: 0}
UNKNOWN_GREY = 205


def surfaces_pgm(cells: bytes, width: int, height: int) -> bytes:
    """Return a map as map_saver writes it, unknown wherever an occupied cell touches no free one.

    Args:
        cells: Cell classes, row major from the map's origin.
        width: Columns.
        height: Rows.

    Returns:
        A binary PGM, whose rows run from the map's highest y.
    """

    def shown(x: int, y: int) -> int:
        cell = cells[y * width + x]
        if cell == OCCUPIED and not any(
            cells[row * width + column] == FREE
            for row in range(max(0, y - 1), min(height, y + 2))
            for column in range(max(0, x - 1), min(width, x + 2))
        ):
            return UNKNOWN_GREY
        return GREY.get(cell, UNKNOWN_GREY)

    pixels = bytes(shown(x, y) for y in range(height - 1, -1, -1) for x in range(width))
    return b"P5\n%d %d\n255\n" % (width, height) + pixels


def map_of(directory: Path) -> bytes:
    """Return the map a saved world was built on, as a PGM.

    Args:
        directory: The world directory, holding map.pgm and coverage.bin.

    Raises:
        ValueError: If the two do not have the same size.
    """
    _, size, _ = (directory / "map.pgm").read_bytes().split(b"\n", 2)
    width, height = (int(side) for side in size.split())
    coverage = (directory / "coverage.bin").read_bytes()
    (count,) = struct.unpack_from("<I", coverage, 8)  # After the magic and the version.
    if count != width * height or len(coverage) < 12 + count:
        raise ValueError(f"{directory}: coverage.bin and map.pgm differ in size")
    return surfaces_pgm(coverage[12 : 12 + count], width, height)


def upgrade(directory: Path, *, check: bool) -> list[str]:
    """Upgrade the files of one saved world.

    Args:
        directory: The world directory, holding objects.bin and coverage.bin.
        check: Report only; write nothing.

    Returns:
        One line per file saying what was done, or would be with ``check``.

    Raises:
        ValueError: If a file is missing or starts with neither magic; nothing is written then.
    """
    retired: list[Path] = []
    lines: list[str] = []
    for name in FILES:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"{path}: missing")
        with path.open("rb") as stream:
            magic = stream.read(len(CURRENT))
        if magic == CURRENT:
            lines.append(f"{name}: already CNPY")
        elif magic == RETIRED:
            retired.append(path)
            lines.append(f"{name}: {'would upgrade' if check else 'upgraded'} G1WM to CNPY")
        else:
            raise ValueError(f"{path}: not a canopy world file (starts with {magic!r})")
    split = (directory / "map.yaml").is_file() and not (directory / "floor_plan.yaml").exists()
    built_on = map_of(directory) if split else b""
    if split:
        lines.append(f"map.pgm: {'would split' if check else 'split'} into map and floor plan")
    if not check:
        for path in retired:
            with path.open("r+b") as stream:
                stream.write(CURRENT)
        if split:
            meta = (directory / "map.yaml").read_text()
            (directory / "map.pgm").replace(directory / "floor_plan.pgm")
            (directory / "map.pgm").write_bytes(built_on)
            (directory / "floor_plan.yaml").write_text(meta.replace("map.pgm", "floor_plan.pgm"))
    return lines


def main(argv: list[str]) -> int:
    """Run the upgrade the command line asks for.

    Args:
        argv: The command-line arguments, without the program name.

    Returns:
        The exit status: 0 when the world is upgraded or already current, 1 on an error.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world_dir", type=Path)
    parser.add_argument("--check", action="store_true", help="report only, write nothing")
    args = parser.parse_args(argv)
    try:
        lines = upgrade(args.world_dir, check=args.check)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
