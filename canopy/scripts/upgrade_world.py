#!/usr/bin/env python3
"""Upgrades a world saved in canopy's retired G1WM format to the current CNPY format, in place.

    upgrade_world.py WORLD_DIR [--check]

Rewrites the four-byte magic at the start of objects.bin and coverage.bin, the only part of the
format that changed. Both files are checked before either is written, so a world is never left
half upgraded. --check reports what would change and writes nothing. Exits 1 when a file is
missing or in neither format.

Python rather than C++: a one-off fix of two files, run by hand on a saved world.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The magic as world_format.hpp writes it: a little-endian uint32.
RETIRED = b"G1WM"
CURRENT = b"CNPY"
FILES = ("objects.bin", "coverage.bin")


def upgrade(directory: Path, *, check: bool) -> list[str]:
    """Upgrade the binary files of one saved world.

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
    if not check:
        for path in retired:
            with path.open("r+b") as stream:
                stream.write(CURRENT)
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
