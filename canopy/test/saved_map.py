"""A saved world's map as map_server would publish it, for launch tests that need canopy's map."""

from __future__ import annotations

import os
import pathlib
import sys

from nav_msgs.msg import OccupancyGrid

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The editor reads saved worlds; its module is the one place the map file format is parsed.
sys.path.insert(0, os.path.join(os.path.dirname(PACKAGE), "editor"))
import world_files as files  # noqa: E402


def occupancy_grid(directory: str) -> OccupancyGrid:
    """Return a saved world's map as map_server would serve it.

    PGM rows run from the top, the grid's from the bottom, and map_saver's greys mean free,
    occupied and unknown.

    Args:
        directory: The world directory, holding map.pgm and map.yaml.

    Returns:
        The map in the map frame.
    """
    world = files.read_map(pathlib.Path(directory))
    with open(os.path.join(directory, "map.pgm"), "rb") as stream:
        raw = stream.read()
    pixels = raw[len(raw) - world["width"] * world["height"] :]
    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.resolution = world["resolution"]
    grid.info.width = world["width"]
    grid.info.height = world["height"]
    grid.info.origin.position.x, grid.info.origin.position.y = world["origin"]
    grid.info.origin.orientation.w = 1.0
    value = {0: 100, 254: 0}
    data = []
    for row in range(world["height"] - 1, -1, -1):
        start = row * world["width"]
        data.extend(value.get(p, -1) for p in pixels[start : start + world["width"]])
    grid.data = data
    return grid
