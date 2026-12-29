"""Voxel keys and footprints: canopy's key layout, box fits, polygons and shells."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence


# canopy's voxel keys: 21 bits an axis, offset so negative cells fit (objects/detail/object_support.hpp).
KEY_BITS = 21
KEY_MASK = (1 << KEY_BITS) - 1
KEY_OFFSET = 1 << 20


# Share of footprint points left off each box side, as canopy's ObjectMapParams::box_trim.
BOX_TRIM = 0.02


def key_of(x: float, y: float, z: float, voxel: float) -> int:
    def axis(value: float) -> int:
        cell = math.floor(value / voxel) + KEY_OFFSET
        return min(max(cell, 0), KEY_MASK)

    return (axis(x) << (2 * KEY_BITS)) | (axis(y) << KEY_BITS) | axis(z)


def centre_of(key: int, voxel: float) -> tuple[float, float, float]:
    def axis(bits: int) -> float:
        return ((bits & KEY_MASK) - KEY_OFFSET + 0.5) * voxel

    return axis(key >> (2 * KEY_BITS)), axis(key >> KEY_BITS), axis(key)


def shifted(key: int, dx: int, dy: int, dz: int) -> int:
    def step(bits: int, delta: int) -> int:
        return ((bits & KEY_MASK) + delta) & KEY_MASK

    return (
        (step(key >> (2 * KEY_BITS), dx) << (2 * KEY_BITS))
        | (step(key >> KEY_BITS, dy) << KEY_BITS)
        | step(key, dz)
    )


def overlap(inner: Collection[int], outer: Collection[int]) -> float:
    """Share of a sample of `inner`'s voxels within one voxel of `outer`'s, as canopy measures it."""
    if not inner or not outer:
        return 0.0
    keys = sorted(inner)
    sample = keys[:: -(-len(keys) // 600)]
    near = sum(
        1
        for key in sample
        if any(
            shifted(key, dx, dy, dz) in outer
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        )
    )
    return near / len(sample)


def fit_box(keys: Iterable[int], voxel: float, yaw: float) -> tuple[list[float], list[float]]:
    """The footprint box of `keys` along `yaw`, trimmed as canopy trims it: (centre, size)."""
    c, s = math.cos(yaw), math.sin(yaw)
    along, across = [], []
    for key in keys:
        x, y, _ = centre_of(key, voxel)
        along.append(x * c + y * s)
        across.append(y * c - x * s)
    along.sort()
    across.sort()
    trim = int(BOX_TRIM * len(along))
    low_u, high_u = along[trim], along[len(along) - 1 - trim]
    low_v, high_v = across[trim], across[len(across) - 1 - trim]
    mid_u, mid_v = (low_u + high_u) / 2, (low_v + high_v) / 2
    centre = [mid_u * c - mid_v * s, mid_u * s + mid_v * c]
    return centre, [high_u - low_u + voxel, high_v - low_v + voxel]


def z_range(keys: Iterable[int], voxel: float) -> tuple[float, float]:
    zs = [centre_of(key, voxel)[2] for key in keys]
    return min(zs) - voxel / 2, max(zs) + voxel / 2


def inside(polygon: Sequence[Sequence[float]], x: float, y: float) -> bool:
    """Even-odd test of a point against a polygon of [x, y] corners."""
    hit = False
    for i, (x0, y0) in enumerate(polygon):
        x1, y1 = polygon[(i + 1) % len(polygon)]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def lattice(polygon: Sequence[Sequence[float]], step: float = 0.2) -> set[tuple[float, float]]:
    """The points inside a polygon on a grid of ``step`` metres all polygons share."""
    if len(polygon) < 3:
        return set()
    (x0, x1), (y0, y1) = ((min(v), max(v)) for v in zip(*polygon, strict=True))
    return {
        (i * step, j * step)
        for i in range(math.ceil(x0 / step), math.floor(x1 / step) + 1)
        for j in range(math.ceil(y0 / step), math.floor(y1 / step) + 1)
        if inside(polygon, i * step, j * step)
    }


def box_corners(centre: Sequence[float], size: Sequence[float], yaw: float) -> list[list[float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [centre[0] + c * u - s * v, centre[1] + s * u + c * v]
        for u, v in (
            (size[0] / 2, size[1] / 2),
            (-size[0] / 2, size[1] / 2),
            (-size[0] / 2, -size[1] / 2),
            (size[0] / 2, -size[1] / 2),
        )
    ]


def shell(
    centre: Sequence[float],
    size: Sequence[float],
    yaw: float,
    z_min: float,
    z_max: float,
    voxel: float,
) -> set[int]:
    """Voxel keys over a box's sides and top: what a camera would have measured of it."""
    keys = set()
    c, s = math.cos(yaw), math.sin(yaw)
    half_u, half_v = size[0] / 2, size[1] / 2
    step = voxel * 0.9
    us = [-half_u + i * step for i in range(int(size[0] / step) + 1)] + [half_u]
    vs = [-half_v + i * step for i in range(int(size[1] / step) + 1)] + [half_v]
    zs = [z_min + voxel / 2 + i * step for i in range(max(1, int((z_max - z_min) / step)))]

    def add(u: float, v: float, z: float) -> None:
        keys.add(key_of(centre[0] + c * u - s * v, centre[1] + s * u + c * v, z, voxel))

    for z in zs:
        for u in us:
            add(u, -half_v, z)
            add(u, half_v, z)
        for v in vs:
            add(-half_u, v, z)
            add(half_u, v, z)
    top = z_max - voxel / 2
    for u in us:
        for v in vs:
            add(u, v, top)
    return keys
