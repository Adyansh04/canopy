"""A world folder's files: the lock canopy shares, save stamps, the config, the map, PNG and atomic writes."""

from __future__ import annotations

import contextlib
import fcntl
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterator


HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "canopy" / "config"
VOCABULARY = HERE.parent / "canopy_perception" / "config" / "detector.yaml"


# objects.bin's header, as canopy writes it (store/detail/world_format.hpp).
MAGIC = 0x59504E43  # ASCII "CNPY"
BIN_VERSION = 1


@contextlib.contextmanager
def world_lock(directory: Path, exclusive: bool) -> Iterator[None]:
    """Holds canopy's WorldLock on world_dir/.lock while a world is read or written.

    No save interleaves with another save or a load, whichever program makes it.
    """
    handle = None
    # Read-only when another user made the file: flock needs no write access.
    for flags in (os.O_RDWR | os.O_CREAT, os.O_RDONLY):
        with contextlib.suppress(OSError):
            handle = os.open(directory / ".lock", flags, 0o666)
            break
    try:
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        if handle is not None:
            os.close(handle)


def stamp_of(path: str | Path) -> tuple[int, int]:
    """Which save of world.yaml is on disk, as an (inode, mtime in ns) pair.

    canopy replaces the file, so a save within one mtime tick still has a new inode.
    """
    info = os.stat(path)
    return info.st_ino, info.st_mtime_ns


def read_config(
    config: Path,
) -> tuple[set[str], dict[str, str], list[str], dict[str, str], float]:
    """Known labels, synonyms (other word -> the table's), room types, words for them and the voxel.

    They are read from canopy's config and the detector's word list.
    """
    labels, synonyms, types, room_words, voxel = set(), {}, [], {}, 0.04
    if VOCABULARY.exists():
        with open(VOCABULARY) as stream:
            body = yaml.safe_load(stream) or {}
        for node in body.values():
            labels.update((node or {}).get("ros__parameters", {}).get("phrases", []))
    table = config / "room_types.yaml"
    if table.exists():
        with open(table) as stream:
            body = yaml.safe_load(stream) or {}
        for room_type, entry in (body.get("room_types") or {}).items():
            types.append(room_type)
            labels.update((entry or {}).get("objects", {}))
        for word, others in (body.get("synonyms") or {}).items():
            for other in others:
                synonyms[other.lower()] = word
        for room_type, others in (body.get("room_words") or {}).items():
            for other in others:
                room_words[other.lower()] = room_type
    # For worlds saved before world.yaml carried it: the size canopy maps objects at.
    params = config / "canopy.yaml"
    if params.exists():
        with open(params) as stream:
            body = yaml.safe_load(stream) or {}
        for node in body.values():
            objects = (node or {}).get("ros__parameters", {}).get("objects") or {}
            voxel = float(objects.get("voxel", voxel))
    # A hallway is typed by its shape, not the table.
    return labels, synonyms, sorted(set(types) | {"hallway"}), room_words, voxel


def read_map(directory: Path) -> dict[str, Any]:
    """The floor plan: resolution, origin, size, and the PNG the page draws with its CRC.

    A world from before floor_plan.yaml has its plan in map.yaml.
    """
    plan = directory / "floor_plan.yaml"
    with open(plan if plan.exists() else directory / "map.yaml") as stream:
        meta = yaml.safe_load(stream)
    data = (directory / meta["image"]).read_bytes()
    fields = []
    at = 0
    while len(fields) < 4:
        # P5, width, height and maxval, whitespace separated, comments skipped.
        while data[at : at + 1].isspace():
            at += 1
        if data[at : at + 1] == b"#":
            at = data.index(b"\n", at) + 1
            continue
        end = at
        while not data[end : end + 1].isspace():
            end += 1
        fields.append(data[at:end])
        at = end
    if fields[0] != b"P5":
        raise ValueError("map image is not a binary PGM")
    width, height = int(fields[1]), int(fields[2])
    image = png(width, height, data[at + 1 : at + 1 + width * height])
    return {
        "resolution": float(meta["resolution"]),
        "origin": [float(v) for v in meta["origin"][:2]],
        "width": width,
        "height": height,
        "crc": zlib.crc32(image),
        "image": image,
    }


def png(width: int, height: int, grey: bytes) -> bytes:
    """An 8-bit greyscale PNG, with the standard library alone."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + grey[y * width : (y + 1) * width] for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def write_atomically(path: Path, data: bytes) -> None:
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        # Owned and moded like the file it replaces, so canopy can overwrite it later.
        if path.exists():
            info = path.stat()
            os.chmod(temporary, info.st_mode & 0o7777)
            if hasattr(os, "chown"):
                try:
                    os.chown(temporary, info.st_uid, info.st_gid)
                except PermissionError:
                    pass
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
