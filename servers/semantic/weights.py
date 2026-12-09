"""Model weights the server downloads on first use, each pinned by its SHA-256.

Only a server whose detector needs a file fetches it, so a robot that segments elsewhere (SAM 3.1
through a ROS service, with ``--detector none``) never downloads YOLOE.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from collections.abc import Iterable
from pathlib import Path

RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
#: File name to SHA-256, as the release lists them: a file that differs is refused, not loaded.
PINNED = {
    "yoloe-26l-seg.pt": "a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9",
    "yoloe-26l-seg-pf.pt": "8b0ff5ecfd5baa0ebed509efb00aacff52faae2f6770e7ffa2a223231b9653c0",
    "mobileclip2_b.ts": "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
}
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def ensure(directory: Path, names: Iterable[str], timeout_s: float = 60.0) -> None:
    """Make each named file present in a folder, downloading the pinned ones that are missing.

    Args:
        directory: The weights folder; created if missing.
        names: File names in it. A pinned name is checked against its SHA-256, and fetched from
            the release when absent; any other name must already be there.
        timeout_s: How long a stalled download waits for data, in seconds.

    Raises:
        FileNotFoundError: If a file that is not pinned is missing.
        RuntimeError: If a download fails, or a file differs from its pinned SHA-256.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = directory / name
        expected = PINNED.get(name)
        if expected is None:
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing, and it is not a file this server fetches"
                )
            continue
        if not path.is_file():
            _download(f"{RELEASE}/{name}", path, expected, timeout_s)
        elif sha256_of(path) != expected:
            raise RuntimeError(f"{path} is not the release's file; delete it to fetch it again")


def _download(url: str, path: Path, expected: str, timeout_s: float) -> None:
    """Fetch a file into place through a .part file, so no half or wrong file is ever loaded."""
    part = path.with_name(path.name + ".part")
    print(f"  fetching {path.name}", file=sys.stderr, flush=True)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response, open(part, "wb") as out:
            while chunk := response.read(CHUNK):
                digest.update(chunk)
                out.write(chunk)
    except OSError as error:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{url} could not be fetched: {error}") from error
    if digest.hexdigest() != expected:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{url} is not the pinned file (SHA-256 {digest.hexdigest()})")
    part.replace(path)
