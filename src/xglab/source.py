"""The original data: two files of the public Wyscout dataset on figshare, pinned by SHA-256.

Pappalardo, L., Cintia, P., Rossi, A. et al. A public data set of spatio-temporal match events in
soccer competitions. Scientific Data 6, 236 (2019). https://doi.org/10.1038/s41597-019-0247-7
Dataset: Pappalardo, L., Massucco, E. Soccer match event dataset. figshare (2019).
https://doi.org/10.6084/m9.figshare.c.4415000 · License: CC BY 4.0
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    size: int
    sha256: str


FILES = (
    SourceFile(
        "events.zip",
        "https://ndownloader.figshare.com/files/14464685",
        77_323_413,
        "877e015b716ffdeea18f04418e3f24fed307ed03c37ff305cabe1f47c4822a45",
    ),
    SourceFile(
        "matches.zip",
        "https://ndownloader.figshare.com/files/14464622",
        645_097,
        "c8f92bb7533e5c127e043cee764c991b5c25b4f5e70a65be931baae0b1765ce9",
    ),
)


class SourceError(RuntimeError):
    """A source file is missing, incomplete or does not match its pinned checksum."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(folder: Path) -> None:
    for item in FILES:
        path = folder / item.name
        if not path.is_file():
            raise SourceError(f"{path} is missing; run: xglab fetch")
        if path.stat().st_size != item.size or sha256(path) != item.sha256:
            raise SourceError(f"{path} does not match the pinned SHA-256 {item.sha256}")


def fetch(folder: Path, *, log=print) -> None:
    """Download the original files from figshare unless a verified copy is already there."""
    folder.mkdir(parents=True, exist_ok=True)
    for item in FILES:
        path = folder / item.name
        if path.is_file() and path.stat().st_size == item.size and sha256(path) == item.sha256:
            log(f"{item.name}: present, SHA-256 verified")
            continue
        partial = path.with_name(path.name + ".partial")
        log(f"{item.name}: downloading {item.size / 1e6:.1f} MB from {item.url}")
        request = urllib.request.Request(item.url, headers={"User-Agent": "expected-goals-calibration-lab"})
        with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if sha256(partial) != item.sha256:
            partial.unlink()
            raise SourceError(f"{item.name} from {item.url} does not match the pinned SHA-256 {item.sha256}")
        partial.replace(path)
        log(f"{item.name}: SHA-256 verified")
