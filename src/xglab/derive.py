"""Derive the shot table from the original Wyscout files.

One row per shot event (eventId 10). Penalties and direct free kicks are separate event types in
the dataset and are not included. The rows are sorted by kickoff, match, period and time, and the
uncompressed CSV is identical on every rebuild, so its SHA-256 can be pinned.

Columns: event_id, match_id, competition, kickoff_utc, period, x, y, header, goal
- x, y: shot location in Wyscout coordinates, percent of the pitch from the attacking side
- header: 1 if the shot was taken with the head or body (tag 403)
- goal: 1 if the shot scored (tag 101)
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

COMPETITIONS = ("England", "France", "Germany", "Italy", "Spain", "World_Cup", "European_Championship")
COLUMNS = ("event_id", "match_id", "competition", "kickoff_utc", "period", "x", "y", "header", "goal")
PERIODS = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}
SHOT, GOAL, HEAD_OR_BODY = 10, 101, 403


def _load(archive: zipfile.ZipFile, name: str) -> list[dict]:
    with archive.open(name) as handle:
        return json.load(handle)


def shot_rows(raw: Path) -> list[list[object]]:
    rows = []
    with (
        zipfile.ZipFile(raw / "matches.zip") as matches_zip,
        zipfile.ZipFile(raw / "events.zip") as events_zip,
    ):
        for competition in COMPETITIONS:
            kickoff = {m["wyId"]: m["dateutc"] for m in _load(matches_zip, f"matches_{competition}.json")}
            for event in _load(events_zip, f"events_{competition}.json"):
                if event["eventId"] != SHOT:
                    continue
                tags = {tag["id"] for tag in event["tags"]}
                start = event["positions"][0]
                rows.append(
                    [
                        event["id"],
                        event["matchId"],
                        competition,
                        kickoff[event["matchId"]],
                        event["matchPeriod"],
                        start["x"],
                        start["y"],
                        int(HEAD_OR_BODY in tags),
                        int(GOAL in tags),
                        event["eventSec"],
                    ]
                )
    rows.sort(key=lambda r: (r[3], r[1], PERIODS.get(r[4], 9), r[9], r[0]))
    return [row[:-1] for row in rows]


def csv_text(rows: list[list[object]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
    return buffer.getvalue()


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_table(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz,
    ):
        gz.write(text.encode("utf-8"))


def read_text(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return handle.read()
