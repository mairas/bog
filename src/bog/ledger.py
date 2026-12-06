"""A session's ledger: the memory ids its context holds, so that recall does
not inject them again.

It holds the ids bog delivered and every `bog:<id>` written in the session's
transcript: MCP results, the recall agent's reports in Agent results, the
session's own saves, injected context Claude Code recorded. Each id keeps the
transcript position (a byte offset) where it last entered. A compaction
boundary drops every id that entered before it except those in its
preserved segment, which Claude Code carries over verbatim; its summary and
what follows it build the ledger up anew.

The transcript is read from a saved offset, whole lines only, so each hook
reads only the tail written since the last one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from bog.state import read_json, write_json

LEDGER_FILE = "ledger.json"
ID_RE = re.compile(rb"bog:(\d{1,18})(?!\d)")
BOUNDARY_MARK = b"compact_boundary"


def size(transcript: Path | None) -> int:
    try:
        return transcript.stat().st_size if transcript else 0
    except OSError:
        return 0


def _lines(data: bytes, start: int) -> Iterator[tuple[int, bytes]]:
    """Each whole line with its position."""
    position = start
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            return
        yield position, line
        position += len(line)


def _boundary(line: bytes) -> dict[str, object] | None:
    if BOUNDARY_MARK not in line:
        return None
    try:
        entry: object = json.loads(line)
    except ValueError:
        return None
    if not isinstance(entry, dict):
        return None
    entry = cast(dict[str, object], entry)
    return entry if entry.get("type") == "system" and entry.get("subtype") == "compact_boundary" else None


def _preserved(entry: dict[str, object]) -> tuple[str, str] | None:
    metadata = entry.get("compactMetadata")
    segment = cast(dict[str, object], metadata).get("preservedSegment") if isinstance(metadata, dict) else None
    if not isinstance(segment, dict):
        return None
    head, tail = cast(dict[str, object], segment).get("headUuid"), cast(dict[str, object], segment).get("tailUuid")
    return (head, tail) if isinstance(head, str) and isinstance(tail, str) else None


def _uuid(line: bytes) -> str | None:
    try:
        entry: object = json.loads(line)
    except ValueError:
        return None
    uuid = cast(dict[str, object], entry).get("uuid") if isinstance(entry, dict) else None
    return uuid if isinstance(uuid, str) else None


@dataclass
class Ledger:
    offset: int = 0
    ids: dict[int, int] = field(default_factory=dict[int, int])  # id -> position it last entered at
    # When the session's context last started: its start, or its latest
    # compaction or /clear. Its own memories valid after then are in context.
    context_started: str | None = None

    def held(self) -> frozenset[int]:
        return frozenset(self.ids)

    def deliver(self, ids: Iterable[int], position: int) -> None:
        for memory_id in ids:
            self.ids[memory_id] = max(position, self.ids.get(memory_id, position))

    def reset(self, position: int) -> None:
        """A context that starts afresh at the position: nothing before it counts."""
        self.ids.clear()
        self.offset = position

    def rebuild(self, transcript: Path | None) -> None:
        """Read the whole transcript again, as for a resumed or forked session."""
        self.offset = 0
        self.scan(transcript)

    def scan(self, transcript: Path | None) -> bool:
        """Read the transcript's new whole lines; whether they held a compaction."""
        if transcript is None:
            return False
        end = size(transcript)
        if end < self.offset:
            self.offset = 0
        if end == self.offset:
            return False
        try:
            with transcript.open("rb") as f:
                f.seek(self.offset)
                data = f.read(end - self.offset)
        except OSError:
            return False
        compacted = False
        for position, line in _lines(data, self.offset):
            entry = _boundary(line)
            if entry is not None:
                compacted = True
                self._compacted(transcript, position, _preserved(entry))
            self.deliver((int(m) for m in ID_RE.findall(line)), position)
            self.offset = position + len(line)
        return compacted

    def _compacted(self, transcript: Path, position: int, preserved: tuple[str, str] | None) -> None:
        self.ids = {i: p for i, p in self.ids.items() if p > position}
        if preserved is None:
            return
        head, tail = preserved
        with transcript.open("rb") as f:
            data = f.read(position)
        inside = False
        for _, line in _lines(data, 0):
            uuid = _uuid(line) if inside or head.encode() in line else None
            inside = inside or uuid == head
            if inside:
                self.deliver((int(m) for m in ID_RE.findall(line)), position)
            if uuid == tail:
                return


def load(directory: Path) -> Ledger:
    data = read_json(directory / LEDGER_FILE)
    if data is None:
        return Ledger()
    offset, ids, started = data.get("offset"), data.get("ids"), data.get("context_started")
    if not isinstance(offset, int) or not isinstance(ids, dict):
        return Ledger()
    held: dict[int, int] = {}
    for key, position in cast(dict[str, object], ids).items():
        if key.isdigit() and isinstance(position, int):
            held[int(key)] = position
    return Ledger(offset, held, started if isinstance(started, str) else None)


def save(directory: Path, ledger: Ledger) -> None:
    ids = {str(k): v for k, v in ledger.ids.items()}
    data = {"offset": ledger.offset, "ids": ids, "context_started": ledger.context_started}
    write_json(directory / LEDGER_FILE, data)
