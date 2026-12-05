"""`bog import`: memories with their history, read from a JSON Lines file.

The import is a one-time cutover: it runs once into a store with no
memories, and refuses a store that holds any, or an unreadable memory file,
before it reads the file. An interrupted import is recovered by deleting the
store's memories and running it again.

Each non-blank line is one JSON object, a record:

    kind        required: one of the store's kinds
    title       required
    body        default ""
    scope       a list of scopes, default []
    tags        a list of strings, default []
    status      a checkpoint's open or done
    created     required: ISO 8601 with a timezone; the memory is valid from it
    ended       ISO 8601 with a timezone; the memory stops being valid then,
                with no successor
    source      an object of strings or lists of strings, kept in the
                memory's source; `type` is the import's own, `imported`
    ref         a name for the record, unique in the file
    supersedes  the ref of an earlier record, which this one replaces

Every record is checked, the store's write-path checks included, before
anything is written, so a bad line names itself and leaves the store as it
was. A chain is written as it will be read: a record supersedes a record
that nothing else supersedes and that has no end, and is created no earlier
than it, so the store never turns a supersession into a lost race.

Records are written in time order, each at its `created`, and each end at
its time after the writes of that time; records of one time keep the file's
order. A summary line is derived from the masked body: masking first means
the cut cannot leave half a credential that the mask no longer recognizes.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import cast

from bog.mask import scrub
from bog.store.files import SourceValue, format_time, parse_time
from bog.store.store import Draft, Store, StoreError

LAYER = "imported"
REQUIRED = ("kind", "title", "created")
FIELDS = (*REQUIRED, "body", "scope", "tags", "status", "ended", "source", "ref", "supersedes")
# A derived summary is one line, no longer than this.
SUMMARY_CHARS = 300
ELLIPSIS = "…"


class ImportFileError(ValueError):
    """An import file, or a line of it, that cannot be imported."""


class LineError(ValueError):
    """A problem with one line; the reader adds its number."""


@dataclass(frozen=True)
class Record:
    line: int
    draft: Draft  # through the store's checks
    created: datetime
    ended: datetime | None
    supersedes: int | None  # the index of the record it replaces


@dataclass
class Result:
    written: int = 0  # memories written, or that a dry run would write
    invalidated: int = 0
    by_kind: Counter[str] = field(default_factory=Counter[str])
    by_scope: Counter[str] = field(default_factory=Counter[str])


def summary_line(content: str) -> str:
    """The first line with words, without markdown's marks, cut to one line."""
    for line in content.splitlines():
        text = " ".join(line.replace("**", "").strip().lstrip("#>*-").split())
        if text:
            if len(text) <= SUMMARY_CHARS:
                return text
            return text[: SUMMARY_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return ""


def _string(data: dict[str, object], name: str, default: str | None = None) -> str:
    if name not in data:
        if default is None:
            raise LineError(f"no {name}")
        return default
    value = data[name]
    if not isinstance(value, str):
        raise LineError(f"{name} must be a string")
    return value


def _strings(data: dict[str, object], name: str) -> tuple[str, ...]:
    value = data.get(name, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[object], value)):
        raise LineError(f"{name} must be a list of strings")
    return tuple(cast(list[str], value))


def _time(data: dict[str, object], name: str) -> datetime:
    text = _string(data, name)
    try:
        return parse_time(text)
    # Converting a time near year 1 or 9999 to UTC overflows.
    except (ValueError, OverflowError):
        raise LineError(f"{name} must be an ISO 8601 time with a timezone") from None


def _encodable(value: object) -> bool:
    """Every string in a parsed line, keys included, encodes as UTF-8: a
    lone surrogate escape decodes from JSON but cannot be written."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True
    if isinstance(value, dict):
        return all(_encodable(k) and _encodable(v) for k, v in cast(dict[str, object], value).items())
    if isinstance(value, list):
        return all(_encodable(v) for v in cast(list[object], value))
    return True


def _source(data: dict[str, object], never_store: tuple[re.Pattern[str], ...]) -> dict[str, SourceValue]:
    value = data.get("source", {})
    if not isinstance(value, dict):
        raise LineError("source must be an object")
    source: dict[str, SourceValue] = {"type": LAYER}
    for key, item in cast(dict[str, object], value).items():
        # The store scrubs only values, so a key is kept as written; one the scrub would change is refused unprinted.
        if scrub(key, never_store) != key:
            raise LineError("a source key holds text that the scrub masks or withholds")
        if key == "type":
            raise LineError("source.type is set by the import")
        if isinstance(item, str):
            items: tuple[str, ...] = (item,)
            source[key] = item
        elif isinstance(item, list) and all(isinstance(i, str) for i in cast(list[object], item)):
            items = tuple(cast(list[str], item))
            source[key] = items
        else:
            raise LineError(f"source {key!r} must be a string or a list of strings")
        # The store scrubs each value alone, which misses a rule that needs the key beside it ("password: x").
        if any(scrub(f"{key}: {i}", never_store) != f"{key}: {scrub(i, never_store)}" for i in items):
            raise LineError("a source entry holds text that the scrub masks or withholds")
    return source


def _ref(data: dict[str, object], name: str) -> str | None:
    value = data.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise LineError(f"{name} must be a non-empty string")
    return value


class Reader:
    """The records of one file, checked line by line against the ones before."""

    def __init__(self, store: Store, now: datetime) -> None:
        self.store = store
        self.now = now
        self.records: list[Record] = []
        self.refs: dict[str, int] = {}  # ref -> record index
        self.superseded: dict[int, int] = {}  # record index -> the line that supersedes it

    def add(self, number: int, text: str) -> None:
        try:
            data: object = json.loads(text)
        except json.JSONDecodeError as e:
            raise LineError(f"not JSON: {e.msg} at column {e.colno}") from None
        if not isinstance(data, dict):
            raise LineError("not a JSON object")
        fields = cast(dict[str, object], data)
        if not _encodable(fields):
            raise LineError("holds a string that is not valid UTF-8, such as a lone surrogate escape")
        for name in fields:
            if name not in FIELDS:
                raise LineError(f"unknown field {self._shown(name)}")
        kind, title = _string(fields, "kind"), _string(fields, "title")
        created = _time(fields, "created")
        body = _string(fields, "body", "")
        scope, tags = _strings(fields, "scope"), _strings(fields, "tags")
        status = _string(fields, "status", "")
        ended = _time(fields, "ended") if fields.get("ended") is not None else None
        source = _source(fields, self.store.never_store)
        ref, supersedes = _ref(fields, "ref"), _ref(fields, "supersedes")
        previous = None if supersedes is None else self._predecessor(supersedes, created)
        if ref is not None and ref in self.refs:
            raise LineError(f"ref {self._shown(ref)} is already on line {self.records[self.refs[ref]].line}")
        summary = summary_line(scrub(body, self.store.never_store))
        draft = Draft(kind, title, summary, body, scope, tags, status, created, source)
        try:
            draft = self.store.checked(draft, self.now)
        except StoreError as e:
            raise LineError(str(e)) from None
        if ended is not None:
            if ended < created:
                raise LineError(f"ended is earlier than created: {format_time(ended)}")
            if ended > self.now:
                raise LineError(f"ended is later than now: {format_time(ended)}")
        if previous is not None:
            self.superseded[previous] = number
        if ref is not None:
            self.refs[ref] = len(self.records)
        self.records.append(Record(number, draft, created, ended, previous))

    def _shown(self, text: str) -> str:
        """File text for a message: scrubbed, quoted on one line."""
        return repr(scrub(text, self.store.never_store))

    def _predecessor(self, ref: str, created: datetime) -> int:
        index = self.refs.get(ref)
        shown = self._shown(ref)
        if index is None:
            raise LineError(f"supersedes {shown}, which no earlier line has as its ref")
        if index in self.superseded:
            raise LineError(f"supersedes {shown}, which line {self.superseded[index]} already supersedes")
        previous = self.records[index]
        if previous.ended is not None:
            raise LineError(f"supersedes {shown}, which has an end time")
        if created < previous.created:
            raise LineError(f"created is earlier than that of {shown}, which it supersedes")
        return index


def read(path: Path, store: Store, now: datetime) -> list[Record]:
    try:
        # JSON allows U+2028, U+2029 and NEL raw in a string, so only "\n" ends a line.
        lines = [line.removesuffix("\r") for line in path.read_bytes().decode("utf-8").split("\n")]
    except (OSError, UnicodeDecodeError) as e:
        raise ImportFileError(f"{path}: cannot read: {e}") from None
    reader = Reader(store, now)
    for number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            reader.add(number, text)
        except LineError as e:
            raise ImportFileError(f"line {number}: {e}") from None
    return reader.records


def import_file(store: Store, path: Path, now: datetime, id_floor: int | None = None, dry_run: bool = False) -> Result:
    """Import every record into a store with no memories. Writes nothing
    while any line is refused, nor in a dry run."""
    status = store.status()
    if status.memories or status.errors:
        raise StoreError(
            "the store is not empty: the import runs once, into a store with no memories"
            " (to retry an interrupted import, delete its memories first)"
        )
    records = read(path, store, now)
    if not dry_run and id_floor is not None:
        store.reserve(id_floor)
    # Writes before ends at the same time; records of one time in file order.
    events = sorted(
        [(r.created, 0, i) for i, r in enumerate(records)]
        + [(r.ended, 1, i) for i, r in enumerate(records) if r.ended is not None]
    )
    result = Result()
    ids: dict[int, int] = {}  # record index -> memory id
    for _, end, index in events:
        r = records[index]
        if end:
            assert r.ended is not None
            if not dry_run:
                store.invalidate(ids[index], r.ended, now)
            result.invalidated += 1
            continue
        if not dry_run:
            if r.supersedes is None:
                memory = store.save(r.draft, now)
            else:
                memory = store.supersede(ids[r.supersedes], r.draft, now)
            ids[index] = memory.id
        result.written += 1
        result.by_kind[r.draft.kind] += 1
        result.by_scope.update(r.draft.scope)
    return result
