"""Append-only JSON Lines results, as the harness's passes record them: one
record a line in a 0600 file, each key's latest record the one that counts,
every record kept in history. A line that does not parse as a record, such
as a torn last line a killed run left, is counted and skipped, and its key
is done again."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Hashable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from bog.claude import USAGE_FIELDS, Call

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

R = TypeVar("R", bound="DataclassInstance")
K = TypeVar("K", bound=Hashable)
Json = dict[str, object]


class Malformed(ValueError):
    """A line that is not a record of the file's shape."""


def field(record: Json, name: str) -> object:
    if name not in record:
        raise Malformed(f"no {name}")
    return record[name]


def string(record: Json, name: str) -> str:
    value = field(record, name)
    if not isinstance(value, str):
        raise Malformed(f"{name} is not a string")
    return value


def optional_string(record: Json, name: str) -> str | None:
    value = record.get(name)
    if value is not None and not isinstance(value, str):
        raise Malformed(f"{name} is not a string")
    return value


def integer(record: Json, name: str) -> int:
    value = field(record, name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise Malformed(f"{name} is not an integer")
    return value


def optional_integer(record: Json, name: str) -> int | None:
    value = record.get(name)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise Malformed(f"{name} is not an integer")
    return value


def items(record: Json, name: str) -> list[object] | None:
    value = record.get(name)
    if value is not None and not isinstance(value, list):
        raise Malformed(f"{name} is not a list")
    return None if value is None else cast(list[object], value)


def objects(record: Json, name: str) -> list[Json] | None:
    found = items(record, name)
    if found is None:
        return None
    if not all(isinstance(item, dict) for item in found):
        raise Malformed(f"{name} holds a non-object")
    return [cast(Json, item) for item in found]


def integers(record: Json, name: str) -> list[int] | None:
    found = items(record, name)
    if found is None:
        return None
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in found):
        raise Malformed(f"{name} holds a non-integer")
    return [cast(int, item) for item in found]


def strings(record: Json, name: str) -> list[str] | None:
    found = items(record, name)
    if found is None:
        return None
    if not all(isinstance(item, str) for item in found):
        raise Malformed(f"{name} holds a non-string")
    return [cast(str, item) for item in found]


def number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def call_from(record: Json) -> Call:
    raw_usage = record.get("usage")
    usage = cast(Json, raw_usage) if isinstance(raw_usage, dict) else {}
    duration = record.get("duration_ms")
    return Call(
        {k: v if isinstance(v := usage.get(k), int) and not isinstance(v, bool) else None for k in USAGE_FIELDS},
        number(record.get("cost_usd")),
        duration if isinstance(duration, int) and not isinstance(duration, bool) else None,
        number(record.get("wall_seconds")) or 0.0,
        strings(record, "models") or [],
        optional_string(record, "error"),
    )


def calls_from(record: Json) -> list[Call]:
    return [call_from(c) for c in objects(record, "calls") or []]


@dataclass(frozen=True)
class Cost:
    """Model calls, the four token counts and wall seconds."""

    calls: int
    tokens: tuple[int, ...]
    seconds: float


def cost(made: list[Call]) -> Cost:
    tokens = tuple(sum(c.usage.get(f) or 0 for c in made) for f in USAGE_FIELDS)
    return Cost(len(made), tokens, sum(c.wall_seconds for c in made))


class Results(Generic[R, K]):
    def __init__(self, path: Path, parse: Callable[[Json], R], key: Callable[[R], K]) -> None:
        self.path = path
        self.key = key
        self.records: dict[K, R] = {}
        self.history: dict[K, list[R]] = {}
        self.added: set[K] = set()  # by this process
        self.malformed = 0
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            text = ""
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                raw: object = json.loads(line)
                if not isinstance(raw, dict):
                    raise Malformed("not an object")
                record = parse(cast(Json, raw))
            except ValueError:
                self.malformed += 1
                continue
            self._index(record)

    def _index(self, record: R) -> None:
        key = self.key(record)
        self.records[key] = record
        self.history.setdefault(key, []).append(record)

    def get(self, key: K) -> R | None:
        return self.records.get(key)

    def append(self, record: R) -> None:
        if not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, mode=PRIVATE_DIR)
        data = (json.dumps(asdict(record), ensure_ascii=False) + "\n").encode()
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, PRIVATE_FILE)
        try:
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                data = b"\n" + data
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
        finally:
            os.close(fd)
        self._index(record)
        self.added.add(self.key(record))
