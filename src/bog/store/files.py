"""Memory files: YAML frontmatter, then the body.

Frontmatter is read with PyYAML's BaseLoader (libyaml's when PyYAML has it,
for hook latency), which keeps every scalar a
string, and coerced field by field: safe_load would turn `no` into False,
`0123` into 83, `1.10` into 1.1 and `12:30:45` into a number of seconds.
It is written as safe_dump writes it, which quotes any string a YAML 1.1
reader would take for another type, so other tools read the same values.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast

import yaml

from bog.mask import scrub
from bog.scopes import SCOPE_RE, normalize, shapes

KINDS = ("learning", "decision", "preference", "checkpoint", "summary", "note")
# source.type; only the extracted layer is ever rebuilt.
LAYERS = ("explicit", "imported", "summary", "extracted")
CHECKPOINT_STATUSES = ("open", "done")
DELIMITER = "---\n"
LOADER: type[yaml.BaseLoader] = getattr(yaml, "CBaseLoader", yaml.BaseLoader)
SLUG_CHARS = 60
# The index stores ids in SQLite INTEGER columns.
MAX_ID = 2**63 - 1

SourceValue = str | tuple[str, ...]
NEXT_LINE = "\u0085"
DOUBLE_QUOTED = '"'


class _Dumper(yaml.SafeDumper):
    """safe_dump's dumper, except that a string holding NEL is double-quoted:
    raw, readers fold it to a space as a line break; double-quoted it is
    written as the escape \\N."""


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = DOUBLE_QUOTED if NEXT_LINE in value else None
    # The stubs leave represent_scalar's value untyped.
    return dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str", value, style=style
    )


_Dumper.add_representer(str, _represent_str)


@dataclass(frozen=True)
class Memory:
    id: int
    kind: str
    title: str
    summary: str
    created: datetime  # valid time: the end of the source span, or the save time
    written_at: datetime
    source: Mapping[str, SourceValue]
    scope: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    status: str = ""
    # When it stopped being current: its superseder's created, or, for a
    # write backdated behind its chain's head, the head's.
    invalidated_at: datetime | None = None
    supersedes: tuple[int, ...] = ()
    superseded_by: int | None = None
    contradicts: tuple[int, ...] = ()
    body: str = ""

    @property
    def layer(self) -> str:
        return cast(str, self.source["type"])


class MemoryFileError(ValueError):
    """A memory file that cannot be read."""


def format_time(t: datetime) -> str:
    if t.tzinfo is None:
        raise ValueError(f"time without a timezone: {t}")
    t = t.astimezone(UTC)
    spec = "microseconds" if t.microsecond else "seconds"
    return t.replace(tzinfo=None).isoformat(timespec=spec) + "Z"


def parse_time(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise ValueError(f"time without a timezone: {text}")
    return t.astimezone(UTC)


def slug(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")[:SLUG_CHARS].strip("-")


def filename(memory: Memory) -> str:
    name = slug(memory.title)
    return f"{memory.id}-{name}.md" if name else f"{memory.id}.md"


def render(memory: Memory) -> str:
    def time_or_empty(t: datetime | None) -> str:
        return "" if t is None else format_time(t)

    source = {k: list(v) if isinstance(v, tuple) else v for k, v in memory.source.items()}
    frontmatter: dict[str, object] = {
        "id": memory.id,
        "kind": memory.kind,
        "title": memory.title,
        "summary": memory.summary,
        "scope": list(memory.scope),
        "tags": list(memory.tags),
        "status": memory.status,
        "created": format_time(memory.created),
        "written_at": format_time(memory.written_at),
        "invalidated_at": time_or_empty(memory.invalidated_at),
        "supersedes": list(memory.supersedes),
        "superseded_by": "" if memory.superseded_by is None else memory.superseded_by,
        "contradicts": list(memory.contradicts),
        "source": source,
    }
    # A wide line keeps a long summary on one line for whoever edits the file.
    # The stubs type width with _typeshed.FloatInt, which pyright's typeshed lacks.
    head = yaml.dump(  # pyright: ignore[reportUnknownMemberType]
        frontmatter, Dumper=_Dumper, sort_keys=False, allow_unicode=True, default_flow_style=None, width=1 << 20
    )
    body = memory.body.strip("\n")
    return DELIMITER + head + DELIMITER + (body + "\n" if body else "")


def parse(text: str) -> Memory:
    text = text.replace("\r\n", "\n")
    if not text.startswith(DELIMITER):
        raise MemoryFileError("no frontmatter: the file must start with '---'")
    rest = text[len(DELIMITER) :]
    if rest.startswith(DELIMITER):
        head, body = "", rest[len(DELIMITER) :]
    else:
        end = rest.find("\n" + DELIMITER)
        if end < 0:
            if not rest.endswith("\n---"):
                raise MemoryFileError("the frontmatter has no closing '---'")
            end = len(rest) - len("\n---")
        head, body = rest[: end + 1], rest[end + 1 + len(DELIMITER) :]
    try:
        data: object = yaml.load(head, Loader=LOADER)
    except yaml.YAMLError as e:
        raise MemoryFileError(f"invalid frontmatter: {e}") from None
    if not isinstance(data, dict):
        raise MemoryFileError("the frontmatter is not a mapping")
    return _memory(cast(dict[str, object], data), body.strip("\n"))


FIELDS = (
    "id",
    "kind",
    "title",
    "summary",
    "scope",
    "tags",
    "status",
    "created",
    "written_at",
    "invalidated_at",
    "supersedes",
    "superseded_by",
    "contradicts",
    "source",
)
# Fields that files from earlier versions may hold and that mean nothing now:
# read and dropped, so those files still load rather than become error rows.
RETIRED_FIELDS = ("key",)


def _memory(data: dict[str, object], body: str) -> Memory:
    for name in data:
        if name not in FIELDS and name not in RETIRED_FIELDS:
            raise MemoryFileError(f"unknown field {name}")
    kind = _text(data, "kind", required=True)
    if kind not in KINDS:
        raise MemoryFileError(f"kind must be one of {', '.join(KINDS)}: {kind}")
    scope = tuple(normalize(s) for s in _texts(data, "scope"))
    for s in scope:
        if not SCOPE_RE.fullmatch(s):
            raise MemoryFileError(f"scope {scrub(s, ())!r} is not {shapes(s)}")
    invalidated = _text(data, "invalidated_at")
    superseded_by = _text(data, "superseded_by")
    return Memory(
        id=_int(_text(data, "id", required=True), "id"),
        kind=kind,
        title=_text(data, "title", required=True),
        summary=_text(data, "summary"),
        created=_time(_text(data, "created", required=True), "created"),
        written_at=_time(_text(data, "written_at", required=True), "written_at"),
        source=_source(data.get("source")),
        scope=scope,
        tags=_texts(data, "tags"),
        status=_text(data, "status"),
        invalidated_at=_time(invalidated, "invalidated_at") if invalidated else None,
        supersedes=tuple(_int(v, "supersedes") for v in _texts(data, "supersedes")),
        superseded_by=_int(superseded_by, "superseded_by") if superseded_by else None,
        contradicts=tuple(_int(v, "contradicts") for v in _texts(data, "contradicts")),
        body=body,
    )


def _text(data: dict[str, object], name: str, required: bool = False) -> str:
    value = data.get(name, "")
    if not isinstance(value, str):
        raise MemoryFileError(f"{name} must be a single value")
    if required and not value:
        raise MemoryFileError(f"{name} is missing")
    return value


def _texts(data: dict[str, object], name: str) -> tuple[str, ...]:
    value = data.get(name, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[object], value)):
        raise MemoryFileError(f"{name} must be a list of values")
    return tuple(cast(list[str], value))


def _int(text: str, name: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise MemoryFileError(f"{name} must be a whole number: {text}")
    value = int(text)
    if value > MAX_ID:
        raise MemoryFileError(f"{name} is larger than {MAX_ID}: {text}")
    return value


def _time(text: str, name: str) -> datetime:
    try:
        return parse_time(text)
    # Converting a time near year 1 or 9999 to UTC overflows.
    except (ValueError, OverflowError) as e:
        raise MemoryFileError(f"{name}: {e}") from None


def _source(value: object) -> dict[str, SourceValue]:
    if not isinstance(value, dict):
        raise MemoryFileError("source must be a mapping")
    source: dict[str, SourceValue] = {}
    for k, v in cast(dict[str, object], value).items():
        if isinstance(v, str):
            source[k] = v
        elif isinstance(v, list) and all(isinstance(i, str) for i in cast(list[object], v)):
            source[k] = tuple(cast(list[str], v))
        else:
            raise MemoryFileError(f"source.{k} must be a value or a list of values")
    if source.get("type") not in LAYERS:
        raise MemoryFileError(f"source.type must be one of {', '.join(LAYERS)}")
    return source
