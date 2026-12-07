"""The older-sessions file: sessions older than Claude Code's transcripts, as JSON Lines.

Each non-blank line is one session:

    {"session": "<id>", "scope": ["repo:owner/name", ...],
     "entries": [{"id": "<id>", "at": "2025-11-01T10:00:00Z",
                  "role": "user" | "assistant" | "tool", "text": "...",
                  "tool": "<name, for role tool only>"}]}

The whole file is checked before it is used, and a bad line is refused by
its number: a session id is letters, digits, `-` and `_`, given once; each
scope fits a shape and a `dir:` scope holds no never_store text; entry ids
are unique within their session; times carry a timezone; no key is unknown.
The file holds only sessions a person ran.

A session's entries, in time order, become the extractor's items as a
transcript's do: a user entry is cited as the user's, an assistant entry
as the session's, a tool entry as that tool's output, cut short. Reminders
are stripped, and an entry naming a memory by `bog:<id>` is dropped, its
memory shown to the draft call as already held, as are the entries of bog's
own tools and of those matching `extract.skip_tools`. A session is cut into
spans on entry boundaries where a span's text reaches `extract.span_chars`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from bog.extract import (
    AGENT_RESULT_CHARS,
    AGENT_TOOLS,
    ID_RE,
    TOOL_RESULT_CHARS,
    Item,
    Span,
    cut,
    render_item,
    skipped_call,
)
from bog.mask import scrub
from bog.provenance import SESSION, TOOL, USER, Cited
from bog.scopes import DIR_PREFIX, SCOPE_RE, normalize, shapes
from bog.state import safe_name
from bog.transcripts import parse_time, strip_reminders

ROLES = {"user": Cited(USER), "assistant": Cited(SESSION), "tool": Cited(TOOL)}
SESSION_KEYS = ("session", "scope", "entries")
ENTRY_KEYS = ("id", "at", "role", "text", "tool")
# Times carry their zone: one read as local would move a span against the transcripts'.
ZONED_RE = re.compile(r".*(?:Z|[+-]\d{2}:?\d{2})")


class OlderFileError(ValueError):
    """An older-sessions file, or a line of it, that cannot be used."""


class _LineError(ValueError):
    """A problem with one line; the reader adds its number."""


@dataclass(frozen=True)
class OlderEntry:
    id: str
    at: datetime
    stamp: str  # `at` as the file gives it
    role: str
    text: str
    tool: str | None = None


@dataclass(frozen=True)
class Session:
    id: str
    scope: tuple[str, ...]
    entries: tuple[OlderEntry, ...]


def read(path: Path, never_store: Iterable[re.Pattern[str]] = ()) -> list[Session]:
    """Every session in the file, each line checked; OlderFileError names the first bad line."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise OlderFileError(f"{path}: cannot read: {e}") from None
    never_store = tuple(never_store)
    sessions: list[Session] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            session = _session(line, never_store)
            if session.id in seen:
                raise _LineError(f"session {session.id} is given twice")
        except _LineError as e:
            raise OlderFileError(f"{path}: line {number}: {e}") from None
        seen.add(session.id)
        sessions.append(session)
    return sessions


def _object(value: object, keys: tuple[str, ...], name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _LineError(f"{name} is not a JSON object")
    data = cast(dict[str, object], value)
    unknown = sorted(k for k in data if k not in keys)
    if unknown:
        raise _LineError(f"{name} has unknown keys: {', '.join(unknown)}")
    return data


def _session(line: str, never_store: tuple[re.Pattern[str], ...]) -> Session:
    try:
        value: object = json.loads(line)
    except ValueError:
        raise _LineError("not JSON") from None
    data = _object(value, SESSION_KEYS, "the line")
    sid = safe_name(data.get("session"))
    if sid is None:
        raise _LineError("session must be letters, digits, - and _")
    scope = data.get("scope")
    if not isinstance(scope, list) or not all(isinstance(s, str) for s in cast(list[object], scope)):
        raise _LineError("scope must be a list of scopes")
    scopes = tuple(dict.fromkeys(_scope(s, never_store) for s in cast(list[str], scope)))
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise _LineError("entries must be a list")
    found = [_entry(e, n) for n, e in enumerate(cast(list[object], entries), 1)]
    ids = [e.id for e in found]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise _LineError(f"entry ids given twice: {', '.join(repeated)}")
    return Session(sid, scopes, tuple(sorted(found, key=lambda e: e.at)))


def _scope(text: str, never_store: tuple[re.Pattern[str], ...]) -> str:
    scope = normalize(text)
    if not SCOPE_RE.fullmatch(scope) or scrub(scope, ()) != scope:
        raise _LineError(f"scope {scrub(scope, ())!r} is not {shapes(scope)}")
    if scope.startswith(DIR_PREFIX) and (withheld := scrub(scope, never_store)) != scope:
        raise _LineError(f"scope {withheld!r} holds never_store text")
    return scope


def _entry(value: object, n: int) -> OlderEntry:
    name = f"entry {n}"
    data = _object(value, ENTRY_KEYS, name)
    eid, at, role, text, tool = (data.get(k) for k in ENTRY_KEYS)
    if not isinstance(eid, str) or not eid:
        raise _LineError(f"{name}: id must be a non-empty string")
    if not isinstance(at, str) or not ZONED_RE.fullmatch(at):
        raise _LineError(f"{name}: at must be an ISO 8601 time with a timezone")
    try:
        when = parse_time(at)
    except (ValueError, OverflowError):
        raise _LineError(f"{name}: at must be an ISO 8601 time with a timezone") from None
    if not isinstance(role, str) or role not in ROLES:
        raise _LineError(f"{name}: role must be one of {', '.join(ROLES)}")
    if not isinstance(text, str):
        raise _LineError(f"{name}: text must be a string")
    if (role == "tool") != isinstance(tool, str) or tool == "":
        raise _LineError(f"{name}: tool names the tool of a tool entry, and only of one")
    return OlderEntry(eid, when, at, role, text, cast(str | None, tool))


def _item(entry: OlderEntry, skip: tuple[str, ...]) -> Item | None:
    """The entry as the draft call sees it; None for one it does not see."""
    text = strip_reminders(entry.text).strip()
    if not text or ID_RE.search(text):
        return None
    cited = ROLES[entry.role]
    if entry.tool is not None:
        if skipped_call({"name": entry.tool}, skip):
            return None
        text = cut(text, AGENT_RESULT_CHARS if entry.tool in AGENT_TOOLS else TOOL_RESULT_CHARS)
        cited = Cited(TOOL, (entry.tool,))
    return Item(entry.id, cited, text)


def spans(session: Session, skip: tuple[str, ...], max_chars: int) -> list[Span]:
    """The session cut into spans, each ending at the first entry boundary where its text reaches `max_chars`."""
    found: list[Span] = []
    current = Span([], [], set(), False)
    for entry in session.entries:
        if current.entries and current.chars >= max_chars:
            found.append(current)
            current = Span([], [], set(), False)
        current.entries.append({"uuid": entry.id, "timestamp": entry.stamp})
        current.known |= {int(i) for i in ID_RE.findall(entry.text)}
        item = _item(entry, skip)
        if item is not None:
            current.items.append(item)
            current.chars += len(render_item(item))
    if current.entries:
        found.append(current)
    return found
