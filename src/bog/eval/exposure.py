"""Which of bog's memories a recorded session had in context, at every
position of its transcript: the harness's exposure log.

Routes:
- transcript: a `bog:<id>` written in any entry, as the ledger reads it:
  injected blocks, MCP results, the recall agent's reports, peer messages,
  compaction summaries. Another system's ids (`#1412`, `id 1412`) are not
  bog's and never count here.
- own-save: a `bog:<id>` in the result of bog's own save tool, the session's
  save.
- prior: an entry of the optional prior-exposures file, which records what
  another memory system had shown the session. It is JSON Lines, one object
  a line: `session` (the Claude Code session id), `time` (ISO 8601 with a
  timezone) and `id` (that system's id for the memory, a string or a
  number). The id names the memories whose `source` holds it under the key
  the harness is given, as they were valid at that time; one that names
  none then is unresolved. The entry takes effect at the first transcript
  entry at or after its time.

A compact_boundary ends what came before it, except entries in its preserved
segment (its compactMetadata names the first and the last, and Claude Code
carries them over verbatim). What the compaction summary names by `bog:<id>`
is in context again from the summary on, as any entry is; a prior-exposures
file states what a compaction carried over by an entry at or after it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from bog.eval import replay as r
from bog.eval.store_adapter import Adapter, valid_at
from bog.ledger import ID_RE
from bog.transcripts import Entry, blocks, parse_time

ROUTE_TRANSCRIPT = "transcript"
ROUTE_OWN_SAVE = "own-save"
ROUTE_PRIOR = "prior"
SAVE_TOOL = "save"
SUBAGENT_TOOLS = ("Agent", "Task")
REASON_UNKNOWN = "no memory holds the id"
REASON_NOT_VALID = "no memory with the id was valid then"
REASON_AFTER = "after the session's last entry"


@dataclass
class Exposure:
    position: int  # of the entry that showed it
    memory_id: int
    route: str
    expires: int | None = None  # position of the compact_boundary that dropped it


@dataclass(frozen=True)
class Unresolved:
    time: str
    external_id: str
    reason: str


@dataclass(frozen=True)
class Prior:
    """One line of the prior-exposures file."""

    time: datetime
    external_id: str


def step_position(step: r.Step, hidden: r.Hidden) -> int:
    """Where exposure at a step is measured. A memory or subagent call's own
    result is what shows a memory, so through that result; any other call at
    the call itself, since it may have been written beside a search whose
    result came back before its own."""
    exposing = hidden.tool(step.tool_name) or step.tool_name in SUBAGENT_TOOLS
    return step.result_position if exposing and step.result_position is not None else step.position


@dataclass
class ExposureLog:
    session_id: str
    exposures: list[Exposure]  # by position
    unresolved: list[Unresolved]

    def _live(self, position: int) -> list[Exposure]:
        return [e for e in self.exposures if e.position <= position and (e.expires is None or position < e.expires)]

    def in_context(self, position: int, priors: bool = True) -> set[int]:
        """Every memory in context at the entry at position, its own included;
        without priors, only what bog ids show, as bog's ledger sees it."""
        return {e.memory_id for e in self._live(position) if priors or e.route != ROUTE_PRIOR}

    def seen(self, memory_id: int, position: int) -> Exposure | None:
        """The first exposure of the memory still in context at position."""
        return next((e for e in self._live(position) if e.memory_id == memory_id), None)

    def step_seen(self, memory_id: int, step: r.Step, hidden: r.Hidden) -> Exposure | None:
        return self.seen(memory_id, step_position(step, hidden))

    def saves_in_context(self, position: int) -> set[int]:
        """The session's own saves still in context at position."""
        return {e.memory_id for e in self._live(position) if e.route == ROUTE_OWN_SAVE}


def _texts(value: object) -> Iterable[str]:
    """Every string inside a JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:  # pyright: ignore[reportUnknownVariableType]
            yield from _texts(item)  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(value, dict):
        for item in value.values():  # pyright: ignore[reportUnknownVariableType]
            yield from _texts(item)  # pyright: ignore[reportUnknownArgumentType]


def _ids(text: str) -> list[int]:
    return [int(m) for m in ID_RE.findall(text.encode())]


def _save_results(session: r.Session, hidden: r.Hidden) -> set[tuple[int, str]]:
    """(position, tool_use_id) of every result of bog's own save tool."""
    found: set[tuple[int, str]] = set()
    for turn in session.turns:
        for step in turn.steps:
            saved = hidden.tool(step.tool_name) and step.tool_name.endswith("__" + SAVE_TOOL)
            if saved and step.result_position is not None:
                found.add((step.result_position, step.tool_use_id))
    return found


def _entry_exposures(session: r.Session, hidden: r.Hidden) -> list[Exposure]:
    saves = _save_results(session, hidden)
    found: list[Exposure] = []
    for i, e in enumerate(session.entries):
        seen: dict[int, str] = {}
        for b in blocks(e) if e.get("type") == "user" else ():
            if b.get("type") == "tool_result" and (i, r.text_of(b.get("tool_use_id"))) in saves:
                for memory_id in _ids(r.result_text(b)):
                    seen[memory_id] = ROUTE_OWN_SAVE
        for text in _texts(e):
            for memory_id in _ids(text):
                seen.setdefault(memory_id, ROUTE_TRANSCRIPT)
        found += [Exposure(i, memory_id, route) for memory_id, route in seen.items()]
    return found


def _times(entries: list[Entry]) -> list[tuple[datetime, int]]:
    out: list[tuple[datetime, int]] = []
    for i, e in enumerate(entries):
        stamp = r.text_of(e.get("timestamp"))
        if stamp:
            try:
                out.append((parse_time(stamp), i))
            except ValueError:
                continue
    return out


def _prior_exposures(
    session: r.Session, priors: list[Prior], adapter: Adapter, key: str
) -> tuple[list[Exposure], list[Unresolved]]:
    times = _times(session.entries)
    named = adapter.by_external_id(key)
    found: list[Exposure] = []
    unresolved: list[Unresolved] = []
    for prior in priors:
        stamp = prior.time.isoformat()
        position = next((i for when, i in times if when >= prior.time), None)
        memories = named.get(prior.external_id, [])
        valid = [m for m in memories if valid_at(m, prior.time)]
        if position is None:
            unresolved.append(Unresolved(stamp, prior.external_id, REASON_AFTER))
        elif not valid:
            unresolved.append(Unresolved(stamp, prior.external_id, REASON_NOT_VALID if memories else REASON_UNKNOWN))
        else:
            found += [Exposure(position, m.id, ROUTE_PRIOR) for m in valid]
    return found, unresolved


def _compactions(session: r.Session, exposures: list[Exposure]) -> None:
    """Expire what each compaction dropped, boundary by boundary."""
    uuids = {u: i for i, e in enumerate(session.entries) if (u := r.text_of(e.get("uuid")))}
    for segment in session.segments[1:]:
        boundary = segment.position
        preserved = r.obj(r.obj(r.obj(segment.boundary).get("compactMetadata")).get("preservedSegment"))
        head = uuids.get(r.text_of(preserved.get("headUuid")))
        tail = uuids.get(r.text_of(preserved.get("tailUuid")))
        for e in exposures:
            if e.position < boundary and e.expires is None:
                kept = head is not None and tail is not None and head <= e.position <= tail
                if not kept:
                    e.expires = boundary


def build(
    session: r.Session,
    hidden: r.Hidden = r.BOG_ONLY,
    priors: list[Prior] | None = None,
    adapter: Adapter | None = None,
    key: str | None = None,
) -> ExposureLog:
    """The session's exposure log; prior exposures need the adapter and the
    source key their ids are held under."""
    exposures = _entry_exposures(session, hidden)
    unresolved: list[Unresolved] = []
    if priors:
        if adapter is None or key is None:
            raise ValueError("prior exposures need the store and the source key their ids are held under")
        more, unresolved = _prior_exposures(session, priors, adapter, key)
        exposures += more
    exposures.sort(key=lambda e: e.position)
    _compactions(session, exposures)
    return ExposureLog(session.session_id, exposures, unresolved)


def load_priors(path: Path) -> dict[str, list[Prior]]:
    """The prior-exposures file by session; a bad line is refused by number."""
    found: dict[str, list[Prior]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                found_session, prior = _prior(line)
            except ValueError as e:
                raise ValueError(f"{path}, line {number}: {e}") from None
            found[found_session].append(prior)
    return dict(found)


def _prior(line: str) -> tuple[str, Prior]:
    value: object = json.loads(line)
    record = r.obj(value)
    if not record:
        raise ValueError("not a JSON object")
    session, stamp, external = record.get("session"), record.get("time"), record.get("id")
    if not isinstance(session, str) or not session:
        raise ValueError("session must be a non-empty string")
    if not isinstance(stamp, str):
        raise ValueError("time must be an ISO 8601 string")
    at = datetime.fromisoformat(stamp)
    if at.tzinfo is None:
        raise ValueError(f"time has no timezone: {stamp}")
    if isinstance(external, bool) or not isinstance(external, (str, int)) or external == "":
        raise ValueError("id must be a string or a number")
    return session, Prior(at, str(external))
