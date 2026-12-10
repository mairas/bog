"""The extractor: a transcript span turned into lesson memories.

A span is a session's entries after the last one extracted (the watermark)
up to the last complete turn: the whole tail when the caller knows the
last turn ended or the session has been quiet, else the entries before
the latest prompt. A span also ends at the first turn boundary where its
text reaches `extract.span_chars`, so a long backlog is extracted span by
span and an abort costs one span's calls. Entries a rewind abandoned are
not read. The span is
condensed into entries the model can cite by uuid, leaving out what memory
systems wrote into the session and nothing a person did not see:

- attachments, which hold every hook's injected context, and the system
  reminders Claude Code and hooks add to prompts and tool results;
- meta entries, compaction summaries, and copies of a compaction's
  preserved entries;
- the calls and results of bog's own tools (its MCP tools, a Bash command
  running `bog`, its plugin agents) and of the tools matching
  `extract.skip_tools`;
- any prompt, reply or result carrying a `bog:<id>`.

The memories the span names by `bog:<id>`, explicit saves among them, are
listed for the model as already held, so they are not drafted again. Agent
results are kept, cut short; subagent transcripts are not read.

The draft calls read no store, so a history run (bog.history) makes them
for several spans at once and reconciles the spans one at a time.
The draft call returns lessons, each citing the entries it rests on; a
lesson citing none, or an entry outside the span, is dropped. Provenance
comes from the cited entries (bog.provenance). For each lesson the store is
searched as of the span's end, and a reconcile call, given the hits and the
lessons already planned for the span, says whether it is new, a duplicate,
supersedes or contradicts them. The reply may name only those candidates. A
duplicate of a planned lesson is dropped; a lesson superseding one replaces
it in the plan and takes over its target. Extraction supersedes only an extracted memory
created before the lesson; against any other memory it would replace, it
records `contradicts` and leaves that memory current.

Every model call is made before anything is written, so a failure that
stops the run (claude.Abort) writes nothing and leaves the watermark; a
timeout does the same once, and every later timeout of a span with the
same end counts as a failed attempt instead, as the sweep's does. A
reply that cannot be parsed counts a failed attempt (an off-shape lesson
in a draft reply is dropped, not the reply); the fifth parks the session
until its transcript gains an entry, with a failure the user sees. Each memory
records its span (`source.session` and `source.span_end`), so a rerun
after a crash between the writes and the watermark finds the span done and
writes nothing new; an entry extracted under any session counts as done.

While a rebuild of the extracted layer is in progress, the extractor
extracts nothing: it checks under the session's claim before each span, and
a span that finds a rebuild marked or its generation changed when it comes
to write writes nothing. That last check and the write hold the rebuild
lock shared, and a rebuild starts under it exclusively, so a span written
under the generation before is written before the mark, and the rebuild's
listing finds it.

`bog extract`, live capture and the sweep run a session's spans one after
another (`extract_all`); live capture and the sweep record a failed span
for the user until the session's next success, and an abort against the
session, pausing background work.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypeVar, cast

from bog import claude, failures, state
from bog.config import Config
from bog.context import ProjectScopes
from bog.mask import scrub
from bog.prompts import REGISTRY_FILE, Prompt, bundled
from bog.provenance import SESSION, TOOL, USER, Cited, Provenance, derive, narrow
from bog.scopes import DIR_PREFIX, REPO_PREFIX, SCOPE_RE, fold, normalize
from bog.store.files import KINDS, Memory
from bog.store.store import STATE_DIR, Draft, Store, StoreError
from bog.transcripts import (
    AGENT_TOOLS,
    CHARS_PER_TOKEN,
    CHUNK_TOKEN_BUDGET,
    Entry,
    active,
    blocks,
    chunk,
    is_boundary,
    one_line,
    parse_time,
    preserved,
    prompt_text,
    read_entries,
    result_text,
    skipped_call,
    strip_reminders,
    tool_line,
    touched_dirs,
)

JOB = "extract"
DRAFT_PROMPT, RECONCILE_PROMPT = "extract-draft", "extract-reconcile"
EXTRACTED, NOTHING, NO_SPAN, NOT_DUE, CLAIMED, PARKED, FAILED, REBUILDING = (
    "extracted",
    "nothing",
    "no-span",
    "not-due",
    "claimed",
    "parked",
    "failed",
    "rebuilding",
)
NEW, DUPLICATE, SUPERSEDES, CONTRADICTS = "new", "duplicate", "supersedes", "contradicts"
VERDICTS = (NEW, DUPLICATE, SUPERSEDES, CONTRADICTS)
LESSON_KINDS = ("learning", "decision", "preference")
# Tool output can be long; a lesson rests on its gist. Starting values for the pilot to tune.
TOOL_RESULT_CHARS = 2_000
AGENT_RESULT_CHARS = 4_000
# Hits the reconcile call sees per lesson.
CANDIDATES = 8
# Memories the span names that the draft call is shown.
KNOWN_LIMIT = 50
MAX_ATTEMPTS = 5
# As the sweep's: a span that times out again on the same end counts a failed
# attempt rather than stopping background work at every run.
TIMEOUTS_BEFORE_FAILED = 2
# A span chunk is up to 100k tokens; drafting over one can take minutes.
MODEL_TIMEOUT_S = 600
TITLE_CHARS = 120
SUMMARY_CHARS = 300
ID_RE = re.compile(r"bog:(\d{1,18})(?!\d)")
# How the reconcile call names a lesson planned for the span: no store id looks like it.
PLANNED_PREFIX = "planned:"
# The message's own tags, as they could appear inside transcript text.
WRAPPER_TAG_RE = re.compile(r"<(/?(?:entry|span|session|already-in-bog|draft|candidates)\b)", re.I)
MESSAGE_TYPES = ("user", "assistant")
EXTRACTED_LAYER = "extracted"

Clock = Callable[[], datetime]
T = TypeVar("T")


@dataclass(frozen=True)
class Item:
    """One span entry as the model sees it."""

    uuid: str
    cited: Cited
    text: str


@dataclass
class Span:
    entries: list[Entry]  # the span's message entries, in order
    items: list[Item]
    known: set[int]  # ids the span names
    compacted: bool
    chars: int = 0  # the items as the model sees them
    # The repo and dir scopes of the directories its tool calls worked in, once resolved (`touch`).
    touched: tuple[str, ...] = ()
    # The active entries of the whole transcript as read, where `touch` finds a call or result
    # the span holds only one of.
    transcript: list[Entry] = field(default_factory=list[Entry])

    @property
    def end(self) -> str:
        return cast(str, self.entries[-1]["uuid"])

    @property
    def end_at(self) -> datetime:
        return parse_time(cast(str, self.entries[-1]["timestamp"]))

    @property
    def first_at(self) -> datetime:
        return parse_time(cast(str, self.entries[0]["timestamp"]))


@dataclass(frozen=True)
class Lesson:
    kind: str
    title: str
    summary: str
    body: str
    scope: tuple[str, ...]
    tags: tuple[str, ...]
    cites: tuple[str, ...]


@dataclass(frozen=True)
class Verdict:
    name: str
    ids: tuple[int, ...]
    planned: tuple[int, ...] = ()  # lessons planned for the span, by their number


@dataclass(frozen=True)
class Plan:
    """How a lesson is written: the memory it supersedes, those it
    contradicts, and the lessons planned for the span that it replaces."""

    target: int | None = None
    contradicts: tuple[int, ...] = ()
    replaces: tuple[int, ...] = ()


@dataclass
class Outcome:
    status: str
    detail: str = ""
    written: list[Memory] = field(default_factory=list[Memory])
    duplicates: int = 0  # lessons the store or a fuller lesson of the span already holds
    dropped: int = 0  # lessons off-shape, citing nothing, or citing what the span does not hold
    made: list[claude.Call] = field(default_factory=list[claude.Call])  # the span's model calls

    @property
    def calls(self) -> int:
        return len(self.made)


# --- reading the span ---------------------------------------------------------


def _ids(text: str) -> set[int]:
    return {int(found) for found in ID_RE.findall(text)}


def _tool_names(entries: list[Entry], skip: tuple[str, ...]) -> tuple[dict[str, str], set[str]]:
    """Each tool call's name by its id, and the ids of the calls never read."""
    names: dict[str, str] = {}
    skipped: set[str] = set()
    for e in entries:
        for b in blocks(e) if e.get("type") == "assistant" else ():
            tid, name = b.get("id"), b.get("name")
            if b.get("type") == "tool_use" and isinstance(tid, str) and isinstance(name, str):
                names[tid] = name
                if skipped_call(b, skip):
                    skipped.add(tid)
    return names, skipped


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _item(entry: Entry, names: dict[str, str], skipped: set[str]) -> Item | None:
    """The entry as the model sees it; None for one it does not see."""
    uuid = entry.get("uuid")
    if not isinstance(uuid, str):
        return None
    if entry.get("type") == "assistant":
        lines: list[str] = []
        for b in blocks(entry):
            text = b.get("text")
            if b.get("type") == "text" and isinstance(text, str) and text.strip() and not _ids(text):
                lines.append(text.strip())
            elif b.get("type") == "tool_use" and b.get("id") not in skipped:
                lines.append(tool_line(b))
        return Item(uuid, Cited(SESSION), "\n".join(lines)) if lines else None
    if entry.get("isMeta") or entry.get("isCompactSummary"):
        return None
    prompt = prompt_text(entry)
    if prompt is not None:
        text = strip_reminders(prompt).strip()
        return Item(uuid, Cited(USER), text) if text and not _ids(text) else None
    tools: list[str] = []
    parts: list[str] = []
    for b in blocks(entry):
        if b.get("type") != "tool_result":
            continue
        tid = str(b.get("tool_use_id"))
        name = names.get(tid, "tool")
        text = strip_reminders(result_text(b)).strip()
        if tid in skipped or not text or _ids(text):
            continue
        tools.append(name)
        parts.append(cut(text, AGENT_RESULT_CHARS if name in AGENT_TOOLS else TOOL_RESULT_CHARS))
    return Item(uuid, Cited(TOOL, tuple(tools)), "\n".join(parts)) if parts else None


def read_span(
    entries: list[Entry],
    after: str | None,
    now: datetime,
    quiet: timedelta,
    skip: tuple[str, ...],
    complete: bool,
    max_chars: int,
) -> Span:
    """The entries after `after` up to the last complete turn, or up to the
    first turn boundary where the rendered span reaches `max_chars`: a turn
    is never split between spans. Claude Code sometimes writes an entry twice
    with one uuid; `after` is found at its last position and later copies are
    dropped before the span is cut, so a span never ends between an entry's
    copies and a span ending at such an entry is not read again."""
    position = {id(e): i for i, e in enumerate(entries)}
    start = max((i for i, e in enumerate(entries) if after is not None and e.get("uuid") == after), default=-1)
    seen: set[str] = set()
    current: list[Entry] = []
    live = list(active(entries))
    for e in live:
        uuid = e.get("uuid")
        if position[id(e)] <= start or uuid in seen:
            continue
        if isinstance(uuid, str):
            seen.add(uuid)
        current.append(e)
    messages = [
        e
        for e in current
        if e.get("type") in MESSAGE_TYPES and isinstance(e.get("uuid"), str) and isinstance(e.get("timestamp"), str)
    ]
    if messages and not complete and now - parse_time(cast(str, messages[-1]["timestamp"])) < quiet:
        last_prompt = max((i for i, e in enumerate(messages) if prompt_text(e) is not None), default=0)
        messages = messages[:last_prompt]
    if not messages:
        return Span([], [], set(), False)
    end = position[id(messages[-1])]
    names, skipped = _tool_names(entries, skip)
    copies: set[str] = set()
    items: list[Item] = []
    known: set[int] = set()
    compacted = False
    chars = 0
    for e in (e for e in current if position[id(e)] <= end):
        if chars >= max_chars and prompt_text(e) is not None:
            end = position[id(e)] - 1
            break
        if is_boundary(e):
            copies |= preserved(e)
            compacted = True
            continue
        if e.get("uuid") in copies:
            continue
        known |= _ids(str(e))
        item = _item(e, names, skipped)
        if item is not None:
            items.append(item)
            chars += len(render_item(item))
    kept = [m for m in messages if position[id(m)] <= end]
    return Span(kept, items, known, compacted, chars, transcript=live) if kept else Span([], [], set(), False)


def touch(span: Span, projects: ProjectScopes, skip: tuple[str, ...]) -> None:
    """Resolve the scopes of the directories the span's tool calls worked in.
    Git runs here, so a caller drafting spans at once does it before."""
    span.touched = projects.union(touched_dirs(span.entries, skip, span.transcript or None))


def finished_span(entries: list[Entry], after: str | None, now: datetime, settings: Config) -> Span:
    """The span after `after` of a session whose last turn has ended."""
    rules = settings.extract
    quiet = timedelta(minutes=rules.quiet_minutes)
    return read_span(entries, after, now, quiet, rules.skip_tools, True, rules.span_chars)


def spans(entries: list[Entry], after: str | None, now: datetime, settings: Config) -> list[Span]:
    """The spans a finished session holds after `after`, each read from the
    end of the one before, until none is left or a span's end does not advance."""
    found: list[Span] = []
    while (span := finished_span(entries, after, now, settings)).entries:
        if span.end == after:
            break
        found.append(span)
        after = span.end
    return found


# --- the draft call -----------------------------------------------------------


def neutralize(text: str) -> str:
    """Keep text from opening or closing the message's sections."""
    return WRAPPER_TAG_RE.sub(r"&lt;\1", text)


def render_item(item: Item, limit: int | None = None) -> str:
    """The item as an <entry>; with a limit, its text is cut so the entry and
    the newline a chunk puts after it fit within the limit."""
    source = item.cited.role if item.cited.role != SESSION else "assistant"
    tools = f' tool="{", ".join(item.cited.tools)}"' if item.cited.tools else ""
    head, tail = f'<entry uuid="{item.uuid}" from="{source}"{tools}>\n', "\n</entry>"
    text = neutralize(item.text)
    if limit is not None:
        text = cut(text, max(limit - len(head) - len(tail) - len("…\n"), 0))
    return head + text + tail


def _turns(items: list[Item]) -> list[list[Item]]:
    """The items grouped into turns, each opening at a prompt."""
    turns: list[list[Item]] = []
    for item in items:
        if item.cited.role == USER or not turns:
            turns.append([])
        turns[-1].append(item)
    return turns


def _pieces(items: list[Item], limit: int) -> list[str]:
    """What chunking packs: each turn whole when it fits a chunk, else its
    entries one by one, so a chunk never splits an entry from its uuid; an
    entry over a chunk on its own is cut."""
    pieces: list[str] = []
    for turn in _turns(items):
        whole = "\n".join(render_item(item) for item in turn)
        pieces += [whole] if len(whole) < limit else [render_item(item, limit) for item in turn]
    return pieces


def known_lines(store: Store, span: Span) -> str:
    """The memories the span names, as the draft call is shown them."""
    lines: list[str] = []
    for memory_id in sorted(span.known)[-KNOWN_LIMIT:]:
        memory = store.get(memory_id)
        if memory is not None:
            title, summary = one_line(memory.title, TITLE_CHARS), one_line(memory.summary, SUMMARY_CHARS)
            lines.append(neutralize(f"bog:{memory.id} {memory.kind}: {title} - {summary}"))
    return "\n".join(lines)


def elsewhere(scope: Sequence[str], touched: Sequence[str]) -> list[str]:
    """The touched scopes that are not the session's own."""
    own = {fold(s) for s in scope}
    return [s for s in touched if fold(s) not in own]


def draft_message(
    scope: tuple[str, ...], touched: tuple[str, ...], known: str, text: str, part: int, parts: int
) -> str:
    return (
        f"<session>\nThe session's project: {', '.join(scope) or 'none'}\n"
        f"Repositories the span worked in: {', '.join(elsewhere(scope, touched)) or 'none'}\n</session>\n\n"
        f"<already-in-bog>\n{known}\n</already-in-bog>\n\n"
        f'<span part="{part} of {parts}">\n{text}</span>\n'
    )


class _OffShape(ValueError):
    """A lesson the reply holds in a shape it cannot be written in."""


def _strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[object], value)):
        raise _OffShape
    return tuple(v.strip() for v in cast(list[str], value) if v.strip())


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise _OffShape
    return value.strip()


def _lesson(raw: object) -> Lesson:
    if not isinstance(raw, dict):
        raise _OffShape
    data = cast(dict[str, object], raw)
    kind, title = data.get("kind"), _text(data.get("title"))
    if kind not in LESSON_KINDS or not title:
        raise _OffShape
    return Lesson(
        kind=cast(str, kind),
        title=title,
        summary=_text(data.get("summary", "")),
        body=_text(data.get("body", "")),
        scope=_strings(data.get("scope", [])),
        tags=_strings(data.get("tags", [])),
        cites=_strings(data.get("cites", [])),
    )


def parse_lessons(reply: str) -> tuple[list[Lesson], int]:
    """The reply's lessons, and how many were dropped as off-shape: one
    malformed lesson does not cost the others."""
    value = claude.reply_object(reply).get("lessons")
    if not isinstance(value, list):
        raise claude.Invalid("no lessons list")
    lessons: list[Lesson] = []
    for raw in cast(list[object], value):
        try:
            lessons.append(_lesson(raw))
        except _OffShape:
            continue
    return lessons, len(cast(list[object], value)) - len(lessons)


# --- the reconcile call -------------------------------------------------------


def parse_verdict(reply: str) -> Verdict:
    data = claude.reply_object(reply)
    name, ids = data.get("verdict"), data.get("ids", [])
    if name not in VERDICTS:
        raise claude.Invalid(f"the verdict is not one of {', '.join(VERDICTS)}")
    if not isinstance(ids, list):
        raise claude.Invalid("no ids list")
    found: list[int] = []
    planned: list[int] = []
    for item in cast(list[object], ids):
        text = str(item) if isinstance(item, int | str) and not isinstance(item, bool) else ""
        digits = text.removeprefix(PLANNED_PREFIX) if text.startswith(PLANNED_PREFIX) else text.removeprefix("bog:")
        if not digits.isascii() or not digits.isdigit() or len(digits) > len("9" * 18):
            raise claude.Invalid(f"not a memory id: {item!r}")
        (planned if text.startswith(PLANNED_PREFIX) else found).append(int(digits))
    # A repeated id names one candidate once: `planned:1` and `planned:01` are one lesson.
    return Verdict(cast(str, name), tuple(dict.fromkeys(found)), tuple(dict.fromkeys(planned)))


def _line(name: str, kind: str, title: str, summary: str) -> str:
    return f"{name} {kind}: {one_line(title, TITLE_CHARS)} - {one_line(summary, SUMMARY_CHARS)}"


def reconcile_message(lesson: Lesson, candidates: list[Memory], planned: dict[int, Draft]) -> str:
    draft = "\n".join(
        [f"kind: {lesson.kind}", f"title: {lesson.title}", f"summary: {lesson.summary}", "body:", lesson.body]
    )
    lines = "\n".join(
        [_line(f"bog:{m.id}", m.kind, m.title, m.summary) for m in candidates]
        + [_line(f"{PLANNED_PREFIX}{n}", d.kind, d.title, d.summary) for n, d in planned.items()]
    )
    return f"<draft>\n{neutralize(draft)}\n</draft>\n\n<candidates>\n{neutralize(lines)}\n</candidates>\n"


def _plan(
    verdict: Verdict,
    candidates: list[Memory],
    planned: dict[int, Plan],
    created: datetime,
    kept: frozenset[int] = frozenset(),
) -> Plan | None:
    """What the reconcile rules make of the verdict; None for a duplicate.
    A lesson replacing planned ones takes over their targets and contradictions;
    one that would replace a planned lesson in `kept` is written beside it."""
    by_id = {m.id: m for m in candidates}
    named = verdict.ids or verdict.planned
    if verdict.name == NEW or not named or any(i not in by_id for i in verdict.ids):
        return Plan()
    if any(n not in planned for n in verdict.planned):
        return Plan()
    if verdict.name == DUPLICATE:
        return None
    if verdict.name == CONTRADICTS:
        # A planned lesson has no id yet to record against.
        return Plan(contradicts=verdict.ids)
    verdict = replace(verdict, planned=tuple(n for n in verdict.planned if n not in kept))
    if not verdict.ids and not verdict.planned:
        return Plan()
    replaced = [planned[n] for n in verdict.planned]
    others = [i for i in verdict.ids if by_id[i].layer != EXTRACTED_LAYER]
    older = [i for i in verdict.ids if by_id[i].layer == EXTRACTED_LAYER and by_id[i].created < created]
    targets = list(dict.fromkeys(older + [p.target for p in replaced if p.target is not None]))
    contradicts = others + targets[1:] + [i for p in replaced for i in p.contradicts]
    return Plan(targets[0] if targets else None, tuple(dict.fromkeys(contradicts)), verdict.planned)


# --- the run ------------------------------------------------------------------


def _scope(
    lesson: Lesson,
    provenance: Provenance,
    session_scope: tuple[str, ...],
    touched: tuple[str, ...],
    never_store: tuple[re.Pattern[str], ...],
) -> tuple[str, ...]:
    """The lesson's scopes that fit a shape; when none does, the session's,
    or for a session without one, those its span worked in. A repo or dir
    scope must be the session's own or one the span's tool calls worked in:
    the draft is told only those, and anything else came from the
    transcript's text, while working somewhere is what the session did."""
    own = {fold(s): s for s in (*session_scope, *touched)}
    proposed: list[str] = []
    for s in (normalize(s) for s in lesson.scope):
        if not SCOPE_RE.fullmatch(s) or scrub(s, never_store) != s:
            continue
        if s.startswith((REPO_PREFIX, DIR_PREFIX)):
            if fold(s) not in own:
                continue
            s = own[fold(s)]
        if s not in proposed:
            proposed.append(s)
    return narrow(tuple(proposed), provenance, session_scope, touched) or session_scope or touched


def _draft(
    lesson: Lesson,
    provenance: Provenance,
    scope: tuple[str, ...],
    span: Span,
    session: str,
    generation: int,
    prompt: Prompt,
    never_store: tuple[re.Pattern[str], ...],
) -> Draft:
    # Masked before the lines are cut, so a cut cannot leave half a credential.
    title, summary = scrub(lesson.title, never_store), scrub(lesson.summary or lesson.title, never_store)
    source: dict[str, str | tuple[str, ...]] = {
        "type": EXTRACTED_LAYER,
        "session": session,
        "span_end": span.end,
        "generation": str(generation),
        "provenance": provenance.kind,
        "cites": lesson.cites,
        "prompt": prompt.version,
    }
    if provenance.kind == TOOL:
        source["tools"] = provenance.tools
    return Draft(
        kind=lesson.kind,
        title=one_line(title, TITLE_CHARS),
        summary=one_line(summary, SUMMARY_CHARS),
        body=lesson.body,
        scope=scope,
        tags=lesson.tags,
        created=span.end_at,
        source=source,
    )


def extracted_spans(store: Store) -> set[tuple[str | None, str]]:
    """The session and last entry of every span the store holds extracted memories from."""
    spans: set[tuple[str | None, str]] = set()
    for kind in KINDS:
        for memory in store.history(kind):
            session, end = memory.source.get("session"), memory.source.get("span_end")
            if memory.layer == EXTRACTED_LAYER and isinstance(end, str):
                spans.add((session if isinstance(session, str) else None, end))
    return spans


def extracted_ends(store: Store) -> set[str]:
    """The last entry of every span the store holds extracted memories from, under any session."""
    return {end for _, end in extracted_spans(store)}


def done_through(span: Span, ends: set[str]) -> str | None:
    return next((cast(str, e["uuid"]) for e in reversed(span.entries) if e["uuid"] in ends), None)


def _last_entry(entries: list[Entry]) -> str | None:
    return next((cast(str, e["uuid"]) for e in reversed(entries) if isinstance(e.get("uuid"), str)), None)


def _fail(
    store: Store, session: str, span_state: state.SpanState, span: Span, last: str | None, detail: str, now: datetime
) -> str:
    """Count a failed attempt at the span; the last parks the session until its
    transcript's last entry is another than `last`. Not until the span's end
    moves: a span capped at `span_chars` ends at the same turn however much
    the session grows."""
    detail = scrub(detail, store.never_store)
    span_state.attempts += 1
    span_state.failed_through, span_state.error = span.end, detail
    if span_state.attempts >= MAX_ATTEMPTS:
        span_state.parked, span_state.parked_at = True, last
        failures.record(store.root, JOB, session, f"parked after {span_state.attempts} attempts: {detail}", now)
    state.save_span(store.root, session, span_state)
    return detail


def extract(
    store: Store,
    path: Path,
    scope: tuple[str, ...],
    settings: Config,
    clock: Clock,
    *,
    complete: bool = False,
    force: bool = False,
) -> Outcome:
    """Extract the session's next span. `scope` is the session's repo and dir
    scopes; `complete` says its last turn has ended; `force` extracts a span
    the span rules do not yet call due."""
    session = path.stem
    if state.safe_name(session) is None:
        return Outcome(FAILED, "the transcript's name is not a session id")
    with state.claim(store.root, session) as held:
        if not held:
            return Outcome(CLAIMED)
        # Only the rebuild writes its generation.
        if state.rebuilding(store.root) is not None:
            return Outcome(REBUILDING)
        return _extract(store, path, session, scope, settings, clock, complete, force)


def _extract(
    store: Store,
    path: Path,
    session: str,
    scope: tuple[str, ...],
    settings: Config,
    clock: Clock,
    complete: bool,
    force: bool,
) -> Outcome:
    root, rules, now = store.root, settings.extract, clock()
    generation = state.generation(root)
    try:
        entries = read_entries(path)
    except OSError as e:
        return Outcome(FAILED, f"cannot read the transcript: {e}")
    span_state = state.load_span(root, session)
    quiet = timedelta(minutes=rules.quiet_minutes)
    span = read_span(entries, span_state.through, now, quiet, rules.skip_tools, complete, rules.span_chars)
    if span.entries and (done := done_through(span, extracted_ends(store))) is not None:
        span_state = state.SpanState(through=done)
        state.save_span(root, session, span_state)
        span = read_span(entries, done, now, quiet, rules.skip_tools, complete, rules.span_chars)
    if not span.entries:
        return Outcome(NO_SPAN)
    last = _last_entry(entries)
    if span_state.parked:
        if span_state.parked_at == last:
            return Outcome(PARKED, span_state.error or "")
        span_state = state.SpanState(through=span_state.through)
    due = state.span_due(
        compacted=span.compacted,
        chars=span.chars,
        first=span.first_at,
        last=span.end_at,
        now=now,
        quiet=quiet,
        max_chars=rules.span_chars,
        max_age=timedelta(minutes=rules.span_minutes),
    )
    if due is None and not force:
        return Outcome(NOT_DUE)
    touch(span, ProjectScopes(settings), rules.skip_tools)
    prompt = draft_prompt(store)
    known = known_lines(store, span)
    return settle(
        store,
        session,
        span,
        last,
        span_state,
        scope,
        settings,
        clock,
        lambda: draft(span, scope, known, prompt, settings),
        generation,
    )


def extract_all(
    store: Store,
    path: Path,
    scope: tuple[str, ...],
    settings: Config,
    clock: Clock,
    *,
    complete: bool = False,
    force: bool = False,
) -> Iterator[Outcome]:
    """Extract the session's spans one after another, each outcome as it
    comes: each span that succeeds moves the watermark, so the next is read
    after it. It ends at an outcome other than extracted or nothing, at a
    watermark that does not move, or when no span is left after one."""
    through = state.load_span(store.root, path.stem).through
    handled = False
    while True:
        out = extract(store, path, scope, settings, clock, complete=complete, force=force)
        if handled and out.status == NO_SPAN:
            return
        yield out
        if out.status not in (EXTRACTED, NOTHING):
            return
        moved = state.load_span(store.root, path.stem).through
        if moved == through:
            return
        handled, through = True, moved


def record_failure(store: Store, session: str, out: Outcome, now: datetime) -> None:
    """Record a failed span for the user to see, unless parking the session
    already did; the session's next success ends it."""
    if out.status == FAILED and not state.load_span(store.root, session).parked:
        failures.record(store.root, JOB, session, out.detail, now, store.never_store)


def stopped(store: Store, session: str, error: claude.Abort, now: datetime) -> str:
    """Record an abort against the session and pause background work; the detail recorded."""
    detail = scrub(f"{error.status}: {error.detail}", store.never_store)
    failures.record(store.root, JOB, session, detail, now)
    failures.pause(store.root, now, error.detail)
    return detail


def settle(
    store: Store,
    session: str,
    span: Span,
    last: str | None,
    span_state: state.SpanState,
    scope: tuple[str, ...],
    settings: Config,
    clock: Clock,
    drafts: Callable[[], Drafts],
    generation: int | None = None,
) -> Outcome:
    """Reconcile and write a transcript span whose draft calls `drafts`
    makes or has made, then move the session's watermark past it. A failed
    call counts an attempt; a timeout, the first time, and every other
    abort are raised with nothing written. `last` is the transcript's last
    entry, which a parked session waits for to change. Given the generation
    the span started at, a span that finds a rebuild marked or the
    generation changed when it comes to write writes nothing and leaves the
    watermark; the check and the write hold the rebuild lock, so a rebuild
    starts before the check or after the write."""
    root = store.root
    out = Outcome(NOTHING)
    try:
        planned = reconciled(store, span, session, scope, settings, drafts, out, generation=generation)
    except Failed as e:
        out.made = e.made + out.made
        out.status, out.detail = FAILED, _fail(store, session, span_state, span, last, e.detail, clock())
        return out
    except claude.Abort as e:
        if e.status != claude.TIMEOUT:
            raise
        if span_state.failed_through != span.end:
            span_state.timeouts = 0
        span_state.timeouts += 1
        span_state.failed_through = span.end
        if span_state.timeouts < TIMEOUTS_BEFORE_FAILED:
            state.save_span(root, session, span_state)
            raise
        detail = f"{e.status}: {e.detail}"
        out.status, out.detail = FAILED, _fail(store, session, span_state, span, last, detail, clock())
        return out
    if generation is None:
        write(store, f"{session}:{span.end}", planned, out, clock)
    else:
        with state.rebuild_lock(root, exclusive=False):
            if state.rebuilding(root) is not None or state.generation(root) != generation:
                return Outcome(REBUILDING, made=out.made)
            write(store, f"{session}:{span.end}", planned, out, clock)
    state.save_span(root, session, state.SpanState(through=span.end))
    failures.succeed(root, JOB, session)
    return out


def write(store: Store, unit: str, planned: list[tuple[Draft, Plan]], out: Outcome, clock: Clock) -> None:
    """Write the span's planned lessons. A refused lesson is recorded as the
    span's failure, which no later success of the session clears: it stays
    until the user clears it. The span's other lessons still land."""
    for draft_, plan in planned:
        try:
            out.written.append(_write(store, draft_, plan, clock()))
        except StoreError as e:
            out.detail = scrub(f"a lesson was refused: {e}", store.never_store)
            failures.record(store.root, JOB, unit, out.detail, clock())
    if out.written or out.duplicates:
        out.status = EXTRACTED


class Failed(Exception):
    """A model call that failed for this span alone: an attempt counts against it."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail
        self.made: list[claude.Call] = []  # the draft calls made before it, which the span's outcome counts


@dataclass
class Drafts:
    """What a span's draft calls returned: its lessons, how many were dropped as off-shape, and the calls."""

    lessons: list[Lesson] = field(default_factory=list[Lesson])
    dropped: int = 0
    made: list[claude.Call] = field(default_factory=list[claude.Call])


def reconciled(
    store: Store,
    span: Span,
    session: str,
    scope: tuple[str, ...],
    settings: Config,
    drafts: Callable[[], Drafts],
    out: Outcome,
    hide: Collection[int] = (),
    generation: int | None = None,
) -> list[tuple[Draft, Plan]]:
    """The span's lessons, drafted by `drafts` unless the span has no items,
    then reconciled against the store but the memories in `hide`."""
    if not span.items:
        return []
    found = drafts()
    out.made += found.made
    out.dropped += found.dropped
    return reconcile(store, span, session, scope, settings, found.lessons, out, hide, generation)


def _ask(system: str, message: str, parse: Callable[[str], T], settings: Config, made: list[claude.Call]) -> T:
    answer = claude.ask(system, message, parse, settings.models.extract, MODEL_TIMEOUT_S)
    made += answer.calls
    if answer.status != claude.OK or answer.value is None:
        raise Failed(answer.detail)
    return answer.value


def draft_prompt(store: Store) -> Prompt:
    return bundled(DRAFT_PROMPT, store.root / STATE_DIR / REGISTRY_FILE)


def draft(span: Span, scope: tuple[str, ...], known: str, prompt: Prompt, settings: Config) -> Drafts:
    """The span's draft calls. They read no store, so drafts of several
    spans can run at once while reconciles run one at a time."""
    chunks = chunk(_pieces(span.items, int(CHUNK_TOKEN_BUDGET * CHARS_PER_TOKEN)), CHUNK_TOKEN_BUDGET)
    found = Drafts()
    try:
        for part, text in enumerate(chunks, 1):
            message = draft_message(scope, span.touched, known, text, part, len(chunks))
            lessons, off_shape = _ask(prompt.text, message, parse_lessons, settings, found.made)
            found.lessons += lessons
            found.dropped += off_shape
    except Failed as e:
        e.made = found.made
        raise
    return found


def reconcile(
    store: Store,
    span: Span,
    session: str,
    scope: tuple[str, ...],
    settings: Config,
    lessons: list[Lesson],
    out: Outcome,
    hide: Collection[int] = (),
    generation: int | None = None,
) -> list[tuple[Draft, Plan]]:
    """One reconcile call per lesson, each against the store as of the span's
    end, but the memories in `hide`, and the lessons already planned for the
    span, before anything is written. Each lesson is stamped with
    `generation`, the one its span started at; unset, the current one."""
    registry = store.root / STATE_DIR / REGISTRY_FILE
    prompt, reconciler = bundled(DRAFT_PROMPT, registry), bundled(RECONCILE_PROMPT, registry)
    cited = {item.uuid: item.cited for item in span.items}
    generation = state.generation(store.root) if generation is None else generation
    # Numbered by the lesson's place in the draft, so a number names one lesson for good.
    planned: dict[int, tuple[Draft, Plan]] = {}
    for number, lesson in enumerate(lessons, 1):
        provenance = derive([cited[u] for u in lesson.cites]) if all(u in cited for u in lesson.cites) else None
        if provenance is None:
            out.dropped += 1
            continue
        lesson_scope = _scope(lesson, provenance, scope, span.touched, store.never_store)
        drafted = _draft(lesson, provenance, lesson_scope, span, session, generation, prompt, store.never_store)
        query = " ".join([lesson.title, lesson.summary, *lesson.tags])
        candidates = [hit.memory for hit in store.search(query, at=span.end_at, limit=CANDIDATES, hide=hide)]
        plan: Plan | None = Plan()
        if candidates or planned:
            message = reconcile_message(lesson, candidates, {n: d for n, (d, _) in planned.items()})
            verdict = _ask(reconciler.text, message, parse_verdict, settings, out.made)
            # A replaced planned lesson is never written, so no supersession shows it:
            # a lesson on tool output must not drop one resting on the session alone.
            kept = frozenset(
                n for n, (d, _) in planned.items() if provenance.kind == TOOL and d.source.get("provenance") != TOOL
            )
            plan = _plan(verdict, candidates, {n: p for n, (_, p) in planned.items()}, span.end_at, kept)
        if plan is None:
            out.duplicates += 1
            continue
        for n in plan.replaces:
            del planned[n]
            out.duplicates += 1
        planned[number] = (drafted, plan)
    return list(planned.values())


def _write(store: Store, draft: Draft, plan: Plan, now: datetime) -> Memory:
    """The target is checked again at its chain's head, under which the
    store writes: the head may have moved on since the search."""
    if plan.target is None:
        return store.save(_with(draft, plan.contradicts), now)
    head = store.head(plan.target)
    assert draft.created is not None  # a lesson is dated to its span
    if head.layer != EXTRACTED_LAYER:
        return store.save(_with(draft, (*plan.contradicts, head.id)), now)
    if head.created >= draft.created:
        return store.save(_with(draft, plan.contradicts), now)
    return store.supersede(head.id, _with(draft, plan.contradicts), now)


def _with(draft: Draft, contradicts: tuple[int, ...]) -> Draft:
    return replace(draft, contradicts=tuple(dict.fromkeys(contradicts)))
