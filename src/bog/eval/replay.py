"""The replay model of recorded Claude Code sessions: turns with numbered
steps grouped into tool batches, compaction segments, a rendering of one turn
for the judge, and a sample of turns stratified by their position in the
session.

A turn runs from a user prompt (transcripts.prompt_text) to the next one; an
interrupt ends it early. Its steps are its tool calls, numbered from 0, each
with its raw call and result entries. Calls one model response made together
form a batch, which Claude Code's PostToolBatch hook follows once their
results are all in. A segment runs from one compact_boundary to the next and
records the compaction summary that opens it. Raw entries are kept whole;
only the rendering truncates.

Memory-system output is hidden from the judge's rendering, so that it judges
without knowing what the session saw: bog's own SessionStart block and tool
calls always, and another system's by the tool and hook-output prefixes a
run names.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from bog import render
from bog import transcripts as t
from bog.transcripts import Entry

BOG_TOOL_PREFIXES = ("mcp__plugin_bog_bog__", "mcp__bog__")
SESSION_START_EVENT = "SessionStart"
INTERRUPT_PREFIX = "[Request interrupted by user"
STRATUM_FIRST = "first"  # a session's first turn
STRATUM_PRE = "pre-compaction"  # later turns before the first compaction
STRATUM_POST = "post-compaction"  # turns whose prompt follows a compaction
STRATA = (STRATUM_FIRST, STRATUM_PRE, STRATUM_POST)
TRUNCATED = "[… truncated, {} characters in all]"  # ends a text cut to fit the budget
SHORT_TRUNCATED = "…"  # instead, when the cut leaves no room for that
CUT = "\n[… rendering cut at the budget]\n"  # ends a rendering whose headers alone overflow it
# Stands for a memory tool call's name, input and result alike: a query or an
# id asked for tells what the session went looking for.
HIDDEN_CALL = "[removed: memory tool call]"
NO_RESULT = "(none)"
DEFAULT_TURN_BUDGET_TOKENS = 20_000
PLACEHOLDER = "-"
TUNING, REPORT = "tuning", "report"
HALVES = (TUNING, REPORT)


def obj(value: object) -> Entry:
    """A JSON object, or an empty one for any other value."""
    return cast(Entry, value) if isinstance(value, dict) else {}


def text_of(value: object) -> str:
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class Hidden:
    """Memory-system output the judge does not see: bog's own, and the tool
    and SessionStart-output prefixes a run names for another system."""

    tool_prefixes: tuple[str, ...] = ()
    hook_prefixes: tuple[str, ...] = ()

    def tool(self, name: str) -> bool:
        return name.startswith((*BOG_TOOL_PREFIXES, *self.tool_prefixes))

    def hook(self, content: str) -> bool:
        return content.startswith((render.HEADING, *self.hook_prefixes))


BOG_ONLY = Hidden()


# --- model ------------------------------------------------------------------------


@dataclass
class Step:
    index: int  # within its turn, from 0
    position: int  # of the tool_use entry in Session.entries
    timestamp: str
    tool_use_id: str
    tool_name: str
    tool_input: Entry
    segment: int
    call_entry: Entry
    batch: int = 0  # within its turn, from 0
    result_position: int | None = None
    result_entry: Entry | None = None
    result_block: Entry | None = None


@dataclass
class Batch:
    """Calls one model response made together; PostToolBatch follows the
    last of their results."""

    index: int
    steps: list[Step]

    @property
    def done(self) -> int | None:
        """The position of its last result; None while a call has none."""
        positions = [s.result_position for s in self.steps]
        return None if any(p is None for p in positions) else max(p for p in positions if p is not None)


@dataclass
class Turn:
    index: int
    prompt: str
    timestamp: str  # the prompt's
    start: int  # position of the prompt entry
    end: int  # one past the turn's last entry
    lead: int  # start of the entries before the prompt that belong to no turn
    segment: int  # the prompt's
    stratum: str
    interrupted: bool
    steps: list[Step]

    @property
    def batches(self) -> list[Batch]:
        found: dict[int, list[Step]] = defaultdict(list)
        for step in self.steps:
            found[step.batch].append(step)
        return [Batch(k, found[k]) for k in sorted(found)]


@dataclass
class Segment:
    index: int
    position: int  # of its compact_boundary entry; 0 for the first segment
    boundary: Entry | None
    trigger: str | None  # auto or manual
    summary: str | None


@dataclass
class Session:
    session_id: str
    path: Path
    entrypoint: str | None
    cwds: list[str]
    project: str | None
    first_message_at: str | None
    entries: list[Entry]
    segments: list[Segment]
    turns: list[Turn]

    def segment_at(self, position: int) -> int:
        """The compaction segment of the entry at position."""
        return max(g.index for g in self.segments if g.position <= position)


def _text(entry: Entry) -> str:
    return "\n".join(text_of(b.get("text")) for b in t.blocks(entry) if b.get("type") == "text")


def is_interrupt(entry: Entry) -> bool:
    return entry.get("type") == "user" and not entry.get("isMeta") and _text(entry).strip().startswith(INTERRUPT_PREFIX)


def is_compact_boundary(entry: Entry) -> bool:
    return entry.get("type") == "system" and entry.get("subtype") == "compact_boundary"


def session_start_hook(entry: Entry) -> Entry | None:
    attachment = obj(entry.get("attachment")) if entry.get("type") == "attachment" else {}
    if attachment.get("type") == "hook_success" and attachment.get("hookEvent") == SESSION_START_EVENT:
        return attachment
    return None


def result_text(block: Entry | None) -> str:
    """A tool_result block's whole text; items that are not text are named."""
    if block is None:
        return ""
    content = block.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for raw in cast(list[object], content):
        item = obj(raw)
        if item.get("type") == "text":
            parts.append(text_of(item.get("text")))
        elif item:
            parts.append(f"[{text_of(item.get('type')) or 'item'}]")
    return "\n".join(parts)


def _segments(entries: list[Entry]) -> tuple[list[Segment], list[int]]:
    """The segments, and the segment of every entry; a boundary opens its own."""
    segments = [Segment(0, 0, None, None, None)]
    segment_at: list[int] = []
    for i, e in enumerate(entries):
        if is_compact_boundary(e):
            trigger = obj(e.get("compactMetadata")).get("trigger")
            segments.append(Segment(len(segments), i, e, trigger if isinstance(trigger, str) else None, None))
        elif e.get("isCompactSummary") and segments[-1].boundary is not None and segments[-1].summary is None:
            segments[-1].summary = _text(e)
        segment_at.append(len(segments) - 1)
    return segments, segment_at


def _results(entries: list[Entry]) -> dict[str, tuple[int, Entry, Entry]]:
    """Every tool_result by its tool_use_id: position, entry and block."""
    found: dict[str, tuple[int, Entry, Entry]] = {}
    for i, e in enumerate(entries):
        if e.get("type") != "user":
            continue
        for b in t.blocks(e):
            tool_use_id = text_of(b.get("tool_use_id"))
            if b.get("type") == "tool_result" and tool_use_id not in found:
                found[tool_use_id] = (i, e, b)
    return found


def _message_id(entry: Entry) -> str | None:
    found = obj(entry.get("message")).get("id")
    return found if isinstance(found, str) and found else None


def _steps(
    entries: list[Entry], start: int, end: int, segment_at: list[int], results: dict[str, tuple[int, Entry, Entry]]
) -> list[Step]:
    steps: list[Step] = []
    batch, previous = -1, None
    for i in range(start, end):
        e = entries[i]
        if e.get("type") != "assistant":
            continue
        message = _message_id(e)
        if message is None or message != previous:
            batch += 1
        previous = message
        for b in t.blocks(e):
            if b.get("type") != "tool_use":
                continue
            tool_use_id = text_of(b.get("id"))
            step = Step(
                len(steps),
                i,
                text_of(e.get("timestamp")),
                tool_use_id,
                text_of(b.get("name")),
                obj(b.get("input")),
                segment_at[i],
                e,
                batch,
            )
            if tool_use_id in results:
                step.result_position, step.result_entry, step.result_block = results[tool_use_id]
            steps.append(step)
    # Batches are numbered among the turn's calls only.
    numbers = {b: k for k, b in enumerate(dict.fromkeys(s.batch for s in steps))}
    for step in steps:
        step.batch = numbers[step.batch]
    return steps


def build_session(path: t.StrPath, entries: list[Entry], resolve: t.Resolver = t.offline_resolver) -> Session:
    path = Path(path)
    info = t.scan(path, entries)
    segments, segment_at = _segments(entries)
    results = _results(entries)
    prompts = [(i, text) for i, e in enumerate(entries) if (text := t.prompt_text(e)) is not None]
    turns: list[Turn] = []
    lead = 0
    for k, (start, prompt) in enumerate(prompts):
        limit = prompts[k + 1][0] if k + 1 < len(prompts) else len(entries)
        interrupt = next((j for j in range(start + 1, limit) if is_interrupt(entries[j])), None)
        end = limit if interrupt is None else interrupt + 1
        segment = segment_at[start]
        stratum = STRATUM_POST if segment > 0 else STRATUM_FIRST if k == 0 else STRATUM_PRE
        steps = _steps(entries, start, end, segment_at, results)
        timestamp = text_of(entries[start].get("timestamp"))
        turns.append(Turn(k, prompt, timestamp, start, end, lead, segment, stratum, interrupt is not None, steps))
        lead = end
    cwds = list(dict.fromkeys(cwd for e in entries if (cwd := text_of(e.get("cwd")))))
    project = resolve(info.session_id, t.effective_cwd(info.cwd)) if info.cwd else None
    return Session(
        info.session_id, path, info.entrypoint, cwds, project, info.first_message_at, entries, segments, turns
    )


def load_session(path: t.StrPath, resolve: t.Resolver = t.offline_resolver) -> Session:
    return build_session(path, t.read_entries(path), resolve)


# --- rendering ----------------------------------------------------------------------

Piece = tuple[str, bool]  # text, and whether it may be cut to fit the budget


def _hook_block(entry: Entry, hidden: Hidden) -> list[Piece] | None:
    hook = session_start_hook(entry)
    content = text_of(hook.get("content")).strip() if hook else ""
    if hook is None or not content or hidden.hook(content):
        return None
    return [(f"## Hook {text_of(hook.get('hookName')) or SESSION_START_EVENT}\n", False), (content, True)]


def _queued_block(entry: Entry) -> list[Piece] | None:
    """A prompt typed, or a peer message sent, while the turn ran."""
    attachment = obj(entry.get("attachment")) if entry.get("type") == "attachment" else {}
    if attachment.get("type") != "queued_command" or attachment.get("commandMode") != "prompt":
        return None
    raw = attachment.get("prompt")
    text = (raw if isinstance(raw, str) else _text({"message": {"content": raw}})).strip()
    if not text:
        return None
    peer = obj(attachment.get("origin")).get("kind") == "peer"
    return [("## Peer message\n" if peer else "## User, queued mid-turn\n", False), (text, True)]


def _peer_block(entry: Entry) -> list[Piece] | None:
    if entry.get("type") != "user" or obj(entry.get("origin")).get("kind") != "peer":
        return None
    text = _text(entry).strip()
    return [("## Peer message\n", False), (text, True)] if text else None


def _step_block(step: Step, hidden: Hidden) -> list[Piece]:
    if hidden.tool(step.tool_name):
        return [(f"## Step {step.index}: {HIDDEN_CALL}", False)]
    pieces: list[Piece] = [
        (f"## Step {step.index}: {step.tool_name}\nInput: ", False),
        (json.dumps(step.tool_input, ensure_ascii=False), True),
    ]
    if step.result_block is None:
        pieces.append((f"\nResult: {NO_RESULT}", False))
    else:
        label = "\nResult (error): " if step.result_block.get("is_error") else "\nResult: "
        pieces += [(label, False), (result_text(step.result_block), True)]
    return pieces


def _turn_blocks(session: Session, turn: Turn, hidden: Hidden) -> list[list[Piece]]:
    entries = session.entries
    blocks = [b for e in entries[turn.lead : turn.start] if (b := _hook_block(e, hidden))]
    blocks.append([("## User\n", False), (turn.prompt, True)])
    steps_at: dict[int, list[Step]] = defaultdict(list)
    for step in turn.steps:
        steps_at[step.position].append(step)
    segment_from = {g.position: g.index for g in session.segments if g.boundary is not None}
    for i in range(turn.start + 1, turn.end):
        e = entries[i]
        if e.get("type") == "assistant":
            pending = iter(steps_at[i])
            for b in t.blocks(e):
                text = text_of(b.get("text")).strip()
                if b.get("type") == "text" and text:
                    blocks.append([("## Assistant\n", False), (text, True)])
                elif b.get("type") == "tool_use":
                    blocks.append(_step_block(next(pending), hidden))
        elif i in segment_from:
            blocks.append([(f"## Compaction: segment {segment_from[i]} begins", False)])
        elif is_interrupt(e):
            blocks.append([("## Interrupted by user", False)])
        else:
            block = _hook_block(e, hidden) or _queued_block(e) or _peer_block(e)
            if block:
                blocks.append(block)
    return blocks


def cap(lengths: list[int], room: int) -> int | None:
    """The largest length every text can keep with all of them fitting in
    room; None when they fit whole."""
    remaining = max(room, 0)
    ordered = sorted(lengths)
    for k, n in enumerate(ordered):
        share = remaining // (len(ordered) - k)
        if n > share:
            return share
        remaining -= n
    return None


def clip(text: str, limit: int | None) -> str:
    """The text in at most limit characters, its end marked when cut."""
    if limit is None or len(text) <= limit:
        return text
    marker = TRUNCATED.format(len(text))
    if len(marker) >= limit:
        marker = SHORT_TRUNCATED
    return text[: limit - len(marker)] + marker if limit >= len(marker) else ""


def render_turn(session: Session, turn: Turn, budget_tokens: int, hidden: Hidden = BOG_ONLY) -> str:
    """The turn as text of at most budget_tokens * CHARS_PER_TOKEN characters:
    SessionStart hook output before its prompt, the prompt, assistant text,
    numbered steps with their input and result, mid-turn messages, compaction
    and interrupt markers. Long texts are cut alike until the whole fits.
    Hidden memory output is removed: a hidden tool call keeps only its step
    number."""
    if budget_tokens < 1:
        raise ValueError(f"budget must be at least one token: {budget_tokens}")
    limit = int(budget_tokens * t.CHARS_PER_TOKEN)
    pieces: list[Piece] = []
    for k, block in enumerate(_turn_blocks(session, turn, hidden)):
        if k:
            pieces.append(("\n\n", False))
        pieces += block
    pieces.append(("\n", False))
    fixed = sum(len(text) for text, elastic in pieces if not elastic)
    room = cap([len(text) for text, elastic in pieces if elastic], limit - fixed)
    out = "".join(clip(text, room) if elastic else text for text, elastic in pieces)
    if len(out) > limit:
        out = (out[: max(limit - len(CUT), 0)] + CUT)[:limit]
    return out


# --- corpus and sampling ------------------------------------------------------------


@dataclass
class CorpusSession:
    session_id: str
    path: Path
    project: str
    first_message_at: str
    strata: dict[str, list[int]]  # turn indices by stratum, every stratum present


@dataclass
class SampledTurn:
    session_id: str
    path: Path
    project: str
    turn: int
    stratum: str
    session_probability: float  # of the session being drawn within its project
    turn_probability: float  # of the turn being drawn within its session's stratum
    probability: float  # inclusion probability: the product of the two


def corpus(
    root: t.StrPath,
    since: datetime | None = None,
    until: datetime | None = None,
    resolve: t.Resolver = t.offline_resolver,
    paths: Iterable[t.StrPath] | None = None,
) -> list[CorpusSession]:
    """Top-level transcripts under root, or the transcripts in paths, with an
    interactive entrypoint that transcripts does not exclude, a first message
    at or after since when given, a last message before until when given, a
    project as resolve names it, and at least one turn; by project, then
    session ID."""
    found: list[CorpusSession] = []
    for path in t.top_level_transcripts(root) if paths is None else [Path(p) for p in paths]:
        entries: list[Entry] = []
        info = t.scan(path, t.kept(t.iter_entries(path), entries))
        if t.static_exclusion(info):
            continue
        assert info.first_message_at and info.last_message_at  # static_exclusion ruled out no-messages
        if since is not None and t.parse_time(info.first_message_at) < since:
            continue
        if until is not None and t.parse_time(info.last_message_at) >= until:
            continue
        session = build_session(path, entries, resolve)
        if not session.turns or session.project is None:
            continue
        strata: dict[str, list[int]] = {s: [] for s in STRATA}
        for turn in session.turns:
            strata[turn.stratum].append(turn.index)
        found.append(CorpusSession(session.session_id, path, session.project, info.first_message_at, strata))
    found.sort(key=lambda c: (c.project, c.session_id))
    return found


def sample(
    found: list[CorpusSession], sessions_per_project: int, turns_per_stratum: Mapping[str, int], seed: int
) -> list[SampledTurn]:
    """Up to sessions_per_project sessions from every project (its name taken
    without case), then up to turns_per_stratum[s] turns from each drawn
    session's stratum s (none from a stratum not named), all uniformly without
    replacement. The same corpus and seed give the same sample, ordered by
    project, session and turn."""
    if sessions_per_project < 1:
        raise ValueError(f"sessions_per_project must be at least 1: {sessions_per_project}")
    unknown = sorted(set(turns_per_stratum) - set(STRATA))
    if unknown:
        raise ValueError(f"unknown strata: {', '.join(unknown)}")
    if any(n < 0 for n in turns_per_stratum.values()):
        raise ValueError(f"stratum sizes must not be negative: {dict(turns_per_stratum)}")
    rng = random.Random(seed)
    by_project: dict[str, list[CorpusSession]] = defaultdict(list)
    for c in found:
        by_project[c.project.lower()].append(c)
    drawn: list[SampledTurn] = []
    for project in sorted(by_project):
        members = sorted(by_project[project], key=lambda c: c.session_id)
        k = min(sessions_per_project, len(members))
        session_probability = k / len(members)
        for c in sorted(rng.sample(members, k), key=lambda c: c.session_id):
            for stratum in STRATA:
                population = c.strata[stratum]
                m = min(turns_per_stratum.get(stratum, 0), len(population))
                if m == 0:
                    continue
                turn_probability = m / len(population)
                for turn in sorted(rng.sample(population, m)):
                    p = session_probability * turn_probability
                    drawn.append(
                        SampledTurn(
                            c.session_id, c.path, project, turn, stratum, session_probability, turn_probability, p
                        )
                    )
    return drawn


def split(sessions: Mapping[str, Iterable[str]], seed: int) -> dict[str, str]:
    """Each session, given with the strata of its sampled turns, in one of two
    halves, TUNING or REPORT, so that every stratum any session has is in both:
    strata are taken from the rarest, and each of a stratum's sessions not yet
    placed goes to the half that has fewer of that stratum's sessions, then
    fewer sessions, then by the seed. A stratum only one session has cannot be
    in both, and is refused."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for session, strata in sorted(sessions.items()):
        for stratum in dict.fromkeys(strata):
            by_stratum[stratum].append(session)
    half: dict[str, str] = {}

    def place(session: str, members: list[str]) -> None:
        counts = {h: sum(1 for s in members if half.get(s) == h) for h in HALVES}
        sizes = {h: sum(1 for v in half.values() if v == h) for h in HALVES}
        order = sorted(HALVES, key=lambda h: (counts[h], sizes[h], rng.random()))
        half[session] = order[0]

    for stratum in sorted(by_stratum, key=lambda s: (len(by_stratum[s]), s)):
        members = by_stratum[stratum]
        if len(members) < len(HALVES):
            raise ValueError(f"only one session has a {stratum} turn: it cannot be in both halves")
        pending = [s for s in members if s not in half]
        rng.shuffle(pending)
        for session in pending:
            place(session, members)
    for stratum, members in by_stratum.items():
        missing = [h for h in HALVES if not any(half[s] == h for s in members)]
        if missing:
            raise ValueError(f"no session with a {stratum} turn is left for the {missing[0]} half")
    for session in sorted(sessions):
        if session not in half:
            place(session, list(sessions))
    return half
