"""The harness's judge: which of bog's memories would have been useful during
one turn of a recorded session, and from which step, judged without knowing
which memories the session saw.

Two stages, each one model call per turn:
1. screen: every candidate's id, title, kind, scopes and 300-character
   preview against the turn; the reply is a shortlist, a one-line reason
   each. The candidates are given as the session's list, its first turn's
   pool as it read when that turn started (session_pool), and the ways the
   turn's own pool differs from it: memories added, memories that read
   differently at the turn, and the ids of listed ones that are not
   candidates. A turn's pool matches the context at its prompt
   (touched.Contexts): the session's own scopes and those of the
   directories it worked in by then, so a repo the session moved into adds
   its memories from the next turn on, as memories added.
2. grade: memories in full, as they read when the turn started, against the
   turn and hindsight; per memory, short assessments of topicality, validity
   at the turn and novelty, a grade, a stale-or-misleading flag and the
   earliest step at which it would have helped.

The judge's context, the same in both stages: the session's instruction
files, pinned when the run was made (instructions.instruction_files), the
compaction summary that opened the turn's segment, the segment's earlier
turns within a token budget (newest first, each cut to its own budget), and
the turn, rendered with memory output hidden (replay.Hidden). Hindsight, in
stage 2 only: the session's summary as the store holds it now, and the next
two turns. The stage's prompt, the instruction files and, in stage 1, the
session's list form the system prompt, the same bytes for every turn of a
session, so its turns read it from the prompt cache.

Grades: 0 not useful; 1 on topic, but already known from the judge's
context; 2 would have saved work; 3 would have prevented an error or a wrong
action, each with the stale_or_misleading flag. Earliest step, for grades 2
and 3: "start" (before the assistant's first reply or tool call) or the index
of the first step whose tool call the memory would have changed or saved.

Results: one record per (session, turn, stage, prompt version, model,
effort, chunk); a key already there is returned without a model call,
unless its record failed and the judge retries failed keys. A chunk numbers
one part of a turn's memories graded in parts; it is null otherwise. No
candidates, or an empty shortlist, records the stage without a call. A reply
that is not JSON of the stage's shape, or names a memory the judge was not
shown, is asked once more, then recorded as failed. Quota, auth,
unavailable and timeout raise claude.Abort and record nothing for the stage.
"""

from __future__ import annotations

import hashlib
import html
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from bog import claude
from bog.eval import replay as r
from bog.eval.exposure import ExposureLog
from bog.eval.instructions import Loaded, instruction_files
from bog.eval.results import (
    TIME_FORMAT,
    Json,
    Malformed,
    Results,
    calls_from,
    integer,
    integers,
    objects,
    optional_integer,
    optional_string,
    string,
)
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.prompts import Prompt
from bog.recall import Held
from bog.store.files import Memory, format_time
from bog.transcripts import CHARS_PER_TOKEN, parse_time

DEFAULT_MODEL = "opus"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "high"
SCREEN, GRADE = "screen", "grade"
PROMPT_NAMES = {SCREEN: "judge-screen", GRADE: "judge-grade"}
LATER_TURNS = 2
# An earlier turn is not shown in less: its headers alone would fill it.
MIN_EARLIER_TURN_TOKENS = 200
PREVIEW_CHARS = 300
PREVIEW_CONTINUES = "…"
START = "start"  # an earliest step: before the assistant's first reply or call
GRADE_RANGE = range(4)
USEFUL_GRADES = (2, 3)
ASPECTS = ("topicality", "validity", "novelty")
OK, FAILED = claude.OK, claude.FAILED

# The prompt's elements, as they would appear inside data.
ELEMENTS = (
    "session_instructions",
    "claude_md",
    "candidates",
    "candidate_changes",
    "added",
    "changed",
    "removed",
    "memories",
    "memory",
    "compaction_summary",
    "earlier_turns",
    "earlier_turn",
    "turn",
    "session_summary",
    "later_turns",
    "later_turn",
)
ELEMENT_TAG_RE = re.compile(r"<(/?(?:" + "|".join(ELEMENTS) + r")\b)", re.I)


@dataclass(frozen=True)
class Limits:
    turn_tokens: int = r.DEFAULT_TURN_BUDGET_TOKENS  # the judged turn
    earlier_tokens: int = 10_000  # the earlier turns together
    earlier_turn_tokens: int = 2_000  # one earlier turn
    later_turn_tokens: int = 4_000  # one later turn, in hindsight
    timeout_seconds: int = 600  # one model call


# --- the judge's context --------------------------------------------------------------


@dataclass
class TurnContext:
    session_id: str
    turn: int
    at: str  # the prompt's timestamp
    steps: int
    instructions: Loaded
    compaction_summary: str | None
    earlier: list[tuple[int, str]]  # turn index and rendering, oldest first
    earlier_omitted: int
    rendered: str


@dataclass
class Hindsight:
    session_summary: str | None
    later: list[tuple[int, str]]


def turn_start(turn: r.Turn) -> datetime:
    return parse_time(turn.timestamp)


def earlier_turns(
    session: r.Session, turn: r.Turn, limits: Limits, hidden: r.Hidden
) -> tuple[list[tuple[int, str]], int]:
    """The turns before this one in its segment, a turn that a compaction
    split into it included, rendered newest first while the budget lasts; and
    how many older ones did not fit."""
    previous = [
        k
        for k in session.turns[: turn.index]
        if k.segment == turn.segment or any(s.segment == turn.segment for s in k.steps)
    ]
    floor = min(MIN_EARLIER_TURN_TOKENS, limits.earlier_turn_tokens)
    remaining = limits.earlier_tokens
    kept: list[tuple[int, str]] = []
    for k in reversed(previous):
        if remaining < floor:
            break
        text = r.render_turn(session, k, min(limits.earlier_turn_tokens, remaining), hidden)
        kept.append((k.index, text))
        remaining -= math.ceil(len(text) / CHARS_PER_TOKEN)
    kept.reverse()
    return kept, len(previous) - len(kept)


def later_turns(session: r.Session, turn: r.Turn, limits: Limits, hidden: r.Hidden) -> list[tuple[int, str]]:
    return [
        (k.index, r.render_turn(session, k, limits.later_turn_tokens, hidden))
        for k in session.turns[turn.index + 1 : turn.index + 1 + LATER_TURNS]
    ]


def content(m: Memory) -> str:
    return "\n\n".join(part for part in (m.summary.strip(), m.body.strip()) if part)


def session_summary(adapter: Adapter, session_id: str) -> str | None:
    """The session's summary as the store holds it now: its newest."""
    found = next((m for m in adapter.store.history("summary") if m.source.get("session") == session_id), None)
    return None if found is None else content(found)


# --- prompt assembly ------------------------------------------------------------------


def neutralize(text: str) -> str:
    """Keep data from opening or closing the prompt's elements."""
    return ELEMENT_TAG_RE.sub(r"&lt;\1", text)


def element(name: str, body: str, **attrs: object) -> str:
    head = "".join(f' {k}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items() if v is not None)
    return f"<{name}{head}>\n{body}\n</{name}>"


def _scopes(m: Memory) -> str | None:
    return ", ".join(m.scope) or None


def candidate_element(m: Memory) -> str:
    text = content(m)
    preview = text[:PREVIEW_CHARS] + (PREVIEW_CONTINUES if len(text) > PREVIEW_CHARS else "")
    return element(
        "memory",
        f"Title: {neutralize(m.title)}\nPreview: {neutralize(preview)}",
        id=m.id,
        kind=m.kind,
        scope=_scopes(m),
    )


def memory_element(m: Memory) -> str:
    return element(
        "memory",
        f"Title: {neutralize(m.title)}\nContent: {neutralize(content(m))}",
        id=m.id,
        kind=m.kind,
        scope=_scopes(m),
        created=format_time(m.created),
    )


def by_id(memories: Iterable[Memory]) -> list[Memory]:
    """Each memory once, ordered by id."""
    return sorted({m.id: m for m in memories}.values(), key=lambda m: m.id)


def join(parts: Iterable[str | None]) -> str:
    return "\n\n".join(p for p in parts if p) + "\n"


def instructions_element(ctx: TurnContext) -> str | None:
    if not ctx.instructions:
        return None
    return element(
        "session_instructions",
        "\n\n".join(element("claude_md", neutralize(text.strip()), path=path) for path, text in ctx.instructions),
    )


def _turns_element(name: str, item: str, turns: list[tuple[int, str]], omitted: int | None = None) -> str:
    body = "\n\n".join(element(item, neutralize(text.rstrip("\n")), index=i) for i, text in turns)
    return element(name, body, omitted=omitted)


def context_elements(ctx: TurnContext) -> list[str | None]:
    summary = ctx.compaction_summary
    return [
        element("compaction_summary", neutralize(summary.strip())) if summary else None,
        _turns_element("earlier_turns", "earlier_turn", ctx.earlier, ctx.earlier_omitted or None)
        if ctx.earlier or ctx.earlier_omitted
        else None,
        element("turn", neutralize(ctx.rendered.rstrip("\n")), index=ctx.turn, at=ctx.at, steps=ctx.steps),
    ]


def screen_system(prompt: Prompt, ctx: TurnContext, listed: Iterable[Memory]) -> str:
    """The session's: listed is its candidate list, the same for every turn."""
    candidates = element("candidates", "\n\n".join(candidate_element(m) for m in by_id(listed)))
    return join([prompt.text.strip(), instructions_element(ctx), candidates])


def changes_element(listed: Iterable[Memory], candidates: Iterable[Memory]) -> str | None:
    """How the turn's candidates differ from the session's list; None when
    none differ."""
    shown = {m.id: candidate_element(m) for m in listed}
    now = {m.id: candidate_element(m) for m in by_id(candidates)}
    added = [text for i, text in now.items() if i not in shown]
    changed = [text for i, text in now.items() if i in shown and text != shown[i]]
    removed = [str(i) for i in sorted(shown) if i not in now]
    sections = (("added", "\n\n", added), ("changed", "\n\n", changed), ("removed", ", ", removed))
    parts = [element(name, sep.join(found)) for name, sep, found in sections if found]
    return element("candidate_changes", "\n\n".join(parts)) if parts else None


def screen_user(ctx: TurnContext, listed: Iterable[Memory], candidates: Iterable[Memory]) -> str:
    return join([changes_element(listed, candidates), *context_elements(ctx)])


def grade_system(prompt: Prompt, ctx: TurnContext) -> str:
    return join([prompt.text.strip(), instructions_element(ctx)])


def grade_user(ctx: TurnContext, hindsight: Hindsight, memories: Iterable[Memory]) -> str:
    summary = hindsight.session_summary
    return join(
        [
            *context_elements(ctx),
            element("session_summary", neutralize(summary.strip())) if summary else None,
            _turns_element("later_turns", "later_turn", hindsight.later) if hindsight.later else None,
            element("memories", "\n\n".join(memory_element(m) for m in by_id(memories))),
        ]
    )


# --- replies --------------------------------------------------------------------------


@dataclass(frozen=True)
class Shortlisted:
    id: int
    reason: str


@dataclass(frozen=True)
class Grade:
    id: int
    topicality: str
    validity: str
    novelty: str
    grade: int
    stale_or_misleading: bool
    earliest_step: int | str | None  # START, a step's index, or None below grade 2

    @property
    def useful(self) -> bool:
        return self.grade in USEFUL_GRADES and not self.stale_or_misleading


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _entries(reply: str, name: str, offered: Iterable[int]) -> list[tuple[int, Json]]:
    """The reply's list of entries under name, each an object naming a
    distinct offered memory."""
    allowed = set(offered)
    raw = claude.reply_object(reply).get(name)
    if not isinstance(raw, list):
        raise claude.Invalid(f"no {name} list")
    seen: set[int] = set()
    found: list[tuple[int, Json]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise claude.Invalid(f"a {name} entry is not an object")
        entry = cast(Json, item)
        memory_id = entry.get("id")
        if not isinstance(memory_id, int) or isinstance(memory_id, bool):
            raise claude.Invalid(f"an id is not an integer: {memory_id!r}")
        if memory_id not in allowed:
            raise claude.Invalid(f"memory {memory_id} was not offered")
        if memory_id in seen:
            raise claude.Invalid(f"memory {memory_id} is listed twice")
        seen.add(memory_id)
        found.append((memory_id, entry))
    return found


def parse_shortlist(reply: str, offered: Iterable[int]) -> list[Shortlisted]:
    """Stage 1's reply: the shortlisted ids, each with its reason, by id."""
    shortlist: list[Shortlisted] = []
    for memory_id, item in _entries(reply, "shortlist", offered):
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise claude.Invalid(f"memory {memory_id} has no reason")
        shortlist.append(Shortlisted(memory_id, reason.strip()))
    return sorted(shortlist, key=lambda s: s.id)


def _steps_named(steps: int) -> str:
    return START if steps == 0 else f"{START} or 0 to {steps - 1}"


def parse_grades(reply: str, offered: list[int], steps: int) -> list[Grade]:
    """Stage 2's reply: one grade for every offered memory, by id."""
    found: dict[int, Grade] = {}
    for memory_id, item in _entries(reply, "grades", offered):
        aspects: list[str] = []
        for aspect in ASPECTS:
            value = item.get(aspect)
            if not isinstance(value, str) or not value.strip():
                raise claude.Invalid(f"memory {memory_id} has no {aspect}")
            aspects.append(value.strip())
        grade, stale, step = item.get("grade"), item.get("stale_or_misleading"), item.get("earliest_step")
        if not isinstance(grade, int) or isinstance(grade, bool) or grade not in GRADE_RANGE:
            raise claude.Invalid(f"memory {memory_id}: grade must be 0 to 3: {grade!r}")
        if not isinstance(stale, bool):
            raise claude.Invalid(f"memory {memory_id}: stale_or_misleading must be true or false")
        earliest: int | str | None = None
        if grade in USEFUL_GRADES:
            if step == START:
                earliest = START
            elif isinstance(step, int) and not isinstance(step, bool) and 0 <= step < steps:
                earliest = step
            else:
                named = _steps_named(steps)
                raise claude.Invalid(f"memory {memory_id}: grade {grade} needs an earliest step, {named}: {step!r}")
        elif step is not None:
            raise claude.Invalid(f"memory {memory_id}: grade {grade} takes no earliest step: {step!r}")
        topicality, validity, novelty = aspects
        found[memory_id] = Grade(memory_id, topicality, validity, novelty, grade, stale, earliest)
    missing = [i for i in offered if i not in found]
    if missing:
        raise claude.Invalid(f"memories not graded: {missing}")
    return [found[i] for i in sorted(found)]


# --- records --------------------------------------------------------------------------

Key = tuple[str, int, str, str, str, str | None, int | None]


@dataclass
class JudgeRecord:
    session: str
    turn: int
    stage: str
    prompt_version: str
    model: str
    effort: str | None
    chunk: int | None
    prompt_sha256: str
    status: str
    detail: str
    offered: list[int]  # the candidates screened, or the memories graded
    shortlist: list[Shortlisted] | None
    grades: list[Grade] | None
    system_sha256: str
    calls: list[claude.Call]
    limits: dict[str, int]
    at: str

    @property
    def key(self) -> Key:
        return (self.session, self.turn, self.stage, self.prompt_version, self.model, self.effort, self.chunk)


def _shortlist(item: Json) -> Shortlisted:
    return Shortlisted(integer(item, "id"), string(item, "reason"))


def _grade(item: Json) -> Grade:
    step = item.get("earliest_step")
    if step is not None and step != START and not _is_int(step):
        raise Malformed("earliest_step is not start or a step")
    stale = item.get("stale_or_misleading")
    if not isinstance(stale, bool):
        raise Malformed("stale_or_misleading is not true or false")
    return Grade(
        integer(item, "id"),
        string(item, "topicality"),
        string(item, "validity"),
        string(item, "novelty"),
        integer(item, "grade"),
        stale,
        cast(int | str | None, step),
    )


def record_from(raw: Json) -> JudgeRecord:
    shortlist, grades = objects(raw, "shortlist"), objects(raw, "grades")
    limits = raw.get("limits")
    return JudgeRecord(
        string(raw, "session"),
        integer(raw, "turn"),
        string(raw, "stage"),
        string(raw, "prompt_version"),
        string(raw, "model"),
        optional_string(raw, "effort"),
        optional_integer(raw, "chunk"),
        string(raw, "prompt_sha256"),
        string(raw, "status"),
        string(raw, "detail"),
        integers(raw, "offered") or [],
        None if shortlist is None else [_shortlist(s) for s in shortlist],
        None if grades is None else [_grade(g) for g in grades],
        string(raw, "system_sha256"),
        calls_from(raw),
        {k: v for k, v in cast(Json, limits).items() if isinstance(v, int)} if isinstance(limits, dict) else {},
        string(raw, "at"),
    )


def judge_results(path: Path) -> Results[JudgeRecord, Key]:
    return Results(path, record_from, lambda rec: rec.key)


# --- the pool ---------------------------------------------------------------------------


def context_started(session: r.Session, position: int) -> datetime | None:
    """When the context holding the entry at position started: its latest
    compaction, or None for the session's start."""
    boundaries = [g for g in session.segments[1:] if g.position <= position]
    stamp = r.text_of(r.obj(boundaries[-1].boundary).get("timestamp")) if boundaries else ""
    return parse_time(stamp) if stamp else None


def held(session: r.Session, turn: r.Turn, log: ExposureLog) -> Held:
    """What the session holds of its own at the turn's start: its saves still
    in context, and its memories since its context started."""
    return Held(frozenset(log.saves_in_context(turn.start)), session.session_id, context_started(session, turn.start))


def pool(adapter: Adapter, contexts: Contexts, session: r.Session, turn: r.Turn, log: ExposureLog) -> list[Memory]:
    """The candidates: the memories available at the turn's start whose
    scope matches the context at its prompt or is everywhere, less what the
    session holds of its own."""
    context = contexts.at(turn.start)
    return adapter.pool(context, session.session_id, turn_start(turn), held(session, turn, log))


def session_pool(adapter: Adapter, contexts: Contexts, session: r.Session, log: ExposureLog) -> list[Memory]:
    """Stage 1's list for every turn of the session: its first turn's pool,
    so it holds nothing from after any turn's start; what a later turn's
    wider context adds reaches stage 1 as memories added."""
    return pool(adapter, contexts, session, session.turns[0], log)


# --- the judge ------------------------------------------------------------------------


class Judge:
    """Judges turns against the store, recording into results."""

    def __init__(
        self,
        adapter: Adapter,
        results: Results[JudgeRecord, Key],
        prompts: dict[str, Prompt],
        *,
        model: str = DEFAULT_MODEL,
        effort: str | None = DEFAULT_EFFORT,
        limits: Limits = Limits(),
        hidden: r.Hidden = r.BOG_ONLY,
        instructions: dict[str, Loaded] | None = None,
        home: Path | None = None,
        retry_failed: bool = False,
    ) -> None:
        """instructions, by session, stand in for the files when given."""
        self.adapter, self.results, self.prompts = adapter, results, prompts
        self.model, self.effort, self.limits, self.hidden = model, effort, limits, hidden
        self.retry_failed = retry_failed
        self.home = Path.home() if home is None else home
        self._live = instructions is None
        self._instructions = dict(instructions or {})
        self._summaries: dict[str, str | None] = {}

    def instructions(self, session: r.Session) -> Loaded:
        if session.session_id not in self._instructions:
            if not self._live:
                raise ValueError(f"no instructions pinned for session {session.session_id}")
            self._instructions[session.session_id] = instruction_files(
                session.cwds[0] if session.cwds else None, self.home
            )
        return self._instructions[session.session_id]

    def context(self, session: r.Session, turn: r.Turn) -> TurnContext:
        earlier, omitted = earlier_turns(session, turn, self.limits, self.hidden)
        return TurnContext(
            session.session_id,
            turn.index,
            turn.timestamp,
            len(turn.steps),
            self.instructions(session),
            session.segments[turn.segment].summary,
            earlier,
            omitted,
            r.render_turn(session, turn, self.limits.turn_tokens, self.hidden),
        )

    def hindsight(self, session: r.Session, turn: r.Turn) -> Hindsight:
        if session.session_id not in self._summaries:
            self._summaries[session.session_id] = session_summary(self.adapter, session.session_id)
        return Hindsight(self._summaries[session.session_id], later_turns(session, turn, self.limits, self.hidden))

    def key(self, session: str, turn: int, stage: str, chunk: int | None = None) -> Key:
        return (session, turn, stage, self.prompts[stage].version, self.model, self.effort, chunk)

    def _recorded(self, key: Key) -> JudgeRecord | None:
        done = self.results.get(key)
        return None if done is None or (self.retry_failed and done.status == FAILED) else done

    def _record(
        self,
        key: Key,
        system: str,
        answer: claude.Answer[list[Shortlisted]] | claude.Answer[list[Grade]],
        offered: list[int],
    ) -> JudgeRecord:
        session, turn, stage, version, model, effort, chunk = key
        record = JudgeRecord(
            session,
            turn,
            stage,
            version,
            model,
            effort,
            chunk,
            self.prompts[stage].sha256,
            answer.status,
            answer.detail,
            offered,
            cast(list[Shortlisted] | None, answer.value) if stage == SCREEN else None,
            cast(list[Grade] | None, answer.value) if stage == GRADE else None,
            hashlib.sha256(system.encode()).hexdigest(),
            answer.calls,
            asdict(self.limits),
            datetime.now(UTC).strftime(TIME_FORMAT),
        )
        self.results.append(record)
        return record

    def screen(
        self, session: r.Session, turn: r.Turn, candidates: Iterable[Memory], listed: Iterable[Memory]
    ) -> JudgeRecord:
        """Stage 1 for a turn; the recorded result when already judged. A
        shortlisted id the message lists as removed is dropped, and the
        detail names it."""
        key = self.key(session.session_id, turn.index, SCREEN)
        done = self._recorded(key)
        if done is not None:
            return done
        offered = by_id(candidates)
        ids = [m.id for m in offered]
        ctx = self.context(session, turn)
        listed = by_id(listed)
        shown = set(ids) | {m.id for m in listed}
        system = screen_system(self.prompts[SCREEN], ctx, listed)
        answer: claude.Answer[list[Shortlisted]] = claude.Answer(OK, "", [], [])
        if offered:
            answer = claude.ask(
                system,
                screen_user(ctx, listed, offered),
                lambda reply: parse_shortlist(reply, shown),
                self.model,
                self.limits.timeout_seconds,
                self.effort,
            )
        if answer.value:
            dropped = [str(s.id) for s in answer.value if s.id not in ids]
            if dropped:
                answer.value = [s for s in answer.value if s.id in ids]
                answer.detail = f"removed memories dropped from the shortlist: {', '.join(dropped)}"
        return self._record(key, system, answer, ids)

    def grade(
        self, session: r.Session, turn: r.Turn, memory_ids: Iterable[int], chunk: int | None = None
    ) -> JudgeRecord:
        """Stage 2 on the memories named, in full as they read when the turn
        started; the recorded result when already graded."""
        key = self.key(session.session_id, turn.index, GRADE, chunk)
        done = self._recorded(key)
        if done is not None:
            return done
        ids = sorted(set(memory_ids))
        at = turn_start(turn)
        memories: list[Memory] = []
        for memory_id in ids:
            memory = self.adapter.memory(memory_id, at)
            if memory is None:
                raise ValueError(f"bog:{memory_id} was not valid when turn {turn.index} started")
            memories.append(memory)
        ctx = self.context(session, turn)
        system = grade_system(self.prompts[GRADE], ctx)
        answer: claude.Answer[list[Grade]] = claude.Answer(OK, "", [], [])
        if memories:
            answer = claude.ask(
                system,
                grade_user(ctx, self.hindsight(session, turn), memories),
                lambda reply: parse_grades(reply, ids, len(turn.steps)),
                self.model,
                self.limits.timeout_seconds,
                self.effort,
            )
        return self._record(key, system, answer, ids)

    def judge_turn(
        self,
        session: r.Session,
        turn: r.Turn,
        candidates: list[Memory],
        listed: list[Memory],
        screen_only: bool = False,
    ) -> Iterator[JudgeRecord]:
        """Both stages, stage 2 on stage 1's shortlist; stage 1 alone when it
        failed or screen_only is set. Each record is yielded once made."""
        screened = self.screen(session, turn, candidates, listed)
        yield screened
        if not screen_only and screened.status == OK:
            yield self.grade(session, turn, [s.id for s in screened.shortlist or []])
