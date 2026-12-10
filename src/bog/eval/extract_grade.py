"""The extraction quality pass: a judge grades each extracted memory on five
criteria, each pass or fail with a one-line reason:

- true: what it says is supported by the span it came from;
- cited: what it says is supported by the entries it cites alone;
- lesson: its summary states the lesson, not a topic or a narration;
- novel: the store did not already say it;
- scope: its scopes fit where a later session would need it.

One call per memory. The system prompt holds the instructions, the session's
project scopes, the repositories the span worked in besides them (the scopes
extract.touch resolved, when there are any) and the whole span as the extractor rendered it to the draft
call (each entry cut at ENTRY_CHARS); the CLI caches it across calls, so a
span's memories after the first read the span from the cache. The message
holds the memory, the uuids it cites, and what the store held on the subject
when the memory was written: the search the extractor runs, as of the span's
end, without the memory itself and the other lessons written from its span,
plus any memory it superseded, which that search no longer finds current.

Results: one record per (extraction model, memory id, prompt version, judge
model, effort); a key already there is returned without a call. A reply off
the shape is asked once more, then recorded as failed. Quota, auth,
unavailable and timeout raise claude.Abort and record nothing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from bog import claude
from bog.eval.judge import DEFAULT_EFFORT, DEFAULT_MODEL
from bog.eval.results import TIME_FORMAT, Json, Malformed, Results, calls_from, integer, optional_string, string
from bog.extract import CANDIDATES, EXTRACTED_LAYER, SUMMARY_CHARS, TITLE_CHARS, Item, elsewhere
from bog.prompts import Prompt
from bog.provenance import SESSION
from bog.store.files import Memory
from bog.store.store import Store
from bog.transcripts import one_line

PROMPT_NAME = "extract-grade"
CRITERIA = ("true", "cited", "lesson", "novel", "scope")
# An entry is usually a prompt, a reply or a tool result the extractor already
# cut; a long reply is cut here so one entry cannot crowd out the rest.
ENTRY_CHARS = 8_000
TIMEOUT_SECONDS = 600
SUPERSEDED_MARK = "(the memory supersedes it)"
CONTRADICTED_MARK = "(the memory records a contradiction with it)"
ELEMENTS = ("session", "span", "entry", "memory", "cited", "existing")
ELEMENT_TAG_RE = re.compile(r"<(/?(?:" + "|".join(ELEMENTS) + r")\b)", re.I)


@dataclass(frozen=True)
class Criterion:
    passed: bool
    reason: str


GradeKey = tuple[str, int, str, str, str | None]


@dataclass
class GradeRecord:
    model: str  # the extraction model whose memory this is
    memory: int
    prompt_version: str
    judge_model: str
    effort: str | None
    status: str
    detail: str
    criteria: dict[str, Criterion] | None
    calls: list[claude.Call]
    at: str

    @property
    def key(self) -> GradeKey:
        return (self.model, self.memory, self.prompt_version, self.judge_model, self.effort)


def _criterion(value: object, name: str, flag: str) -> Criterion:
    if not isinstance(value, dict):
        raise claude.Invalid(f"{name} is not an object")
    fields = cast(dict[str, object], value)
    passed, reason = fields.get(flag), fields.get("reason")
    if not isinstance(passed, bool):
        raise claude.Invalid(f"{name}: pass must be true or false")
    if not isinstance(reason, str) or not reason.strip():
        raise claude.Invalid(f"{name} has no reason")
    return Criterion(passed, reason.strip())


def _criteria(data: Json, flag: str) -> dict[str, Criterion]:
    return {name: _criterion(data.get(name), name, flag) for name in CRITERIA}


def parse_grade(reply: str) -> dict[str, Criterion]:
    """The judge's reply, whose verdicts are named `pass`."""
    return _criteria(claude.reply_object(reply), "pass")


def record_from(raw: Json) -> GradeRecord:
    criteria = raw.get("criteria")
    if criteria is not None and not isinstance(criteria, dict):
        raise Malformed("criteria is not an object")
    parsed = None if criteria is None else _criteria(cast(Json, criteria), "passed")
    return GradeRecord(
        string(raw, "model"),
        integer(raw, "memory"),
        string(raw, "prompt_version"),
        string(raw, "judge_model"),
        optional_string(raw, "effort"),
        string(raw, "status"),
        string(raw, "detail"),
        parsed,
        calls_from(raw),
        string(raw, "at"),
    )


def grade_results(path: Path) -> Results[GradeRecord, GradeKey]:
    return Results(path, record_from, lambda rec: rec.key)


# --- the message -----------------------------------------------------------------------


def neutralize(text: str) -> str:
    return ELEMENT_TAG_RE.sub(r"&lt;\1", text)


def _entry(item: Item) -> str:
    source = "assistant" if item.cited.role == SESSION else item.cited.role
    tools = f' tool="{", ".join(item.cited.tools)}"' if item.cited.tools else ""
    text = item.text if len(item.text) <= ENTRY_CHARS else item.text[:ENTRY_CHARS] + "[… cut]"
    return f'<entry uuid="{item.uuid}" from="{source}"{tools}>\n{neutralize(text)}\n</entry>'


def _same_span(memory: Memory, other: Memory) -> bool:
    """Both written from one span: the extractor's search never saw the other."""
    span = [memory.source.get(k) for k in ("session", "span_end")]
    return (
        other.layer == EXTRACTED_LAYER
        and all(isinstance(v, str) for v in span)
        and [other.source.get(k) for k in ("session", "span_end")] == span
    )


def existing(store: Store, memory: Memory) -> list[Memory]:
    """What the store held on the memory's subject when it was written: the
    lessons written from the same span are not among it."""
    left_out = 1 + sum(_same_span(memory, m) for m in store.memories(at=memory.created) if m.id != memory.id)
    query = " ".join([memory.title, memory.summary, *memory.tags])
    hits = [h.memory for h in store.search(query, at=memory.created, limit=CANDIDATES + left_out)]
    found = [m for m in hits if m.id != memory.id and not _same_span(memory, m)][:CANDIDATES]
    for old in memory.supersedes:
        replaced = store.get(old)
        if replaced is not None and all(m.id != old for m in found):
            found.append(replaced)
    return found


def _existing_line(memory: Memory, other: Memory) -> str:
    title, summary = one_line(other.title, TITLE_CHARS), one_line(other.summary, SUMMARY_CHARS)
    mark = (
        f" {SUPERSEDED_MARK}"
        if other.id in memory.supersedes
        else f" {CONTRADICTED_MARK}"
        if other.id in memory.contradicts
        else ""
    )
    return f"bog:{other.id} {other.kind}: {neutralize(title)} - {neutralize(summary)}{mark}"


def _cites(memory: Memory) -> tuple[str, ...]:
    cites = memory.source.get("cites", ())
    return (cites,) if isinstance(cites, str) else cites


def context(prompt: str, scope: Sequence[str], touched: Sequence[str], items: Sequence[Item]) -> str:
    """The system prompt: the instructions, then the session and span. The CLI
    caches the system prompt across calls, so a span's memories after the first
    read the span from the cache."""
    others = elsewhere(scope, touched)
    worked = f"Repositories the span worked in: {', '.join(others)}\n" if others else ""
    return (
        f"{prompt}\n\n<session>\nThe session's project: {', '.join(scope) or 'none'}\n{worked}</session>\n\n"
        f"<span>\n{chr(10).join(_entry(item) for item in items)}\n</span>\n"
    )


def message(memory: Memory, found: Sequence[Memory]) -> str:
    provenance = memory.source.get("provenance", "")
    head = (
        f'<memory id="bog:{memory.id}" kind="{memory.kind}" scope="{", ".join(memory.scope)}"'
        f' provenance="{provenance}">'
    )
    text = "\n".join([f"title: {memory.title}", f"summary: {memory.summary}", "body:", memory.body])
    lines = "\n".join(_existing_line(memory, m) for m in found)
    return (
        f"{head}\n{neutralize(text)}\n</memory>\n\n"
        f"<cited>\n{neutralize(chr(10).join(_cites(memory)))}\n</cited>\n\n"
        f"<existing>\n{lines}\n</existing>\n"
    )


# --- the judge -------------------------------------------------------------------------


class Grader:
    def __init__(
        self,
        results: Results[GradeRecord, GradeKey],
        prompt: Prompt,
        *,
        model: str = DEFAULT_MODEL,
        effort: str | None = DEFAULT_EFFORT,
    ) -> None:
        self.results, self.prompt, self.model, self.effort = results, prompt, model, effort

    def key(self, model: str, memory_id: int) -> GradeKey:
        return (model, memory_id, self.prompt.version, self.model, self.effort)

    def done(self, model: str, memory_id: int) -> GradeRecord | None:
        return self.results.get(self.key(model, memory_id))

    def grade(
        self,
        model: str,
        store: Store,
        memory: Memory,
        scope: Sequence[str],
        items: Sequence[Item],
        *,
        touched: Sequence[str] = (),
    ) -> GradeRecord:
        """`items` are the span's entries as the extractor read them; `touched`
        the scopes of the directories the span worked in (`extract.touch`)."""
        recorded = self.done(model, memory.id)
        if recorded is not None:
            return recorded
        answer = claude.ask(
            context(self.prompt.text, scope, touched, items),
            message(memory, existing(store, memory)),
            parse_grade,
            self.model,
            TIMEOUT_SECONDS,
            self.effort,
        )
        record = GradeRecord(
            model,
            memory.id,
            self.prompt.version,
            self.model,
            self.effort,
            answer.status,
            answer.detail,
            answer.value,
            answer.calls,
            datetime.now(UTC).strftime(TIME_FORMAT),
        )
        self.results.append(record)
        return record
