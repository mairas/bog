"""One session's summary, written as a `summary` memory.

The transcript is condensed to prompts, replies and one line per tool call,
`<private>` blocks are dropped, and the text is chunked; the model
summarizes chunk by chunk, folding each into the summary so far. A session
that already has a summary in the store (one whose `source.session` is the
session's, current or since revised) has only the turns after the entry that
summary ends at (`source.through`) summarized, folded into the current head
of its chain, and the new summary supersedes that head. The summary resumed
from is the newest of the session's that the head descends from, so a
summary written already superseded by a revision has its turns summarized
again. When the transcript no longer holds that entry, or the summary does
not name one, the whole session is summarized instead. A deleted summary is
not revived, and a head whose kind is no longer `summary` is left alone:
the session starts a new chain.

A summary is dated to the session's last entry, the end of what it covers.
A session with fewer than three prompts and no summary yet is trivial: no
model call. A failure that stops the run (quota, auth, unavailable,
timeout) raises claude.Abort, and nothing is written.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from bog import claude
from bog.mask import scrub
from bog.prompts import REGISTRY_FILE, bundled
from bog.store.files import Memory
from bog.store.store import STATE_DIR, Draft, Store
from bog.transcripts import (
    CHUNK_TOKEN_BUDGET,
    chunk,
    condense_turns,
    one_line,
    parse_time,
    read_entries,
    scan,
    user_turns,
)

PROMPT = "session-summary"
STORED, TRIVIAL, FAILED = "stored", "trivial", "failed"
# Fewer prompts than this, in a session with no summary yet, is not worth a model call.
MIN_USER_TURNS = 3
# The prompt asks for at most 250 words; this leaves room for a long Terms line.
MAX_SUMMARY_CHARS = 4000
# A chunk is up to 100k tokens: Haiku can take minutes over one.
MODEL_TIMEOUT_S = 600
TITLE_CHARS = 120
SUMMARY_CHARS = 300
FIELD_LABELS = ("Goal:", "Outcome:", "Decisions:", "Unfinished:", "Terms:")
GOAL, OUTCOME, TERMS = "Goal:", "Outcome:", "Terms:"
BULLET = "- "  # a continuation line under the label above it
# **Goal:** and **Goal**: become Goal:.
BOLD_LABEL_RE = re.compile(r"^(\s*)\*\*(" + "|".join(label[:-1] for label in FIELD_LABELS) + r")(?::\*\*|\*\*:)", re.M)
# An unclosed block runs to the end of its turn: what follows the tag was meant to be withheld.
PRIVATE_RE = re.compile(r"<private(?:\s[^>]*)?>.*?(?:</private\s*>|\Z)", re.I | re.S)
# The message's own section tags, as they could appear inside transcript text.
WRAPPER_TAG_RE = re.compile(r"<(/?(?:transcript|summary_of_earlier_part)\b)", re.I)
UNTITLED = "Session summary"

Clock = Callable[[], datetime]


@dataclass
class Outcome:
    status: str  # STORED, TRIVIAL or FAILED
    detail: str = ""
    memory: Memory | None = None
    calls: int = 0  # model calls made


def drop_private(text: str) -> str:
    return PRIVATE_RE.sub("", text)


def neutralize(text: str) -> str:
    """Keep text from opening or closing the message's sections."""
    return WRAPPER_TAG_RE.sub(r"&lt;\1", text)


def message(previous: str | None, text: str, part: int, parts: int) -> str:
    sections: list[str] = []
    if previous:
        sections.append(f"<summary_of_earlier_part>\n{neutralize(previous)}\n</summary_of_earlier_part>")
    sections.append(f'<transcript part="{part} of {parts}">\n{neutralize(text)}</transcript>')
    return "\n\n".join(sections) + "\n"


def parse(reply: str) -> str:
    """The reply as a summary, its labels plain; Invalid when it does not
    have the shape the prompt asks for."""
    text = reply.strip()
    if not text:
        raise claude.Invalid("empty summary")
    if len(text) > MAX_SUMMARY_CHARS:
        raise claude.Invalid(f"summary too long: {len(text)} > {MAX_SUMMARY_CHARS} characters")
    text = BOLD_LABEL_RE.sub(r"\1\2:", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines[0].startswith(GOAL):
        raise claude.Invalid(f"summary does not start with {GOAL}")
    for line in lines:
        if not line.startswith((*FIELD_LABELS, BULLET)):
            # Not quoted: the detail is kept in the sweep's state and log.
            raise claude.Invalid("summary has a line without a field label")
    if not any(line.startswith(TERMS) for line in lines):
        raise claude.Invalid(f"summary has no {TERMS} line")
    return "\n".join(lines)


def _field(body: str, label: str) -> str:
    for line in body.splitlines():
        if line.startswith(label):
            return line.removeprefix(label).strip()
    return ""


def previous_summary(store: Store, session: str) -> tuple[Memory, Memory | None] | None:
    """The current head of the session's summary chain, and the newest of
    the session's summaries that the head descends from, whose `through` its
    body covers. A revision through `bog update` drops `source.session`, so
    the chain is looked for among superseded memories too."""
    latest = next((m for m in store.history("summary") if m.source.get("session") == session), None)
    if latest is None:
        return None
    head = store.head(latest.id)
    if head.invalidated_at is not None or head.kind != "summary":
        return None
    ancestor: Memory | None = head
    seen: set[int] = set()
    while ancestor is not None and ancestor.id not in seen:
        if ancestor.source.get("session") == session:
            return head, ancestor
        seen.add(ancestor.id)
        ancestor = store.get(ancestor.supersedes[0]) if ancestor.supersedes else None
    return head, None


def summarize(
    store: Store,
    path: Path,
    scope: tuple[str, ...],
    model: str,
    clock: Clock,
    budget_tokens: int = CHUNK_TOKEN_BUDGET,
) -> Outcome:
    """The write takes its time from the clock: a session can grow while the model runs."""
    try:
        entries = read_entries(path)
    except OSError as e:
        return Outcome(FAILED, f"cannot read the transcript: {e}")
    info = scan(path, entries)
    previous = previous_summary(store, info.session_id)
    head, base = previous if previous is not None else (None, None)
    through = base.source.get("through") if base is not None else None
    fold = isinstance(through, str) and any(e.get("uuid") == through for e in entries)
    after = through if fold and isinstance(through, str) else None
    if not fold and user_turns(entries) < MIN_USER_TURNS:
        return Outcome(TRIVIAL, f"fewer than {MIN_USER_TURNS} prompts")
    turns = [t for t in (drop_private(turn) for turn in condense_turns(entries, after)) if t.strip()]
    if not turns or info.last_message_at is None:
        return Outcome(TRIVIAL, "no new turns")

    prompt = bundled(PROMPT, store.root / STATE_DIR / REGISTRY_FILE)
    running = head.body if fold and head is not None else None
    chunks = chunk(turns, budget_tokens)
    calls = 0
    for part, text in enumerate(chunks, 1):
        answer = claude.ask(prompt.text, message(running, text, part, len(chunks)), parse, model, MODEL_TIMEOUT_S)
        calls += len(answer.calls)
        if answer.status != claude.OK or answer.value is None:
            return Outcome(FAILED, answer.detail, calls=calls)
        running = answer.value
    assert running is not None  # chunks is non-empty

    # Masked before the title and the line are cut from it, so a cut cannot leave half a credential.
    body = scrub(running, store.never_store)
    goal = _field(body, GOAL)
    summary = " ".join(f for f in (goal, _field(body, OUTCOME)) if f)
    draft = Draft(
        kind="summary",
        title=one_line(goal, TITLE_CHARS) if goal else UNTITLED,
        summary=one_line(summary, SUMMARY_CHARS),
        body=body,
        scope=scope,
        created=parse_time(info.last_message_at),
        source={
            "type": "summary",
            "session": info.session_id,
            "through": info.last_message_uuid or "",
            "prompt": prompt.version,
        },
    )
    now = clock()
    memory = store.save(draft, now) if head is None else store.supersede(head.id, draft, now)
    return Outcome(STORED, memory=memory, calls=calls)
