"""bog's recall replayed on a recorded turn, one variant at a time: what each
arm would have delivered, and where in the transcript it would have landed.

Arms, as the hooks run them:
- session-start: the SessionStart block at the start of the segment the
  turn's prompt is in, timed from the segment's first entry with a time,
  and at every compaction inside the turn; model-free.
- sync: in sync mode, the model-free search on the prompt, delivered with it.
- worker: in worker mode, recall on the prompt and the recent turns, started
  at the prompt and landing at the first tool batch whose results came in at
  or after the prompt's time plus a latency: one draw per model call from
  the latency file's times for the variant's model.
- requery: in worker mode with requery_every set, recall again after every
  N-th batch, at most requery_max times a turn, landing at a later batch.

A worker or requery run that has not landed when its turn ends delivers at
the next prompt if it is done by then, as bog's inbox does; the next prompt
cancels it otherwise.

Every read is as of the time the arm runs, of the memories the adapter makes
available then. The worker and requery arms recall in the context at the
entry they run after (touched.Contexts): the session's own scopes and those
of the directories the transcript shows it working in by then, as the
recall worker reads them; session-start and sync use the session's own
scopes, as their hooks do.

What the session holds, and so recall leaves out before its cap: the bog
ids its transcript shows in context (its ledger's view) and what this
variant delivered earlier in the segment. Prior exposures are not
held: the ledger only reads bog ids, so a memory another system showed can
be delivered again, and the report counts it as a duplicate.

Before each turn the previous turn of the session is replayed, whether it
was sampled or not, so a turn's figures do not depend on the sample. What
that replay's background arms delivered in this turn's segment is held, and
its runs still running at its end deliver at this prompt; its runs are kept
for their failures but are not this turn's calls. Turns further back are not
replayed: a memory delivered two turns earlier can be delivered again. The
segment's SessionStart block is delivered for every turn in the segment,
since a live session holds it throughout.

The background arms deliver within the variant's cap per delivery and its
budget per turn, as the hooks' blocks do; session-start within its own limit.
Every run due at one point, at the prompt or at a batch, delivers in one
block, in the order the runs were done, as a hook delivers what it claims at
once; the block records the arm that found each memory.

Queries are recorded once per checkpoint, model and prompt version, and a
variant that differs only after the queries call reuses them: its latency
still counts the queries call it would have made.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

from bog import claude, render
from bog.config import Recall
from bog.eval import replay as r
from bog.eval.exposure import ExposureLog
from bog.eval.judge import context_started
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
    string,
    strings,
)
from bog.eval.results import (
    field as required,
)
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.ledger import ID_RE
from bog.prompts import REGISTRY_FILE, bundled
from bog.recall import QUERIES_PROMPT, Held, Request, recall, search
from bog.recall_worker import recent
from bog.session_start import session_start
from bog.store.files import Memory
from bog.store.store import STATE_DIR
from bog.transcripts import CHARS_PER_TOKEN, parse_time

ARM_SESSION_START, ARM_SYNC, ARM_WORKER, ARM_REQUERY = "session-start", "sync", "worker", "requery"
ARMS = (ARM_SESSION_START, ARM_SYNC, ARM_WORKER, ARM_REQUERY)
BACKGROUND_ARMS = (ARM_SYNC, ARM_WORKER, ARM_REQUERY)
OK, FAILED = claude.OK, claude.FAILED


@dataclass(frozen=True)
class Variant:
    name: str
    model: str
    recall: Recall
    session_start: bool = True  # off measures the background arms alone
    latency: str | None = None  # the latency file's content hash

    def describe(self) -> dict[str, object]:
        return {
            "model": self.model,
            "session_start": self.session_start,
            "latency": self.latency,
            **asdict(self.recall),
        }


# --- latency --------------------------------------------------------------------------


class Latency:
    """Model call times, in seconds, by model: JSON Lines of `model` and
    `seconds`."""

    def __init__(self, seconds: dict[str, list[float]]) -> None:
        self.seconds = seconds

    @classmethod
    def load(cls, path: Path) -> Latency:
        found: dict[str, list[float]] = defaultdict(list)
        with path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    raw: object = json.loads(line)
                    record = r.obj(raw)
                    model, seconds = record.get("model"), record.get("seconds")
                    if not isinstance(model, str) or not model:
                        raise ValueError("model must be a non-empty string")
                    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0:
                        raise ValueError("seconds must be a number of at least 0")
                except ValueError as e:
                    raise ValueError(f"{path}, line {number}: {e}") from None
                found[model].append(float(seconds))
        return cls(dict(found))

    def draw(self, model: str, calls: int, rng: random.Random) -> float:
        if calls == 0:
            return 0.0
        times = self.seconds.get(model)
        if not times:
            raise ValueError(f"the latency file has no times for model {model}")
        return sum(rng.choice(times) for _ in range(calls))


def seeded(seed: int, *parts: object) -> random.Random:
    """The same draws for the same turn and variant in every run."""
    digest = hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# --- records --------------------------------------------------------------------------


@dataclass
class Delivery:
    position: int  # the entry after which the block is in context
    ids: list[int]
    arms: list[str]  # the arm that found each memory: one block holds every run due at its point
    chars: int
    batch: int | None = None  # the batch it landed at

    @property
    def background(self) -> bool:
        return any(arm in BACKGROUND_ARMS for arm in self.arms)

    def arm_of(self, memory_id: int) -> str:
        return self.arms[self.ids.index(memory_id)]


@dataclass
class RecallRun:
    arm: str
    position: int  # the entry it ran after
    queries: list[str]
    found: list[int]
    calls: list[claude.Call]
    failures: list[str]
    reused_queries: bool
    latency: float  # seconds
    landed: int | None  # the delivery's position; None when it did not land in the turn


@dataclass
class InjectRecord:
    session: str
    turn: int
    variant: str
    settings: dict[str, object]
    status: str
    detail: str
    runs: list[RecallRun]
    deliveries: list[Delivery]
    at: str
    # The previous turn of the session, replayed: its runs, for the failures
    # that shaped what this turn holds, and its deliveries this turn holds.
    previous_runs: list[RecallRun] = field(default_factory=list[RecallRun])
    previous_deliveries: list[Delivery] = field(default_factory=list[Delivery])

    @property
    def key(self) -> tuple[str, int]:
        return (self.session, self.turn)

    @property
    def calls(self) -> list[claude.Call]:
        return [c for run in self.runs for c in run.calls]


def _delivery(raw: Json) -> Delivery:
    ids, arms = integers(raw, "ids") or [], strings(raw, "arms") or []
    if len(arms) != len(ids):
        raise Malformed("arms and ids differ in length")
    return Delivery(integer(raw, "position"), ids, arms, integer(raw, "chars"), optional_integer(raw, "batch"))


def _run(raw: Json) -> RecallRun:
    reused, latency = required(raw, "reused_queries"), required(raw, "latency")
    if not isinstance(reused, bool):
        raise Malformed("reused_queries is not true or false")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise Malformed("latency is not a number")
    return RecallRun(
        string(raw, "arm"),
        integer(raw, "position"),
        strings(raw, "queries") or [],
        integers(raw, "found") or [],
        calls_from(raw),
        strings(raw, "failures") or [],
        reused,
        float(latency),
        optional_integer(raw, "landed"),
    )


def inject_record(raw: Json) -> InjectRecord:
    settings = required(raw, "settings")
    if not isinstance(settings, dict):
        raise Malformed("settings is not an object")
    return InjectRecord(
        string(raw, "session"),
        integer(raw, "turn"),
        string(raw, "variant"),
        cast(dict[str, object], settings),
        string(raw, "status"),
        string(raw, "detail"),
        [_run(x) for x in objects(raw, "runs") or []],
        [_delivery(x) for x in objects(raw, "deliveries") or []],
        string(raw, "at"),
        [_run(x) for x in objects(raw, "previous_runs") or []],
        [_delivery(x) for x in objects(raw, "previous_deliveries") or []],
    )


def inject_results(path: Path) -> Results[InjectRecord, tuple[str, int]]:
    return Results(path, inject_record, lambda rec: rec.key)


@dataclass
class QueriesRecord:
    session: str
    turn: int
    position: int
    model: str
    prompt_version: str
    queries: list[str]

    @property
    def key(self) -> tuple[str, int, int, str, str]:
        return (self.session, self.turn, self.position, self.model, self.prompt_version)


def _queries_record(raw: Json) -> QueriesRecord:
    return QueriesRecord(
        string(raw, "session"),
        integer(raw, "turn"),
        integer(raw, "position"),
        string(raw, "model"),
        string(raw, "prompt_version"),
        strings(raw, "queries") or [],
    )


QueriesKey = tuple[str, int, int, str, str]


def queries_results(path: Path) -> Results[QueriesRecord, QueriesKey]:
    return Results(path, _queries_record, lambda rec: rec.key)


# --- the replay -----------------------------------------------------------------------


def entry_time(session: r.Session, position: int) -> datetime:
    return parse_time(r.text_of(session.entries[position].get("timestamp")))


def opening_time(session: r.Session, position: int) -> datetime:
    """The time of the first entry at or after position that has one:
    bookkeeping entries such as permission-mode carry none."""
    stamped = next(k for k in range(position, len(session.entries)) if session.entries[k].get("timestamp"))
    return entry_time(session, stamped)


Pending = tuple[RecallRun, list[Memory]]  # a run that has not landed, and what it found
Candidate = tuple[Memory, str]  # a memory to deliver, and the arm that found it


@dataclass
class Replayed:
    runs: list[RecallRun]
    deliveries: list[Delivery]
    unlanded: list[Pending]


@dataclass
class Replay:
    """One session's recall under one variant, a turn at a time."""

    adapter: Adapter
    contexts: Contexts
    session: r.Session
    log: ExposureLog
    variant: Variant
    latency: Latency
    queries: Results[QueriesRecord, QueriesKey]
    seed: int

    def held(self, position: int, earlier: Sequence[Delivery] = ()) -> set[int]:
        """The ledger's view at position: bog ids in context, and what earlier
        delivered up to position in its segment."""
        segment = self.session.segment_at(position)
        same = [d for d in earlier if d.position <= position and self.session.segment_at(d.position) == segment]
        return self.log.in_context(position, priors=False) | {i for d in same for i in d.ids}

    def available(self, at: datetime) -> Callable[[Memory], bool]:
        return self.adapter.available(self.session.session_id, at)

    def recall_held(self, position: int, earlier: Sequence[Delivery]) -> Held:
        """What recall leaves out before its cap, as the hooks pass the ledger in."""
        held = frozenset(self.held(position, earlier))
        return Held(held, self.session.session_id, context_started(self.session, position))

    def start_block(self, position: int) -> Delivery:
        at = opening_time(self.session, position)
        text = session_start(
            self.adapter.store,
            self.contexts.own,
            at,
            frozenset(self.held(position)),
            at=at,
            available=self.available(at),
        )
        ids = [int(m) for m in ID_RE.findall(text.encode())]
        unique = list(dict.fromkeys(ids))
        return Delivery(position, unique, [ARM_SESSION_START] * len(unique), len(text))

    def _recall(
        self, arm: str, turn: r.Turn, position: int, earlier: Sequence[Delivery]
    ) -> tuple[RecallRun, list[Memory]]:
        at = entry_time(self.session, position)
        requery = arm == ARM_REQUERY
        request = Request(turn.prompt, recent(self.session.entries[: position + 1], turn.prompt, requery))
        settings = self.variant.recall
        registry = self.adapter.store.root / STATE_DIR / REGISTRY_FILE
        cached: QueriesRecord | None = None
        key: QueriesKey | None = None
        if settings.queries:
            version = bundled(QUERIES_PROMPT, registry).version
            key = (self.session.session_id, turn.index, position, self.variant.model, version)
            cached = self.queries.get(key)
        found = recall(
            self.adapter.store,
            request,
            self.contexts.at(position),
            settings,
            self.variant.model,
            self.recall_held(position, earlier),
            at=at,
            available=self.available(at),
            queries=None if cached is None else cached.queries,
        )
        queries_failed = any(f.startswith(QUERIES_PROMPT) for f in found.failures)
        if key is not None and cached is None and not queries_failed:
            self.queries.append(QueriesRecord(*key, found.queries))
        calls = len(found.calls) + (1 if cached is not None else 0)
        rng = seeded(self.seed, self.session.session_id, turn.index, position, self.variant.name)
        run = RecallRun(
            arm,
            position,
            found.queries,
            [m.id for m in found.memories],
            found.calls,
            found.failures,
            cached is not None,
            self.latency.draw(self.variant.model, calls, rng),
            None,
        )
        return run, found.memories

    def _deliver(
        self,
        candidates: Sequence[Candidate],
        position: int,
        room: int,
        cap: int,
        earlier: Sequence[Delivery],
        batch: int | None,
    ) -> Delivery | None:
        """One block of what every run due at position found, as a hook
        delivers its candidates."""
        held = self.held(position, earlier)
        at = entry_time(self.session, position)
        block = render.Block((None,), max(0, room))
        shown: list[int] = []
        arms: list[str] = []
        for m, arm in candidates:
            if len(shown) >= cap:
                break
            if m.id not in held and m.id not in shown and block.add(None, render.line(m, at)):
                shown.append(m.id)
                arms.append(arm)
        return Delivery(position, shown, arms, len(block.text()), batch) if shown else None

    def _ready(self, run: RecallRun) -> datetime:
        return entry_time(self.session, run.position) + timedelta(seconds=run.latency)

    def _requery_due(self, turn: r.Turn, batches: int, requeries: int) -> bool:
        """After the batches-th batch, as PostToolBatch decides: only a
        worker turn with a prompt has a request to run again."""
        settings = self.variant.recall
        every = settings.requery_every
        if settings.mode != "worker" or not turn.prompt.strip() or every is None:
            return False
        return batches % every == 0 and requeries < settings.requery_max

    def _replay(self, turn: r.Turn, held: Sequence[Delivery], carried: Sequence[Pending]) -> Replayed:
        """The turn's arms, holding what held delivered, with the carried
        runs delivered at the prompt, as UserPromptSubmit delivers an earlier
        turn's inbox."""
        settings = self.variant.recall
        budget = int(settings.budget_tokens * CHARS_PER_TOKEN)
        deliveries: list[Delivery] = []
        opening = self.session.segments[turn.segment].position
        starts = [opening, *(g.position for g in self.session.segments if turn.start < g.position < turn.end)]
        for position in starts if self.variant.session_start else []:
            block = self.start_block(position)
            if block.ids:
                deliveries.append(block)
        runs: list[RecallRun] = []
        pending: list[tuple[RecallRun, list[Memory], int]] = []  # run, memories, the batch it ran after
        used = 0
        prompt_time = entry_time(self.session, turn.start)
        due: list[Candidate] = []
        if settings.mode == "sync":
            memories = search(
                self.adapter.store,
                turn.prompt,
                self.contexts.own,
                settings,
                self.recall_held(turn.start, [*held, *deliveries]),
                at=prompt_time,
                available=self.available(prompt_time),
            )
            due += [(m, ARM_SYNC) for m in memories]
        for run, memories in carried:
            run.landed = turn.start
            due += [(m, run.arm) for m in memories]
        found = self._deliver(due, turn.start, budget, settings.cap, [*held, *deliveries], None)
        if found is not None:
            deliveries.append(found)
            used += found.chars
        if settings.mode != "sync" and turn.prompt.strip():
            run, memories = self._recall(ARM_WORKER, turn, turn.start, [*held, *deliveries])
            runs.append(run)
            pending.append((run, memories, -1))
        batches = [b for b in turn.batches if b.done is not None]
        requeries = 0
        for count, b in enumerate(batches, 1):
            done = b.done
            assert done is not None
            now = entry_time(self.session, done)
            ready = [p for p in pending if b.index > p[2] and now >= self._ready(p[0])]
            due = []
            for p in sorted(ready, key=lambda p: self._ready(p[0])):
                pending.remove(p)
                p[0].landed = done
                due += [(m, p[0].arm) for m in p[1]]
            found = self._deliver(due, done, budget - used, settings.cap, [*held, *deliveries], b.index)
            if found is not None:
                deliveries.append(found)
                used += found.chars
            if self._requery_due(turn, count, requeries):
                requeries += 1
                run, memories = self._recall(ARM_REQUERY, turn, done, [*held, *deliveries])
                runs.append(run)
                pending.append((run, memories, b.index))
        return Replayed(runs, deliveries, [(run, memories) for run, memories, _ in pending])

    def turn(self, turn: r.Turn) -> InjectRecord:
        previous_runs: list[RecallRun] = []
        held: list[Delivery] = []
        carried: list[Pending] = []
        if turn.index > 0:
            before = self._replay(self.session.turns[turn.index - 1], (), ())
            previous_runs = before.runs
            segment = self.session.segment_at(turn.start)
            held = [d for d in before.deliveries if d.background and self.session.segment_at(d.position) == segment]
            prompt_time = entry_time(self.session, turn.start)
            ready = [(run, memories) for run, memories in before.unlanded if self._ready(run) <= prompt_time]
            carried = sorted(ready, key=lambda pending: self._ready(pending[0]))
        now = self._replay(turn, held, carried)
        failures = [f for run in [*previous_runs, *now.runs] for f in run.failures]
        return InjectRecord(
            self.session.session_id,
            turn.index,
            self.variant.name,
            self.variant.describe(),
            FAILED if failures else OK,
            "; ".join(failures),
            now.runs,
            now.deliveries,
            datetime.now(UTC).strftime(TIME_FORMAT),
            previous_runs,
            held,
        )


def background_tokens(record: InjectRecord) -> float:
    return sum(d.chars for d in record.deliveries if d.background) / CHARS_PER_TOKEN


def in_time(session: r.Session, turn: r.Turn, position: int, earliest: int | str | None) -> bool:
    """Whether a block in context after the entry at position came in time
    for a memory's earliest useful step: for the turn's start, by the prompt;
    for a step, before the step's call, in the call's segment, since a
    compaction replaces the context that held the block."""
    if earliest is None:
        return False
    if isinstance(earliest, str):
        return position <= turn.start and session.segment_at(position) == turn.segment
    call = turn.steps[earliest]
    return position < call.position and session.segment_at(position) == call.segment
