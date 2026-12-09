"""`bog extract-history`: lessons from every interactive transcript and the
older sessions, extracted into the store in time order.

A unit is one span. A transcript's units are the spans the extractor would
read from the finished session, one after another from its watermark; an
older session's are its entries cut at `extract.span_chars`. Only
interactive transcripts count: every other is excluded and counted by
reason, and so is an older session whose id has a transcript, which the
transcript covers. A transcript's scope is its directory's, as the sweep
finds it; when the directory no longer exists, it is the recorded path as
`dir:~/<path>`, which `bog rescope` moves to the project's current scope.

Units run in order of their last entry's time, ties broken by session and
end, because each reconcile searches the store as of its span's end. Draft
calls run ahead in a bounded pool; reconciles and writes run one unit at a
time, in order. A transcript unit moves its session's watermark, a unit
with no lessons included; an older unit is recorded as done in
`state/extract-history-older.jsonl`. A unit is done when its session's
watermark is at or past it, when the store holds a span ending at it, or
when the done file holds it, so a rerun skips it and writes nothing twice.
A span counts as done once any of its lessons is stored, so an interrupt
between two of a unit's writes loses the rest of that unit's lessons.

An abort stops the run, pauses background work, and names the last unit
completed; a run refuses to start while background work is paused. A unit
that fails is reported and its session's later units wait for the next run.
`--max-units` stops after that many units, and `--dry-run` counts the units
by source and makes no call and writes nothing.

`--rebuild` re-extracts the extracted layer as a new generation: it marks
the rebuild in progress at a raised generation (bog.state) before it lists
the layer, so a live span written before the mark is listed and one
settling after it writes nothing, then
writes the rebuild's plan to `state/extract-rebuild-plan.json`; while the
mark stays every run continues the rebuild at that generation. A mark with
no plan file, a listing that did not finish, is listed afresh at the
marked generation, and refuses without an older-sessions file holding the
older sessions the mark records as given at the start; an unreadable plan
file stops the run. The plan fixes what the
rebuild re-extracts: every transcript through its last entry at the start,
read from the session's start whatever its watermark, and every older
session, each cut into spans in the same order. Every later run cuts the
same spans from the plan, so turns added since are left to the plain run
and live extraction. A run continuing a plan with older sessions refuses
without an older-sessions file holding them. A planned transcript that is
gone, excluded or no longer holds its planned last entry is dropped from
the rebuild, keeping what the rebuild redid: its lessons of this generation
stay current, its earlier lessons from spans ending no later than the last
unit finished for it are retired, and the rest stay current and count as
kept. The done file records each unit's end time for this, and the drop's
retiring comes before the shortened plan is saved, so a stop between them
repeats the drop. `bog extract` refuses
while a rebuild is in progress, so only the rebuild writes its generation. A unit
is done when `state/extract-rebuild-done.jsonl` holds it under the
generation, or when the store holds a memory of the generation from that
span. A rebuild unit of either source fails as an older unit does, and a
transcript unit moves its session's watermark only forward, under the
session's claim. Reconcile searches leave out the earlier generations'
memories of the sessions the rebuild re-extracts; every other memory stays
in view. Once a session's last unit is done, its earlier generations'
memories, current or superseded, are retired (`Store.retire`); a run that
starts retires every session already done, so a crash before a retire
costs nothing. Extracted memories of a session the rebuild does not
re-extract, its transcript deleted or its older session not in the file,
keep their generation and stay current. A run reports how many memories it
retired and how many it keeps, and names each dropped transcript; once no
unit is left the mark and the plan are removed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import cast

from bog import claude, extract, failures, older, state, sweep
from bog.config import Config
from bog.context import ProjectScopes, home_scope
from bog.extract import Drafts, Span
from bog.mask import scrub
from bog.state import STATE_DIR
from bog.store.files import KINDS
from bog.store.store import Store
from bog.transcripts import (
    Entry,
    active,
    effective_cwd,
    prompt_text,
    read_entries,
    scan,
    static_exclusion,
    top_level_transcripts,
)

TRANSCRIPTS, OLDER = "transcripts", "older sessions"
DONE_FILE = "extract-history-older.jsonl"
REBUILD_DONE_FILE = "extract-rebuild-done.jsonl"
REBUILD_PLAN_FILE = "extract-rebuild-plan.json"
# Why a planned transcript is dropped from a rebuild, beside the exclusion reasons.
GONE, REWRITTEN = "gone", "rewritten"
DROP_REASONS = {
    GONE: "its transcript is gone",
    REWRITTEN: "its transcript no longer holds the entry the rebuild planned to end at",
}
DEFAULT_WORKERS = 4
# The failure unit of what stops a whole run.
RUN_UNIT = "history"
UNREADABLE, NOT_A_SESSION, NO_GIT, PARKED, HAS_TRANSCRIPT = (
    "unreadable",
    "not-a-session-id",
    "git-unavailable",
    "parked",
    "has-a-transcript",
)
CLAIMED, MOVED = "claimed", "moved"

Clock = Callable[[], datetime]


@dataclass
class Unit:
    source: str
    session: str
    span: Span
    scope: tuple[str, ...]
    done: bool = False
    # Done, but its session's watermark is not yet past it: the run only moves the watermark.
    catch_up: bool = False
    # A transcript's: the watermark the unit starts after, and the transcript's last entry.
    after: str | None = None
    last: str | None = None
    # A rebuild's transcript unit: each entry's place in the transcript, to move the watermark only forward.
    positions: Mapping[str, int] | None = None

    @property
    def key(self) -> tuple[datetime, str, str]:
        return (self.span.end_at, self.session, self.span.end)

    @property
    def name(self) -> str:
        return f"{self.session} through {self.span.end}"


@dataclass
class Listing:
    units: list[Unit] = field(default_factory=list[Unit])
    excluded: dict[str, Counter[str]] = field(default_factory=dict[str, Counter[str]])
    dropped_prompts: int = 0  # prompts in transcripts that the chain reader leaves out
    dropped_files: int = 0

    def exclude(self, source: str, reason: str) -> None:
        self.excluded.setdefault(source, Counter[str]())[reason] += 1


def session_scope(cwd: str | None, settings: Config) -> tuple[str, ...] | None:
    """The transcript's repo and dir scopes, or a moved directory's recorded
    path when the directory is gone; None when git could not run to tell."""
    scope = sweep.scope_of(cwd, settings)
    if scope == () and cwd:
        place = Path(effective_cwd(cwd))
        moved = None if place.exists() else home_scope(place, settings.never_store)
        scope = (moved,) if moved else ()
    return scope


def _dropped_prompts(entries: list[Entry]) -> int:
    kept = {id(e) for e in active(entries)}
    return sum(1 for e in entries if id(e) not in kept and prompt_text(e) is not None)


Source = tuple[str, list[Entry], tuple[str, ...]]


def _source(path: Path, settings: Config) -> Source | str:
    """The transcript's session, entries and scope, or the reason it is excluded."""
    try:
        entries = read_entries(path)
    except OSError:
        return UNREADABLE
    info = scan(path, entries)
    reason = static_exclusion(info) or (None if state.safe_name(info.session_id) else NOT_A_SESSION)
    if reason is not None:
        return reason
    scope = session_scope(info.cwd, settings)
    return NO_GIT if scope is None else (info.session_id, entries, scope)


def _count_dropped(entries: list[Entry], listing: Listing) -> None:
    if dropped := _dropped_prompts(entries):
        listing.dropped_prompts += dropped
        listing.dropped_files += 1


def _transcript_units(
    path: Path, store: Store, settings: Config, now: datetime, ends: set[str], listing: Listing
) -> None:
    found = _source(path, settings)
    if isinstance(found, str):
        listing.exclude(TRANSCRIPTS, found)
        return
    sid, entries, scope = found
    span_state = state.load_span(store.root, sid)
    last = next((cast(str, e["uuid"]) for e in reversed(entries) if isinstance(e.get("uuid"), str)), None)
    if span_state.parked and span_state.parked_at == last:
        listing.exclude(TRANSCRIPTS, PARKED)
        return
    _count_dropped(entries, listing)
    after = span_state.through
    if after is not None:
        position = {cast(str, e["uuid"]): i for i, e in enumerate(entries) if isinstance(e.get("uuid"), str)}
        for span in extract.spans(entries, None, now, settings):
            if position.get(span.end, len(entries)) <= position.get(after, -1):
                listing.units.append(Unit(TRANSCRIPTS, sid, span, scope, done=True))
    while (span := extract.finished_span(entries, after, now, settings)).entries and span.end != after:
        done = extract.done_through(span, ends)
        if done is not None:
            # Written but the watermark not moved: the unit only moves it.
            through = [cast(str, e["uuid"]) for e in span.entries].index(done) + 1
            span = Span(span.entries[:through], [], set(), False)
        caught = done is not None
        listing.units.append(Unit(TRANSCRIPTS, sid, span, scope, caught, caught, after, last))
        after = span.end


def _records(path: Path, generation: int | None) -> list[dict[str, object]]:
    """A done file's records; with a generation, only those of that generation."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    records: list[dict[str, object]] = []
    for line in lines:
        try:
            value: object = json.loads(line)
        except ValueError:  # a line cut short by a crash
            continue
        fields = cast(dict[str, object], value) if isinstance(value, dict) else {}
        if generation is None or fields.get("generation") == generation:
            records.append(fields)
    return records


def _done(path: Path, generation: int | None = None) -> set[tuple[str, str]]:
    """The (session, end) pairs a done file holds; with a generation, only those of that generation."""
    done: set[tuple[str, str]] = set()
    for fields in _records(path, generation):
        sid, end = fields.get("session"), fields.get("end")
        if isinstance(sid, str) and isinstance(end, str):
            done.add((sid, end))
    return done


def _redone(path: Path, generation: int) -> dict[str | None, datetime]:
    """Each session's latest unit end that the rebuild done file holds for the generation."""
    until: dict[str | None, datetime] = {}
    for fields in _records(path, generation):
        sid, end_at = fields.get("session"), fields.get("end_at")
        if not isinstance(sid, str) or not isinstance(end_at, str):
            continue
        try:
            at = datetime.fromisoformat(end_at)
        except ValueError:
            continue
        until[sid] = max(at, until.get(sid, at))
    return until


def _older_units(
    listing: Listing,
    sessions: list[older.Session],
    with_transcript: set[str],
    done: set[tuple[str | None, str]],
    settings: Config,
) -> None:
    rules = settings.extract
    for session in sessions:
        if session.id in with_transcript:
            listing.exclude(OLDER, HAS_TRANSCRIPT)
            continue
        for span in older.spans(session, rules.skip_tools, rules.span_chars):
            listing.units.append(Unit(OLDER, session.id, span, session.scope, (session.id, span.end) in done))


def units(store: Store, settings: Config, now: datetime, projects: Path, sessions: list[older.Session]) -> Listing:
    """Every unit of both sources, done or not, in the order they run."""
    listing = Listing()
    held = extract.extracted_spans(store)
    ends = {end for _, end in held}
    paths = top_level_transcripts(projects)
    for path in paths:
        _transcript_units(path, store, settings, now, ends, listing)
    # An older entry id is unique only within its session, so a held span counts by the pair.
    done = _done(store.root / STATE_DIR / DONE_FILE) | held
    _older_units(listing, sessions, {p.stem for p in paths}, done, settings)
    listing.units.sort(key=lambda u: u.key)
    return listing


# --- the rebuild's units and layers -------------------------------------------


@dataclass
class Layer:
    """The extracted layer as a rebuild at `generation` sees it."""

    generation: int
    held: set[tuple[str | None, str]]  # the spans the generation holds memories from
    earlier: dict[str | None, list[int]]  # earlier generations' memories, by session
    created: dict[int, datetime]  # the earlier memories' span ends
    redone: dict[str | None, datetime]  # each session's latest span end the generation holds a memory from


def _generation_of(value: object) -> int:
    return int(value) if isinstance(value, str) and value.isascii() and value.isdigit() else state.FIRST_GENERATION


def layer(store: Store, generation: int) -> Layer:
    found = Layer(generation, set(), {}, {}, {})
    for kind in KINDS:
        for memory in store.history(kind):
            if memory.layer != extract.EXTRACTED_LAYER:
                continue
            session, end = memory.source.get("session"), memory.source.get("span_end")
            sid = session if isinstance(session, str) else None
            if _generation_of(memory.source.get("generation")) < generation:
                found.earlier.setdefault(sid, []).append(memory.id)
                found.created[memory.id] = memory.created
                continue
            found.redone[sid] = max(memory.created, found.redone.get(sid, memory.created))
            if isinstance(end, str):
                found.held.add((sid, end))
    return found


@dataclass
class RebuildPlan:
    """What a rebuild re-extracts, fixed when it starts: each transcript
    through its last entry then, and the older sessions."""

    transcripts: dict[str, str]
    older: list[str]


def load_plan(root: Path) -> RebuildPlan | None:
    data = state.read_json(root / STATE_DIR / REBUILD_PLAN_FILE) or {}
    transcripts, sessions = data.get("transcripts"), data.get("older")
    if not isinstance(transcripts, dict) or not isinstance(sessions, list):
        return None
    pairs = cast(dict[object, object], transcripts).items()
    named = [s for s in cast(list[object], sessions) if isinstance(s, str)]
    return RebuildPlan({k: v for k, v in pairs if isinstance(k, str) and isinstance(v, str)}, named)


def save_plan(root: Path, plan: RebuildPlan) -> None:
    state.write_json(root / STATE_DIR / REBUILD_PLAN_FILE, {"transcripts": plan.transcripts, "older": plan.older})


def _through(entries: list[Entry], last: str) -> list[Entry] | None:
    """The entries up to the last copy of `last`; None when the transcript no longer holds it."""
    at = max((i for i, e in enumerate(entries) if e.get("uuid") == last), default=None)
    return None if at is None else entries[: at + 1]


@dataclass
class RebuildListing:
    listing: Listing
    layer: Layer
    plan: RebuildPlan
    dropped: dict[str, str]  # planned transcripts left out of the rebuild, and why
    redone: dict[str | None, datetime]  # each session's latest unit end the done file holds


def rebuild_units(
    store: Store,
    settings: Config,
    now: datetime,
    projects: Path,
    sessions: list[older.Session],
    generation: int,
    plan: RebuildPlan | None,
) -> RebuildListing:
    """Every unit a rebuild at `generation` re-extracts, done or not, in the
    order they run. Without a plan, every transcript through its last entry
    and every older session, and the plan that fixes them; with one, only
    what it names, each transcript cut through its recorded last entry, so a
    turn added since is left to the plain run. A planned transcript that is
    gone, excluded or rewritten is dropped. A planned older session missing
    from `sessions` raises MissingOlder."""
    listing = Listing()
    found = layer(store, generation)
    done = _done(store.root / STATE_DIR / REBUILD_DONE_FILE, generation) | found.held
    paths = {p.stem: p for p in top_level_transcripts(projects)}
    planned = RebuildPlan({}, []) if plan is None else plan
    dropped: dict[str, str] = {}
    for stem, path in paths.items() if plan is None else ((s, paths.get(s)) for s in plan.transcripts):
        source = GONE if path is None else _source(path, settings)
        if isinstance(source, str):
            if plan is None:
                listing.exclude(TRANSCRIPTS, source)
            else:
                dropped[stem] = source
            continue
        sid, entries, scope = source
        last = next((cast(str, e["uuid"]) for e in reversed(entries) if isinstance(e.get("uuid"), str)), None)
        kept = None if last is None else _through(entries, planned.transcripts.get(sid, last))
        if kept is None:
            if plan is not None:
                dropped[stem] = REWRITTEN
            continue
        _count_dropped(kept, listing)
        positions = {cast(str, e["uuid"]): i for i, e in enumerate(kept) if isinstance(e.get("uuid"), str)}
        spans = extract.spans(kept, None, now, settings)
        for span in spans:
            listing.units.append(Unit(TRANSCRIPTS, sid, span, scope, (sid, span.end) in done, positions=positions))
        if plan is None and spans and last is not None:
            planned.transcripts[sid] = last
    if plan is None:
        _older_units(listing, sessions, set(paths), done, settings)
        planned.older = list(dict.fromkeys(u.session for u in listing.units if u.source == OLDER))
    else:
        missing = set(plan.older) - {s.id for s in sessions}
        if missing:
            raise MissingOlder(sorted(missing))
        _older_units(listing, [s for s in sessions if s.id in plan.older], set(), done, settings)
    listing.units.sort(key=lambda u: u.key)
    for sid in dropped:
        del planned.transcripts[sid]
    redone = _redone(store.root / STATE_DIR / REBUILD_DONE_FILE, generation)
    return RebuildListing(listing, found, planned, dropped, redone)


class MissingOlder(Exception):
    """A rebuild planned with older sessions, continued without a file that holds them."""

    def __init__(self, sessions: list[str]) -> None:
        super().__init__(", ".join(sessions))
        self.sessions = sessions


@dataclass
class Rebuilding:
    """A rebuild's run: what each session still has to do, and what it retires."""

    generation: int
    pending: Counter[str]  # units not yet done, by session
    earlier: dict[str, list[int]]  # the memories each re-extracted session's done units retire
    kept: int  # earlier generations' memories of sessions not re-extracted
    # Earlier memories of the transcripts dropped from the rebuild that it redid:
    # each span ending no later than the last unit it finished for the session.
    dropping: list[int]
    retired: int = 0

    @classmethod
    def of(cls, rebuild: RebuildListing) -> Rebuilding:
        planned = {*rebuild.plan.transcripts, *rebuild.plan.older}
        found = rebuild.layer
        earlier = {sid: ids for sid, ids in found.earlier.items() if sid in planned}
        dropping: list[int] = []
        for sid in rebuild.dropped:
            until = max(filter(None, (found.redone.get(sid), rebuild.redone.get(sid))), default=None)
            if until is not None:
                dropping += [i for i in found.earlier.get(sid, []) if found.created[i] <= until]
        kept = sum(len(ids) for sid, ids in found.earlier.items() if sid not in earlier) - len(dropping)
        pending = Counter(u.session for u in rebuild.listing.units if not u.done)
        return cls(found.generation, pending, earlier, kept, dropping)

    @property
    def hidden(self) -> frozenset[int]:
        return frozenset(i for ids in self.earlier.values() for i in ids)

    @property
    def to_retire(self) -> int:
        return len(self.hidden) + len(self.dropping)

    def retire_dropped(self, store: Store) -> None:
        self.retired += store.retire(self.dropping)
        self.dropping = []

    def retire_done(self, store: Store) -> None:
        for sid in [sid for sid in self.earlier if not self.pending[sid]]:
            self.retired += store.retire(self.earlier.pop(sid))


# --- the dry run --------------------------------------------------------------


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def report(listing: Listing) -> None:
    for source in (TRANSCRIPTS, OLDER):
        mine = [u for u in listing.units if u.source == source]
        pending = [u for u in mine if not u.done]
        sessions = len({u.session for u in pending})
        when = f", {pending[0].span.end_at.isoformat()} to {pending[-1].span.end_at.isoformat()}" if pending else ""
        chars = sum(u.span.chars for u in pending)
        print(
            f"{source}: {len(pending)} pending, {len(mine) - len(pending)} done, {_plural(sessions, 'session')}"
            f"{when}, {chars} characters"
        )
        excluded = listing.excluded.get(source)
        if excluded:
            reasons = ", ".join(f"{reason} {n}" for reason, n in sorted(excluded.items()))
            print(f"{source} excluded: {reasons}")
    print(f"{TRANSCRIPTS}: {listing.dropped_prompts} prompts off the read chain, in {listing.dropped_files} files")


# --- the run ------------------------------------------------------------------


def run(
    store: Store,
    settings: Config,
    clock: Clock,
    *,
    projects: Path,
    older_file: Path | None = None,
    workers: int = DEFAULT_WORKERS,
    max_units: int | None = None,
    dry_run: bool = False,
    rebuild: bool = False,
) -> int:
    """The run's exit status: 1 when it was paused, stopped by an abort, or a unit failed.
    A malformed older-sessions file raises older.OlderFileError before anything else.
    `rebuild` starts a rebuild unless one is in progress; one in progress is continued either way."""
    root, now = store.root, clock()
    sessions = [] if older_file is None else older.read(older_file, settings.never_store)
    until = failures.paused_until(root, now)
    if until is not None and not dry_run:
        print(f"bog: background work is paused until {until.isoformat()}", file=sys.stderr)
        return 1
    if until is not None:
        print(f"background work is paused until {until.isoformat()}")
    marked = state.rebuilding(root)
    if marked is None and not rebuild:
        listing = units(store, settings, now, projects, sessions)
        if dry_run:
            report(listing)
            return 0
        return _Run(store, settings, clock, workers).run(listing.units, max_units)
    plan = None if marked is None else load_plan(root)
    if marked is not None and plan is None and (root / STATE_DIR / REBUILD_PLAN_FILE).exists():
        print(f"bog: the rebuild's plan is unreadable: {root / STATE_DIR / REBUILD_PLAN_FILE}", file=sys.stderr)
        return 1
    if marked is None and not dry_run:
        # Marked before the layer is listed, so a live span settling meanwhile is refused
        # rather than written under a generation the rebuild would not retire.
        state.start_rebuild(root, now, tuple(s.id for s in sessions))
    generation = state.generation(root) + (1 if marked is None and dry_run else 0)
    try:
        if marked is not None and plan is None:
            # A listing that stopped before its plan was saved is listed again from the same older sessions.
            missing = set(marked.older) - {s.id for s in sessions}
            if missing:
                raise MissingOlder(sorted(missing))
        listed = rebuild_units(store, settings, now, projects, sessions, generation, plan)
    except MissingOlder as e:
        print(
            f"bog: the rebuild of generation {generation} re-extracts older sessions:"
            f" run it with an --older file holding {', '.join(e.sessions)}",
            file=sys.stderr,
        )
        return 1
    if marked is not None:
        print(f"rebuild: generation {generation} {'in progress' if dry_run else 'continuing'}")
    elif dry_run:
        print(f"rebuild: generation {generation} would start")
    else:
        print(f"rebuild: generation {generation} started")
    if plan is None and not dry_run:
        save_plan(root, listed.plan)
    for sid, reason in listed.dropped.items():
        why = DROP_REASONS.get(reason, f"its transcript is excluded: {reason}")
        print(f"rebuild: {'would drop' if dry_run else 'dropped'} {sid}: {why}")
    rebuilding = Rebuilding.of(listed)
    if dry_run:
        report(listed.listing)
        print(f"rebuild: would retire {rebuilding.to_retire}, keep {rebuilding.kept} whose source is gone")
        return 0
    if listed.dropped:
        # Retired before the plan forgets the sessions, so a stop between the two repeats the drop.
        rebuilding.retire_dropped(store)
        save_plan(root, listed.plan)
    return _Run(store, settings, clock, workers, rebuilding).run(listed.listing.units, max_units)


class _Run:
    def __init__(
        self, store: Store, settings: Config, clock: Clock, workers: int, rebuilding: Rebuilding | None = None
    ) -> None:
        self.store, self.settings, self.clock, self.workers = store, settings, clock, workers
        self.rebuilding = rebuilding
        self.hidden = frozenset[int]() if rebuilding is None else rebuilding.hidden
        self.prompt = extract.draft_prompt(store)
        self.projects = ProjectScopes(settings)  # the run's: each directory resolved once
        self.waiting: set[str] = set()  # sessions whose later units wait for the next run
        self.last: Unit | None = None  # the last unit completed
        self.processed = self.written = self.failed = 0

    def run(self, listed: list[Unit], max_units: int | None) -> int:
        stream = [u for u in listed if not u.done or u.catch_up]
        counted = [0]
        for u in stream:
            counted.append(counted[-1] + (not u.done))
        drafts: dict[int, Future[Drafts]] = {}
        if self.rebuilding is not None:
            self.rebuilding.retire_done(self.store)
        pool = ThreadPoolExecutor(max_workers=self.workers)
        ahead = 0
        try:
            for i, unit in enumerate(stream):
                if max_units is not None and not unit.done and self.processed >= max_units:
                    print(f"stopped after {max_units} units (--max-units); run again to go on")
                    break
                ahead = max(ahead, i)
                budget = None if max_units is None else counted[i] + max_units - self.processed
                while ahead < len(stream) and len(drafts) < self.workers:
                    if budget is not None and counted[ahead + 1] > budget:
                        break
                    self._submit(pool, drafts, stream, ahead)
                    ahead += 1
                future = drafts.pop(i, None)
                if unit.session in self.waiting:
                    if future is not None:
                        future.cancel()
                    continue
                self._unit(unit, future)
        except claude.Abort as e:
            return self._stopped(e)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        failures.succeed(self.store.root, extract.JOB, RUN_UNIT)
        print(f"{_plural(self.processed, 'unit')}: {self.written} memories written, {self.failed} failed")
        if self.rebuilding is not None:
            self._rebuilt(self.rebuilding)
        return 1 if self.failed else 0

    def _rebuilt(self, rebuilding: Rebuilding) -> None:
        print(f"rebuild: retired {rebuilding.retired}, kept {rebuilding.kept} whose source is gone")
        if not any(rebuilding.pending.values()):
            state.finish_rebuild(self.store.root)
            (self.store.root / STATE_DIR / REBUILD_PLAN_FILE).unlink(missing_ok=True)
            print(f"rebuild: generation {rebuilding.generation} finished")

    def _submit(self, pool: ThreadPoolExecutor, drafts: dict[int, Future[Drafts]], stream: list[Unit], i: int) -> None:
        unit = stream[i]
        if unit.done or not unit.span.items or unit.session in self.waiting:
            return
        extract.touch(unit.span, self.projects, self.settings.extract.skip_tools)
        known = extract.known_lines(self.store, unit.span)
        drafts[i] = pool.submit(extract.draft, unit.span, unit.scope, known, self.prompt, self.settings)

    def _drafts(self, unit: Unit, future: Future[Drafts] | None) -> Callable[[], Drafts]:
        if future is not None:
            return future.result
        extract.touch(unit.span, self.projects, self.settings.extract.skip_tools)
        known = extract.known_lines(self.store, unit.span)
        return lambda: extract.draft(unit.span, unit.scope, known, self.prompt, self.settings)

    def _stopped(self, e: claude.Abort) -> int:
        root, never_store = self.store.root, self.settings.never_store
        detail = scrub(f"{e.status}: {e.detail}", never_store)
        failures.record(root, extract.JOB, RUN_UNIT, detail, self.clock())
        until = failures.pause(root, self.clock(), e.detail)
        last = "none" if self.last is None else f"{self.last.source} {self.last.name}"
        print(f"bog: stopped: {detail}", file=sys.stderr)
        print(f"bog: background work is paused until {until.isoformat()}", file=sys.stderr)
        print(f"bog: last unit completed: {last}", file=sys.stderr)
        return 1

    def _unit(self, unit: Unit, future: Future[Drafts] | None) -> None:
        if self.rebuilding is not None:
            out = self._rebuild(unit, future, self.rebuilding)
        elif unit.source == TRANSCRIPTS:
            out = self._transcript(unit, future)
        else:
            out = self._settled(unit, future, self._older_done)
        if out is None:
            return
        self.processed += 1
        self.written += len(out.written)
        if out.status == extract.FAILED:
            self.failed += 1
            self.waiting.add(unit.session)
        else:
            self.last = unit
        print(
            f"{unit.span.end_at.isoformat()}\t{unit.source}\t{unit.name}\t{out.status}\t"
            f"{len(out.written)} written\t{out.duplicates} duplicates\t{out.calls} calls"
            + (f"\t{out.detail}" if out.detail else "")
        )
        if self.rebuilding is not None and out.status != extract.FAILED:
            self.rebuilding.pending[unit.session] -= 1
            self.rebuilding.retire_done(self.store)

    def _transcript(self, unit: Unit, future: Future[Drafts] | None) -> extract.Outcome | None:
        """None for a unit that only moves the watermark, or one left for the next run."""
        root, sid = self.store.root, unit.session
        with state.claim(root, sid) as held:
            span_state = state.load_span(root, sid)
            if not held or span_state.through != unit.after:
                # Another worker has the session, or moved it since the listing.
                self.waiting.add(sid)
                print(f"{unit.source}\t{unit.name}\t{CLAIMED if not held else MOVED}")
                return None
            if unit.done:
                state.save_span(root, sid, state.SpanState(through=unit.span.end))
                return None
            if span_state.parked:
                span_state = state.SpanState(through=span_state.through)
            return extract.settle(
                self.store,
                sid,
                unit.span,
                unit.last,
                span_state,
                unit.scope,
                self.settings,
                self.clock,
                self._drafts(unit, future),
            )

    def _rebuild(self, unit: Unit, future: Future[Drafts] | None, rebuilding: Rebuilding) -> extract.Outcome | None:
        """None for a transcript unit whose session another worker holds: it waits for the next run."""

        def done(unit: Unit) -> None:
            record = {
                "generation": rebuilding.generation,
                "session": unit.session,
                "end": unit.span.end,
                "end_at": unit.span.end_at.isoformat(),
            }
            state.append_json_line(self.store.root / STATE_DIR / REBUILD_DONE_FILE, record)

        if unit.source == OLDER:
            return self._settled(unit, future, done)
        root, sid = self.store.root, unit.session
        with state.claim(root, sid) as held:
            if not held:
                self.waiting.add(sid)
                print(f"{unit.source}\t{unit.name}\t{CLAIMED}")
                return None
            out = self._settled(unit, future, done)
            if out.status != extract.FAILED:
                self._forward(unit)
            return out

    def _forward(self, unit: Unit) -> None:
        """Move the session's watermark to the unit's end, unless it is already there or past it."""
        root, sid, positions = self.store.root, unit.session, unit.positions or {}
        through = state.load_span(root, sid).through
        if positions[unit.span.end] > (-1 if through is None else positions.get(through, -1)):
            state.save_span(root, sid, state.SpanState(through=unit.span.end))

    def _older_done(self, unit: Unit) -> None:
        state.append_json_line(self.store.root / STATE_DIR / DONE_FILE, {"session": unit.session, "end": unit.span.end})

    def _settled(self, unit: Unit, future: Future[Drafts] | None, done: Callable[[Unit], None]) -> extract.Outcome:
        """Reconciled and written without a watermark, then recorded by `done`:
        a failed or timed-out unit is reported and tried again by the next run."""
        store, sid, span = self.store, unit.session, unit.span
        out = extract.Outcome(extract.NOTHING)
        drafts = self._drafts(unit, future)
        try:
            planned = extract.reconciled(store, span, sid, unit.scope, self.settings, drafts, out, self.hidden)
        except extract.Failed as e:
            out.made = e.made + out.made
            return self._older_failed(unit, out, e.detail)
        except claude.Abort as e:
            if e.status != claude.TIMEOUT:
                raise
            return self._older_failed(unit, out, f"{e.status}: {e.detail}")
        extract.write(store, f"{sid}:{span.end}", planned, out, self.clock)
        done(unit)
        failures.succeed(store.root, extract.JOB, sid)
        return out

    def _older_failed(self, unit: Unit, out: extract.Outcome, detail: str) -> extract.Outcome:
        out.status, out.detail = extract.FAILED, scrub(detail, self.store.never_store)
        failures.record(self.store.root, extract.JOB, unit.session, out.detail, self.clock())
        return out
