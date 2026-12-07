"""`bog extract-history`: lessons from every interactive transcript and the
older sessions, extracted into the store in time order.

A unit is one span. A transcript's units are the spans the extractor would
read from the finished session, one after another from its watermark; an
older session's are its entries cut at `extract.span_chars`. Only
interactive transcripts count: every other is excluded and counted by
reason, and so is an older session whose id has a transcript, which the
transcript covers. A transcript's scope is its directory's, as the sweep
finds it; when the directory no longer exists, it is the recorded path as
`dir:~/<path>`. Config aliases are applied to every session's scope, so an
alias maps a moved directory to its repo.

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
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import cast

from bog import claude, extract, failures, older, state, sweep
from bog.config import Config
from bog.context import home_scope
from bog.extract import Drafts, Span
from bog.mask import scrub
from bog.scopes import fold
from bog.state import STATE_DIR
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
    """The transcript's repo and dir scopes, a moved directory's recorded
    path when the directory is gone, each through the config's aliases;
    None when git could not run to tell."""
    scope = sweep.scope_of(cwd, settings)
    if scope == () and cwd:
        place = Path(effective_cwd(cwd))
        moved = None if place.exists() else home_scope(place, settings.never_store)
        scope = (moved,) if moved else ()
    return None if scope is None else aliased(scope, settings)


def aliased(scope: Iterable[str], settings: Config) -> tuple[str, ...]:
    return tuple(dict.fromkeys(settings.aliases.get(fold(s), s) for s in scope))


def _dropped_prompts(entries: list[Entry]) -> int:
    kept = {id(e) for e in active(entries)}
    return sum(1 for e in entries if id(e) not in kept and prompt_text(e) is not None)


def _transcript_units(
    path: Path, store: Store, settings: Config, now: datetime, ends: set[str], listing: Listing
) -> None:
    try:
        entries = read_entries(path)
    except OSError:
        listing.exclude(TRANSCRIPTS, UNREADABLE)
        return
    info = scan(path, entries)
    reason = static_exclusion(info) or (None if state.safe_name(info.session_id) else NOT_A_SESSION)
    if reason is not None:
        listing.exclude(TRANSCRIPTS, reason)
        return
    sid = info.session_id
    scope = session_scope(info.cwd, settings)
    if scope is None:
        listing.exclude(TRANSCRIPTS, NO_GIT)
        return
    span_state = state.load_span(store.root, sid)
    last = next((cast(str, e["uuid"]) for e in reversed(entries) if isinstance(e.get("uuid"), str)), None)
    if span_state.parked and span_state.parked_at == last:
        listing.exclude(TRANSCRIPTS, PARKED)
        return
    if dropped := _dropped_prompts(entries):
        listing.dropped_prompts += dropped
        listing.dropped_files += 1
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


def _done_older(root: Path) -> set[tuple[str, str]]:
    path = root / STATE_DIR / DONE_FILE
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return set()
    done: set[tuple[str, str]] = set()
    for line in lines:
        try:
            value: object = json.loads(line)
        except ValueError:  # a line cut short by a crash
            continue
        fields = cast(dict[str, object], value) if isinstance(value, dict) else {}
        sid, end = fields.get("session"), fields.get("end")
        if isinstance(sid, str) and isinstance(end, str):
            done.add((sid, end))
    return done


def units(store: Store, settings: Config, now: datetime, projects: Path, sessions: list[older.Session]) -> Listing:
    """Every unit of both sources, done or not, in the order they run."""
    listing = Listing()
    held = extract.extracted_spans(store)
    ends = {end for _, end in held}
    paths = top_level_transcripts(projects)
    for path in paths:
        _transcript_units(path, store, settings, now, ends, listing)
    with_transcript = {p.stem for p in paths}
    # An older entry id is unique only within its session, so a held span counts by the pair.
    done = _done_older(store.root) | held
    rules = settings.extract
    for session in sessions:
        if session.id in with_transcript:
            listing.exclude(OLDER, HAS_TRANSCRIPT)
            continue
        scope = aliased(session.scope, settings)
        for span in older.spans(session, rules.skip_tools, rules.span_chars):
            listing.units.append(Unit(OLDER, session.id, span, scope, (session.id, span.end) in done))
    listing.units.sort(key=lambda u: u.key)
    return listing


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
) -> int:
    """The run's exit status: 1 when it was paused, stopped by an abort, or a unit failed.
    A malformed older-sessions file raises older.OlderFileError before anything else."""
    root, now = store.root, clock()
    sessions = [] if older_file is None else older.read(older_file, settings.never_store)
    until = failures.paused_until(root, now)
    if until is not None and not dry_run:
        print(f"bog: background work is paused until {until.isoformat()}", file=sys.stderr)
        return 1
    listing = units(store, settings, now, projects, sessions)
    if dry_run:
        if until is not None:
            print(f"background work is paused until {until.isoformat()}")
        report(listing)
        return 0
    return _Run(store, settings, clock, workers).run(listing.units, max_units)


class _Run:
    def __init__(self, store: Store, settings: Config, clock: Clock, workers: int) -> None:
        self.store, self.settings, self.clock, self.workers = store, settings, clock, workers
        self.prompt = extract.draft_prompt(store)
        self.waiting: set[str] = set()  # sessions whose later units wait for the next run
        self.last: Unit | None = None  # the last unit completed
        self.processed = self.written = self.failed = 0

    def run(self, listed: list[Unit], max_units: int | None) -> int:
        stream = [u for u in listed if not u.done or u.catch_up]
        counted = [0]
        for u in stream:
            counted.append(counted[-1] + (not u.done))
        drafts: dict[int, Future[Drafts]] = {}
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
        return 1 if self.failed else 0

    def _submit(self, pool: ThreadPoolExecutor, drafts: dict[int, Future[Drafts]], stream: list[Unit], i: int) -> None:
        unit = stream[i]
        if unit.done or not unit.span.items or unit.session in self.waiting:
            return
        known = extract.known_lines(self.store, unit.span)
        drafts[i] = pool.submit(extract.draft, unit.span, unit.scope, known, self.prompt, self.settings)

    def _drafts(self, unit: Unit, future: Future[Drafts] | None) -> Callable[[], Drafts]:
        if future is not None:
            return future.result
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
        out = self._transcript(unit, future) if unit.source == TRANSCRIPTS else self._older(unit, future)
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

    def _older(self, unit: Unit, future: Future[Drafts] | None) -> extract.Outcome:
        """As a transcript unit, without a watermark: a failed or timed-out
        unit is reported and tried again by the next run."""
        store, sid, span = self.store, unit.session, unit.span
        out = extract.Outcome(extract.NOTHING)
        try:
            planned = extract.reconciled(store, span, sid, unit.scope, self.settings, self._drafts(unit, future), out)
        except extract.Failed as e:
            out.made = e.made + out.made
            return self._older_failed(unit, out, e.detail)
        except claude.Abort as e:
            if e.status != claude.TIMEOUT:
                raise
            return self._older_failed(unit, out, f"{e.status}: {e.detail}")
        extract.write(store, f"{sid}:{span.end}", planned, out, self.clock)
        state.append_json_line(store.root / STATE_DIR / DONE_FILE, {"session": sid, "end": span.end})
        failures.succeed(store.root, extract.JOB, sid)
        return out

    def _older_failed(self, unit: Unit, out: extract.Outcome, detail: str) -> extract.Outcome:
        out.status, out.detail = extract.FAILED, scrub(detail, self.store.never_store)
        failures.record(self.store.root, extract.JOB, unit.session, out.detail, self.clock())
        return out
