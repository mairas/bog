"""The sweep: a summary for every quiet, changed interactive session.

`python -m bog.sweep --root <store> --transcripts <dir>`, started detached by
the SessionStart and Stop hooks at most once per `sweep.every_minutes`. One
sweep runs at a time: a second exits when it cannot take the flock, which a
killed sweep does not leave behind. A sweep does nothing while background
work is paused.

A session is eligible when it is interactive, quiet (no entry for
`sweep.quiet_minutes`), its last message is no earlier than the watermark
start (`sweep.since`; unset, the time of the sweep's first run) and it has
changed since the sweep last handled it. Eligible sessions go oldest last
message first, at most `sweep.cap` of them through the summarizer per run,
so a backlog drains over several runs. A session whose directory names no
repo or dir scope is skipped; one whose scope git could not tell is left for
the next run.

A failed attempt, a summary the store refuses to write included, backs
off, an hour doubled each time, and the fifth parks the session until its
transcript grows, with a failure the user sees. Any other error ends the
run, is recorded under the sweep's own unit and counts against no session.
A quota, auth or unavailable abort stops the run and pauses background work
without counting an attempt against the session. A timeout does the same
the first time; every later timeout of the session, until its transcript
changes, counts as a failed attempt instead, so one oversized session
pauses background work once, not at every attempt.

With live capture on (`extract.live`), the sweep then extracts quiet
sessions' unextracted spans, oldest last message first, at most
`sweep.cap` sessions per run: interactive sessions only, as the history run
decides, whose last message is no earlier than the watermark start, quiet
for `extract.quiet_minutes`, and not already extracted through their last
message, nor parked until their transcript grows. Each session's spans go
through the extractor one after another.
A failed span is recorded for the user until the session's next success;
an abort is recorded against the session and stops the run and pauses
background work. Nothing is extracted while a rebuild of the extracted
layer is in progress.

The state (`state/sweep.json`) is rewritten after each session, so a killed
run loses at most the session in progress; it holds no model output. The
first run's time is kept apart, in `state/sweep-watermark.json`, written
once and never rewritten, so clearing or losing the state does not move the
watermark start past sessions not yet summarized. Each
session handled is appended to `log/sweep.jsonl`. Writes, backoff and
pauses take the time they happen, not the run's start: a session can be
resumed while the run is under way.

Before any of that, at most once a day and even while background work is
paused, the sweep applies retention (`bog.retention`): it prunes closed
sessions' state, judging which sessions are open from Claude Code's
instance files beside the transcript root, and trims the logs. The stamp in
`state/retention.json` is written before it runs, so a failed pass is
tried again the next day; the failure is recorded under the retention job
and the sweep's own work goes on. An instance check that fails is recorded
the same way, as bog not being able to tell which sessions are open; the
next pass that completes clears it. A config that cannot be read is left to
the sweep's own failure, and retention runs once it is fixed.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import cast

from bog import claude, config, extract, failures, retention, running, summarize
from bog.context import detect
from bog.mask import scrub
from bog.scopes import DIR_PREFIX, REPO_PREFIX
from bog.state import (
    LOG_DIR,
    PRIVATE_FILE,
    STATE_DIR,
    append_json_line,
    load_span,
    private_dir,
    read_json,
    rebuilding,
    safe_name,
    write_json,
)
from bog.store.store import Store, StoreError
from bog.transcripts import Info, list_transcripts, parse_time, static_exclusion

JOB = "summary"
# The failure unit of what stops a whole run; a session's own failures are under its id.
RUN_UNIT = "sweep"
STATE_FILE = "sweep.json"
WATERMARK_FILE = "sweep-watermark.json"
LOCK_FILE = "sweep.lock"
SWEEP_LOG = "sweep.jsonl"
PRIVATE_UMASK = 0o077
MAX_ATTEMPTS = 5
BACKOFF_BASE = timedelta(hours=1)  # doubled after each failed attempt
# Timeouts since the transcript changed before one counts as a failed attempt rather than a run-stopping abort.
TIMEOUTS_BEFORE_FAILED = 2
RETENTION_JOB = "retention"
RETENTION_STAMP = "retention.json"
RETENTION_EVERY = timedelta(days=1)
# Claude Code's instance files, beside its transcript root.
INSTANCES_DIR = "sessions"
NO_SCOPE = "no-scope"
NO_GIT = "git did not run"
ELIGIBLE = "eligible"
SKIPPED = "skipped"


class BadState(Exception):
    pass


@dataclass
class Entry:
    """What the sweep knows of one session."""

    handled_through: datetime | None = None  # the last message summarized, found trivial or skipped
    skipped: str | None = None
    attempts: int = 0
    failed_through: datetime | None = None  # the last message when it last failed
    next_attempt_at: datetime | None = None
    parked: bool = False
    error: str | None = None
    timeouts: int = 0  # since the transcript last changed


@dataclass
class State:
    sessions: dict[str, Entry] = field(default_factory=dict[str, Entry])


@dataclass
class Report:
    summarized: int = 0
    calls: int = 0  # sessions given to the summarizer
    left: int = 0  # eligible sessions not handled
    extracted: int = 0  # sessions given to the extractor
    stopped: str | None = None  # why the run ended early


TIME_FIELDS = ("handled_through", "failed_through", "next_attempt_at")


def _time(value: object, name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise BadState(f"{name} is not a time")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise BadState(f"{name} is not a time: {value}") from None


def _entry(sid: str, value: object) -> Entry:
    if not isinstance(value, dict):
        raise BadState(f"session {sid} is not an object")
    data = cast(dict[str, object], value)
    entry = Entry()
    for name in TIME_FIELDS:
        setattr(entry, name, _time(data.get(name), f"{sid}.{name}"))
    skipped, error = data.get("skipped"), data.get("error")
    attempts, timeouts, parked = data.get("attempts", 0), data.get("timeouts", 0), data.get("parked", False)
    if not (isinstance(skipped, str | None) and isinstance(error, str | None)):
        raise BadState(f"session {sid} has a malformed reason")
    if not (isinstance(attempts, int) and isinstance(timeouts, int) and isinstance(parked, bool)):
        raise BadState(f"session {sid} has malformed counts")
    entry.skipped, entry.error, entry.attempts, entry.timeouts, entry.parked = (
        skipped, error, attempts, timeouts, parked
    )  # fmt: skip
    return entry


def load_state(root: Path) -> State:
    """The sweep's state; BadState when the file exists but cannot be used."""
    path = root / STATE_DIR / STATE_FILE
    if not path.exists():
        return State()
    data = read_json(path)
    if data is None:
        raise BadState(f"the sweep state {path} is not a JSON object")
    sessions = data.get("sessions", {})
    if not isinstance(sessions, dict):
        raise BadState(f"the sweep state {path} has no sessions object")
    try:
        entries = {str(k): _entry(str(k), v) for k, v in cast(dict[str, object], sessions).items()}
    except BadState as e:
        raise BadState(f"the sweep state {path}: {e}") from None
    return State(entries)


def save_state(root: Path, state: State) -> None:
    def plain(entry: Entry) -> dict[str, object]:
        data = asdict(entry)
        for name in TIME_FIELDS:
            value = getattr(entry, name)
            data[name] = None if value is None else value.isoformat()
        return {k: v for k, v in data.items() if v not in (None, 0, False)}

    write_json(root / STATE_DIR / STATE_FILE, {"sessions": {sid: plain(e) for sid, e in state.sessions.items()}})


def load_watermark(root: Path) -> datetime | None:
    """The sweep's first run; None before it, BadState when the file exists but cannot be used."""
    path = root / STATE_DIR / WATERMARK_FILE
    if not path.exists():
        return None
    data = read_json(path)
    try:
        started = None if data is None else _time(data.get("started"), "started")
    except BadState as e:
        raise BadState(f"the sweep watermark {path}: {e}") from None
    if started is None:
        raise BadState(f"the sweep watermark {path} holds no start time")
    return started


def _watermark(root: Path, now: datetime) -> datetime:
    started = load_watermark(root)
    if started is None:
        started = now
        write_json(root / STATE_DIR / WATERMARK_FILE, {"started": now.isoformat()})
    return started


def parked(root: Path) -> list[tuple[str, Entry]]:
    return [(sid, e) for sid, e in load_state(root).sessions.items() if e.parked]


def scope_of(cwd: str | None, settings: config.Config) -> tuple[str, ...] | None:
    """The repo and dir scopes of the session's directory, a deleted
    worktree's being its repo's; None when git could not run to tell."""
    if not cwd:
        return ()
    context = detect(cwd, settings)
    if context.git_unavailable:
        return None
    return tuple(s for s in context.scopes if s.startswith((REPO_PREFIX, DIR_PREFIX)))


def _restart_if_changed(entry: Entry, last: datetime) -> None:
    """A failed or parked session whose transcript moved on since starts over."""
    if entry.failed_through is not None and last > entry.failed_through:
        entry.attempts, entry.timeouts, entry.parked = 0, 0, False
        entry.failed_through = entry.next_attempt_at = entry.error = None


def _due(entry: Entry, now: datetime) -> bool:
    return not entry.parked and (entry.next_attempt_at is None or now >= entry.next_attempt_at)


def _handled(last: datetime, skipped: str | None = None) -> Entry:
    return Entry(handled_through=last, skipped=skipped)


def _fail(root: Path, sid: str, entry: Entry, last: datetime, detail: str, now: datetime) -> str:
    entry.attempts += 1
    entry.failed_through, entry.error = last, detail
    entry.next_attempt_at = now + BACKOFF_BASE * 2 ** (entry.attempts - 1)
    if entry.attempts >= MAX_ATTEMPTS:
        entry.parked = True
        failures.record(root, JOB, sid, f"parked after {entry.attempts} attempts: {detail}", now)
        return f"parked after {entry.attempts} attempts"
    return f"attempt {entry.attempts} of {MAX_ATTEMPTS}"


def run(
    root: Path,
    transcripts: Path,
    clock: summarize.Clock,
    starts: running.Starts = running.checked_process_starts,
) -> Report | None:
    """None when another sweep holds the lock."""
    fd = os.open(private_dir(root / STATE_DIR) / LOCK_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        _retain(root, transcripts.parent / INSTANCES_DIR, clock(), starts)
        return _run(root, transcripts, clock)
    finally:
        os.close(fd)


def _retain(root: Path, instances: Path, now: datetime, starts: running.Starts) -> None:
    """Retention, when a day has passed since it last ran; a failure is recorded, not raised."""
    stamp = root / STATE_DIR / RETENTION_STAMP
    last = (read_json(stamp) or {}).get("at")
    try:
        due = not isinstance(last, str) or now - datetime.fromisoformat(last) >= RETENTION_EVERY
    except (ValueError, TypeError):
        due = True
    if not due:
        return
    try:
        settings = config.load(root / config.CONFIG_FILE).retention
    except config.ConfigError:
        return  # the sweep records it, and retention runs once the config is fixed
    write_json(stamp, {"at": now.isoformat()})
    try:
        retention.trim_logs(root, now, timedelta(days=settings.log_days))
        retention.prune_sessions(root, instances, now, timedelta(hours=settings.session_hours), starts)
    except (running.InstancesUnreadable, running.ProcessTableUnreadable) as e:
        detail = f"bog cannot tell which sessions are open, so pruning has stopped: {e}"
        failures.record(root, RETENTION_JOB, RUN_UNIT, detail, now, _never_store(root))
        return
    except Exception as e:
        detail = f"retention error: {type(e).__name__}: {e}"
        failures.record(root, RETENTION_JOB, RUN_UNIT, detail, now, _never_store(root))
        return
    failures.succeed(root, RETENTION_JOB, RUN_UNIT)


def _run(root: Path, transcripts: Path, clock: summarize.Clock) -> Report:
    now = clock()
    report = Report()
    if failures.paused_until(root, now) is not None:
        report.stopped = "paused"
        return report
    settings = config.load(root / config.CONFIG_FILE)
    state = load_state(root)
    since = settings.sweep.since or _watermark(root, now)
    quiet = timedelta(minutes=settings.sweep.quiet_minutes)

    def done_through(sid: str) -> datetime | None:
        entry = state.sessions.get(sid)
        return entry.handled_through if entry is not None else None

    listing = list_transcripts(transcripts, now, quiet, done_through, resolve=lambda _sid, cwd: cwd)
    queue: list[tuple[Info, datetime, Entry]] = []
    for info, status, _ in listing:
        if status != ELIGIBLE or info.last_message_at is None:
            continue
        last = parse_time(info.last_message_at)
        if last < since:
            continue
        entry = state.sessions.get(info.session_id, Entry())
        _restart_if_changed(entry, last)
        if _due(entry, now):
            queue.append((info, last, entry))
    report.left = len(queue)

    def log(sid: str, outcome: str, detail: str = "") -> None:
        line = {"at": clock().isoformat(), "session": sid, "outcome": outcome, "detail": detail}
        append_json_line(root / LOG_DIR / SWEEP_LOG, line)

    with Store(root, settings.never_store) as store:
        for info, last, entry in queue:
            if report.calls >= settings.sweep.cap:
                break
            sid = info.session_id
            scope = scope_of(info.cwd, settings)
            if scope is None:
                log(sid, SKIPPED, NO_GIT)
                continue
            if not scope:
                state.sessions[sid] = _handled(last, NO_SCOPE)
                save_state(root, state)
                report.left -= 1
                log(sid, SKIPPED, NO_SCOPE)
                continue
            report.calls += 1
            try:
                out = summarize.summarize(store, info.path, scope, settings.models.summary, clock)
            except claude.Abort as e:
                detail = scrub(f"{e.status}: {e.detail}", settings.never_store)
                if e.status == claude.TIMEOUT:
                    entry.timeouts += 1
                    entry.failed_through = last
                    state.sessions[sid] = entry
                    if entry.timeouts >= TIMEOUTS_BEFORE_FAILED:
                        progress = _fail(root, sid, entry, last, detail, clock())
                        save_state(root, state)
                        report.left -= 1
                        log(sid, summarize.FAILED, f"{progress}: {detail}")
                        continue
                    save_state(root, state)
                failures.record(root, JOB, RUN_UNIT, detail, clock())
                failures.pause(root, clock(), e.detail)
                log(sid, "stopped", detail)
                report.stopped = detail
                return report
            except StoreError as e:
                # The store refused this session's summary: the sessions queued behind it still run.
                out = summarize.Outcome(summarize.FAILED, f"{type(e).__name__}: {e}")
            if out.status == summarize.FAILED:
                detail = scrub(out.detail, settings.never_store)
                state.sessions[sid] = entry
                progress = _fail(root, sid, entry, last, detail, clock())
                log(sid, out.status, f"{progress}: {detail}")
            else:
                state.sessions[sid] = _handled(last)
                failures.succeed(root, JOB, sid)
                if out.status == summarize.STORED:
                    report.summarized += 1
                log(sid, out.status, out.detail)
            save_state(root, state)
            report.left -= 1
        if settings.extract.live and not _extract_quiet(
            store, settings, [i for i, _, _ in listing], since, clock, report, log
        ):
            return report
    failures.succeed(root, JOB, RUN_UNIT)
    return report


def _extract_quiet(
    store: Store,
    settings: config.Config,
    listing: list[Info],
    since: datetime,
    clock: summarize.Clock,
    report: Report,
    log: Callable[[str, str, str], None],
) -> bool:
    """Extract the quiet sessions' spans, oldest first; False when an abort stopped the run."""
    from bog.history import session_scope

    root, now = store.root, clock()
    quiet = timedelta(minutes=settings.extract.quiet_minutes)
    for info in listing:
        if report.extracted >= settings.sweep.cap or rebuilding(root) is not None:
            break
        sid = info.session_id
        if static_exclusion(info) is not None or safe_name(sid) is None:
            continue
        last = parse_time(cast(str, info.last_message_at))
        span = load_span(root, sid)
        if last < since or now - last < quiet or span.through == info.last_message_uuid:
            continue
        if span.parked and span.parked_at == info.last_uuid:
            continue
        scope = session_scope(info.cwd, settings)
        if scope is None:
            log(sid, f"{extract.JOB} {SKIPPED}", NO_GIT)
            continue
        report.extracted += 1
        try:
            for out in extract.extract_all(store, info.path, scope, settings, clock, complete=True):
                extract.record_failure(store, sid, out, clock())
                log(sid, f"{extract.JOB} {out.status}", out.detail)
        except claude.Abort as e:
            report.stopped = extract.stopped(store, sid, e, clock())
            log(sid, "stopped", report.stopped)
            return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    os.umask(PRIVATE_UMASK)
    p = argparse.ArgumentParser(prog="bog.sweep", description="Summarize quiet, changed sessions.")
    p.add_argument("--root", type=Path, required=True, help="the store")
    p.add_argument("--transcripts", type=Path, required=True, help="Claude Code's transcript root")
    args = p.parse_args(argv)
    root: Path = args.root
    try:
        run(root, args.transcripts, partial(datetime.now, UTC))
    except Exception as e:
        detail = f"sweep error: {type(e).__name__}: {e}"
        failures.record(root, JOB, RUN_UNIT, detail, datetime.now(UTC), _never_store(root))
        return 1
    return 0


def _never_store(root: Path) -> tuple[re.Pattern[str], ...]:
    """Best effort: none when the config cannot be read, since the error may be the config's own."""
    try:
        return config.load(root / config.CONFIG_FILE).never_store
    except config.ConfigError:
        return ()


if __name__ == "__main__":
    sys.exit(main())
