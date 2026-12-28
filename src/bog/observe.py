"""The read model behind `bog serve`: the sessions, one session's feed, one
memory's view and a search, from the injection log, the transcripts and the
store. It writes nothing; the index cache is the one file a read may touch.

Times go out as ISO timestamps in UTC; the page computes ages. Stored text
went through the write-path filters when it was written; transcript text is
masked here and the user's never-store patterns withheld.

One `Observer` serves a process's requests from several threads. It keeps a
transcript's opening lines for the life of the process, each session's
parsed calls (read from where the last read stopped, under a lock per
session), the injection log read the same way, and the store's version and
retired memories from the last reconcile, which runs at most every
`RECONCILE_EVERY_S`.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from bog import running, transcripts
from bog.entrypoints import is_interactive
from bog.injection_log import INJECTION_LOG
from bog.mask import withhold
from bog.state import LOG_DIR
from bog.store.files import Memory, format_time
from bog.store.index import SEARCH_LIMIT
from bog.store.store import Store, Stored, StoreError, Version
from bog.transcripts import (
    ACTIVE_WINDOW,
    AGENT_PREFIX,
    FIRST_PROMPT_MAX_CHARS,
    META_SUFFIX,
    SAVE,
    SUBAGENTS_DIR,
    TARGET_MAX_CHARS,
    TRANSCRIPT_SUFFIX,
    BogCall,
    Info,
    SessionCalls,
    TranscriptCalls,
    one_line,
)

__all__ = ["SEARCH_LIMIT"]

RECONCILE_EVERY_S = 2.0
PAGE_SIZE = 50
PATH_MAX_CHARS = 500
REASON_MAX_CHARS = 160  # about one line of the feed

AUTO, EXPLICIT, CAPTURED = "auto", "explicit", "captured"
SAVED, EXTRACTED, SUMMARY = "saved", "extracted", "summary"
EVENTS = {"SessionStart": "session-start", "UserPromptSubmit": "prompt", "PostToolBatch": "tools"}
SESSION_START = "SessionStart"
DONE, WAITING, NO_RESULT, ERROR = "done", "waiting", "no-result", "error"
NOTHING_DELIVERED, NOT_ACTIVE = "nothing-delivered", "not-active"
MISSING = "missing"


# --- what the page gets --------------------------------------------------------------


@dataclass(frozen=True)
class MemoryLine:
    """A memory in a feed entry or a search; all but the id None when the store lacks it."""

    id: int
    status: str  # current, superseded, retired or missing
    kind: str | None = None
    title: str | None = None
    summary: str | None = None
    body: str | None = None
    created: str | None = None


@dataclass(frozen=True)
class FeedEntry:
    """A recall or a capture. `key` names it across polls; `state` is done,
    waiting (no result yet, its transcript written lately), no-result or error,
    with `reason` saying why when the result said. `agent_type` is set on an
    auto-recall delivered to a subagent."""

    key: str
    at: str
    badge: str  # auto, explicit or captured
    action: str  # session-start, prompt, tools; search, get, transcripts, save; saved, extracted, summary
    argument: str | None
    latency_ms: int | None
    state: str
    memories: tuple[MemoryLine, ...]
    type: str = "entry"
    agent_type: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class RunView:
    """A subagent run, at its start, with the recalls and saves it made and
    the auto-recalls it was given, in time order."""

    key: str
    agent_type: str | None
    description: str | None
    started: str | None
    ended: str | None
    running: bool
    entries: tuple[FeedEntry, ...]
    type: str = "run"


Item = FeedEntry | RunView


@dataclass(frozen=True)
class Header:
    session: str
    repo: str | None
    cwd: str | None
    branch: str | None
    first_prompt: str | None
    started: str | None
    last_active: str | None
    auto_runs: int
    auto_subagent_runs: int  # of the runs, those delivered to a subagent
    auto_delivered: int
    transcript: bool  # False: explicit recalls, saves and runs are not known
    running: str | None  # busy or idle while a Claude Code instance holds the session
    sees_instances: bool  # False: `running` is unknown, so recent activity stands in for it


@dataclass(frozen=True)
class Feed:
    header: Header
    items: tuple[Item, ...]


@dataclass(frozen=True)
class Counts:
    recalls: int
    captured: int
    runs: int


@dataclass(frozen=True)
class SessionRow:
    """`counts` is None until the session's transcript has been parsed;
    `label` is nothing-delivered when bog's hooks ran and it recalled and
    captured nothing, not-active when no hook ran in a session that started
    after hooks first logged empty runs."""

    session: str
    repo: str | None
    cwd: str | None
    branch: str | None
    first_prompt: str | None
    started: str | None
    last_active: str
    transcript: bool
    counts: Counts | None
    label: str | None
    running: str | None  # busy or idle while a Claude Code instance holds the session


class ProjectsUnreadable(Exception):
    """The projects directory, missing or refused, so no session can be listed."""

    def __init__(self, projects: str, reason: str) -> None:
        super().__init__(f"{projects}: {reason}")
        self.projects = projects  # home shortened to ~
        self.reason = reason


@dataclass(frozen=True)
class SessionPage:
    rows: tuple[SessionRow, ...]
    total: int
    offset: int
    projects: str  # the directory read, home shortened to ~
    sees_instances: bool  # False: no row's `running` is known, so recent activity stands in for it


@dataclass(frozen=True)
class Delivery:
    session: str
    at: str
    event: str
    agent_type: str | None  # set for a delivery to a subagent


@dataclass(frozen=True)
class ChainLink:
    id: int
    title: str
    created: str
    status: str


@dataclass(frozen=True)
class MemoryView:
    id: int
    kind: str
    layer: str
    title: str
    summary: str
    body: str
    scope: tuple[str, ...]
    tags: tuple[str, ...]
    checkpoint: str
    created: str
    written_at: str
    invalidated_at: str | None
    status: str
    supersedes: tuple[int, ...]
    superseded_by: int | None
    contradicts: tuple[int, ...]
    source: dict[str, str | list[str]]
    captured_from: str | None
    chain: tuple[ChainLink, ...] | None  # None: the chain loops
    delivered: tuple[Delivery, ...]


@dataclass(frozen=True)
class SearchResult:
    query: str
    hits: tuple[MemoryLine, ...]
    limit: int


# --- what the observer keeps ------------------------------------------------------------


@dataclass(frozen=True)
class _Named:
    """A transcript's name, from its opening lines, masked and withheld."""

    interactive: bool
    final: bool  # read far enough that a longer file would not change it
    size: int
    repo: str | None = None
    cwd: str | None = None
    branch: str | None = None
    first_prompt: str | None = None
    started: datetime | None = None

    def matches(self, query: str) -> bool:
        return any(query in (text or "").casefold() for text in (self.repo, self.cwd, self.first_prompt))


@dataclass(frozen=True)
class _Listed:
    session: str
    path: Path
    mtime_ns: int
    size: int
    name: _Named


@dataclass(frozen=True)
class _LogLine:
    n: int
    at: datetime
    session: str
    event: str
    ids: tuple[int, ...]
    hook_ms: int | None
    since_prompt_ms: int | None
    agent: str | None = None  # the subagent delivered to
    agent_type: str | None = None


@dataclass
class _Log:
    """The injection log, read from where the last read stopped."""

    identity: tuple[int, int] | None = None  # the device and inode of the file read
    offset: int = 0
    n: int = 0
    by_session: dict[str, list[_LogLine]] = field(default_factory=dict[str, list[_LogLine]])
    by_memory: dict[int, list[_LogLine]] = field(default_factory=dict[int, list[_LogLine]])
    first_empty: datetime | None = None

    def update(self, path: Path, size: int) -> None:
        """Read what was appended up to `size`."""
        if size > self.offset:
            with path.open("rb") as f:
                f.seek(self.offset)
                data = f.read(size - self.offset)
            end = data.rfind(b"\n") + 1
            for raw in data[:end].splitlines():
                self.n += 1
                if (line := _log_line(self.n, raw)) is not None:
                    self._add(line)
            self.offset += end

    def _add(self, line: _LogLine) -> None:
        self.by_session.setdefault(line.session, []).append(line)
        for memory_id in dict.fromkeys(line.ids):
            self.by_memory.setdefault(memory_id, []).append(line)
        if not line.ids and (self.first_empty is None or line.at < self.first_empty):
            self.first_empty = line.at


def _log_line(n: int, raw: bytes) -> _LogLine | None:
    try:
        value: object = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    fields = cast(dict[str, object], value)
    at, session, event, ids = fields.get("at"), fields.get("session"), fields.get("event"), fields.get("ids")
    if not (isinstance(at, str) and isinstance(session, str) and isinstance(event, str) and isinstance(ids, list)):
        return None
    try:
        when = transcripts.parse_time(at)
    except ValueError:
        return None
    found = tuple(i for i in cast(list[object], ids) if isinstance(i, int))
    return _LogLine(
        n,
        when,
        session,
        event,
        found,
        _int(fields.get("hook_ms")),
        _int(fields.get("since_prompt_ms")),
        _str(fields.get("agent")),
        _str(fields.get("agent_type")),
    )


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass
class _Parsed:
    """One session's calls and runs, read under its own lock."""

    calls: SessionCalls
    lock: threading.Lock = field(default_factory=threading.Lock)
    read_at: tuple[int, int] | None = None  # the main transcript's size and mtime when last read
    counted: tuple[int, int, int] | None = None  # explicit recalls, saves and runs, set together


class _Worker:
    """One daemon thread running queued tasks, each key queued once at a time."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, Callable[[], None]]] = queue.Queue()
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, key: str, task: Callable[[], None]) -> None:
        with self._lock:
            if key in self._pending:
                return
            self._pending.add(key)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
        self._queue.put((key, task))

    def settle(self) -> None:
        self._queue.join()

    def _run(self) -> None:
        while True:
            key, task = self._queue.get()
            try:
                task()
            # A background task's failure, such as a transcript removed meanwhile,
            # leaves its result unset; it must not stop the tasks after it.
            except Exception:
                pass
            finally:
                with self._lock:
                    self._pending.discard(key)
                self._queue.task_done()


# --- the observer ------------------------------------------------------------------------


class Observer:
    def __init__(
        self,
        root: Path,
        projects: Path,
        never_store: Iterable[re.Pattern[str]] = (),
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sessions: Path | None = None,
        starts: running.Starts = running.process_starts,
    ) -> None:
        self.root = root
        self.projects = projects
        self._sessions = sessions  # None: no instance is looked for
        self._starts = starts
        self.shown_projects = _home_shortened(projects)
        self.never_store = tuple(never_store)
        self._monotonic = monotonic
        self._names: dict[str, _Named] = {}  # by path: strings, since 11,000 Paths cost tens of ms
        self._listing: dict[str, _Listed] = {}
        self._top_level: set[str] = set()
        self._listed_at: float | None = None
        self._listing_lock = threading.Lock()
        self._log = _Log()
        self._log_lock = threading.Lock()
        self._parsed: dict[str, _Parsed] = {}
        self._parsed_lock = threading.Lock()
        self._counted = 0
        self._store_lock = threading.Lock()
        self._reconciled_at: float | None = None
        self._version: Version | None = None
        self._retired: list[Memory] = []
        self._retired_ns: int | None = None
        self._captured_counts: tuple[Version, dict[str, int]] | None = None
        self._counter = _Worker()
        self._refresher = _Worker()
        self._running: dict[str, str] = {}
        self._running_at: float | None = None
        self._running_lock = threading.Lock()

    def settle(self) -> None:
        """Wait for the background counts and store refresh queued so far."""
        self._counter.settle()
        self._refresher.settle()

    # --- sessions

    def sessions(self, now: datetime, query: str = "", offset: int = 0, limit: int = PAGE_SIZE) -> SessionPage:
        """Interactive sessions and those the log names whose transcript is
        gone, most recently active first; with a query, those whose repo,
        directory or first prompt holds it."""
        listing = self._list(fresh=True)
        log = self._read_log()
        captured = self._captured_by_session()
        live = self._instances()
        rows: list[tuple[float, SessionRow]] = []
        folded = query.strip().casefold()
        for listed in listing.values():
            if not folded or listed.name.matches(folded):
                rows.append((listed.mtime_ns / 1e9, self._row(listed, log, captured, live)))
        if not folded:
            for session, lines in log.by_session.items():
                if session not in self._top_level:
                    rows.append((lines[-1].at.timestamp(), self._log_row(session, lines, captured, live)))
        rows.sort(key=lambda r: (r[0], r[1].session), reverse=True)
        page = tuple(row for _, row in rows[offset : offset + limit])
        for row in page:
            if (listed := listing.get(row.session)) is not None and self._stale(listed):
                self._counter.submit(listed.session, lambda listed=listed: self._count(listed))
        return SessionPage(page, len(rows), offset, self.shown_projects, bool(live))

    def sessions_version(self, now: datetime) -> str:
        listing = self._list(fresh=True)
        newest = max((listed.mtime_ns for listed in listing.values()), default=0)
        log_size = self._read_log_size()
        live = sorted(self._instances().items())
        return _digest(newest, len(listing), log_size, self._store_version(), _minute(now), self._counted, live)

    def _row(self, listed: _Listed, log: _LogSnapshot, captured: dict[str, int], live: dict[str, str]) -> SessionRow:
        name = listed.name
        lines = log.by_session.get(listed.session, [])
        parsed = self._parsed.get(listed.session)
        counted = parsed.counted if parsed is not None else None
        counts = None
        if counted is not None:
            explicit, saved, runs = counted
            delivered = sum(1 for line in lines if line.ids)
            counts = Counts(delivered + explicit, saved + captured.get(listed.session, 0), runs)
        return SessionRow(
            listed.session,
            name.repo,
            name.cwd,
            name.branch,
            name.first_prompt,
            _stamp(name.started) if name.started else None,
            _stamp(_from_ns(listed.mtime_ns)),
            True,
            counts,
            _label(lines, counts, name.started, log.first_empty),
            live.get(listed.session),
        )

    def _log_row(
        self, session: str, lines: list[_LogLine], captured: dict[str, int], live: dict[str, str]
    ) -> SessionRow:
        counts = Counts(sum(1 for line in lines if line.ids), captured.get(session, 0), 0)
        return SessionRow(
            session,
            None,
            None,
            None,
            None,
            _stamp(lines[0].at),
            _stamp(lines[-1].at),
            False,
            counts,
            _label(lines, counts, lines[0].at, None),
            live.get(session),
        )

    def _list(self, fresh: bool) -> dict[str, _Listed]:
        """The interactive transcripts by session; re-listed when `fresh`, or
        when the last listing is older than the reconcile interval."""
        with self._listing_lock:
            now = self._monotonic()
            if not fresh and self._listed_at is not None and now - self._listed_at < RECONCILE_EVERY_S:
                return self._listing
            listing: dict[str, _Listed] = {}
            top_level: set[str] = set()
            try:
                directories = list(os.scandir(self.projects))
            except OSError as e:
                raise ProjectsUnreadable(self.shown_projects, e.strerror or type(e).__name__) from e
            for name, path in _top_level(directories):
                session = name.removesuffix(TRANSCRIPT_SUFFIX)
                top_level.add(session)
                known = self._names.get(path)
                if known is not None and known.final and not known.interactive:
                    continue
                try:
                    stat = os.stat(path)
                    if known is None or (not known.final and stat.st_size != known.size):
                        known = self._names[path] = self._name(Path(path), stat.st_size)
                except OSError:  # removed since the listing
                    continue
                if not known.interactive:
                    continue
                old = listing.get(session)
                if old is None or old.mtime_ns < stat.st_mtime_ns:
                    listing[session] = _Listed(session, Path(path), stat.st_mtime_ns, stat.st_size, known)
            self._listing, self._top_level, self._listed_at = listing, top_level, now
            return listing

    def _name(self, path: Path, size: int) -> _Named:
        info: Info = transcripts.scan_head(path)
        interactive = is_interactive(info.entrypoint)
        final = info.entrypoint is not None and (
            not interactive or info.first_prompt is not None or size >= transcripts.HEAD_MAX_BYTES
        )
        if not interactive:
            return _Named(False, final, size)
        cwd = info.cwd
        return _Named(
            True,
            final,
            size,
            repo=self._clean(transcripts.repo_name(transcripts.worktree_repo(cwd)), PATH_MAX_CHARS) if cwd else None,
            cwd=self._clean(cwd, PATH_MAX_CHARS) if cwd else None,
            branch=self._clean(info.branch, TARGET_MAX_CHARS) if info.branch else None,
            first_prompt=self._clean(info.first_prompt, FIRST_PROMPT_MAX_CHARS) if info.first_prompt else None,
            started=_time(info.first_message_at),
        )

    def _clean(self, text: str, limit: int) -> str:
        return transcripts.masked_line(text, limit, self.never_store)

    def _cut(self, masked: str, limit: int) -> str:
        """Already masked text, withheld before it is cut, so no cut leaves a match's prefix."""
        return one_line(withhold(masked, self.never_store), limit)

    # --- one session's calls

    def _stale(self, listed: _Listed) -> bool:
        parsed = self._parsed.get(listed.session)
        return parsed is None or parsed.read_at != (listed.size, listed.mtime_ns)

    def _count(self, listed: _Listed) -> None:
        self._update(listed.session, listed.path)
        self._counted += 1

    def _update(self, session: str, path: Path) -> _Parsed:
        """The session's calls brought up to date; the caller holds no lock,
        and reads the result under the session's own."""
        with self._parsed_lock:
            parsed = self._parsed.get(session)
            if parsed is None or parsed.calls.path != path:
                parsed = self._parsed[session] = _Parsed(SessionCalls(path))
        with parsed.lock:
            stat = path.stat()
            parsed.calls.update()
            parsed.read_at = (stat.st_size, stat.st_mtime_ns)
            everything = [*parsed.calls.main.calls, *(c for run in parsed.calls.runs for c in run.calls.calls)]
            explicit = sum(1 for call in everything if call.action != SAVE)
            saved = sum(1 for call in everything if call.action == SAVE and not call.error)
            parsed.counted = (explicit, saved, len(parsed.calls.runs))
        return parsed

    # --- the feed

    def feed(self, session: str, now: datetime) -> Feed | None:
        """A session's header and feed; None for a session neither listed nor in the log."""
        listed = self._find(session)
        log = self._read_log()
        lines = log.by_session.get(session, [])
        if listed is None and not lines:
            return None
        snapshot = self._snapshot(session, listed.path, now) if listed is not None else None
        main, runs = (snapshot.main, snapshot.runs) if snapshot is not None else ([], [])
        wanted = {i for line in lines for i in line.ids}
        wanted |= {i for call in main for i in call.call.ids}
        wanted |= {i for run in runs for call in run.calls for i in call.call.ids}
        with self._store() as store:
            resolved = store.many(wanted, reconcile=False) if store else {}
            captured = store.captured(session, reconcile=False, retired=self._retired) if store else []
        timeline: list[tuple[datetime, Item]] = []
        given: dict[str, list[tuple[datetime, FeedEntry]]] = {}
        run_ids = {run.agent_id for run in runs}
        for line in lines:
            if not line.ids:
                continue
            if line.agent is not None and line.agent in run_ids:
                given.setdefault(line.agent, []).append((line.at, _auto(line, resolved)))
            else:
                timeline.append((line.at, _auto(line, resolved)))
        for stored in captured:
            timeline.append((stored.memory.created, _captured(stored)))
        for call in main:
            timeline.append((call.at, self._explicit(call, resolved)))
        for run in runs:
            made = [(call.at, self._explicit(call, resolved)) for call in run.calls]
            entries = tuple(e for _, e in sorted([*made, *given.get(run.agent_id, ())], key=lambda e: e[0]))
            description = self._cut(run.description, TARGET_MAX_CHARS) if run.description else None
            started, ended = (_stamp(t) if t else None for t in (run.started, run.ended))
            view = RunView(f"run:{run.agent_id}", run.agent_type, description, started, ended, run.running, entries)
            timeline.append((run.started or run.written_at, view))
        timeline.sort(key=lambda item: item[0])
        header = self._header(session, listed, lines, snapshot)
        return Feed(header, tuple(item for _, item in timeline))

    def _snapshot(self, session: str, path: Path, now: datetime) -> _Snapshot | None:
        """The session's calls and runs as of now, copied under its lock; None when its transcript is gone."""
        try:
            parsed = self._update(session, path)
        except FileNotFoundError:
            return None
        with parsed.lock:
            written = parsed.calls.main.written_at
            main = _copied(parsed.calls.main, now)
            runs = [
                _RunCopy(
                    run.agent_id,
                    run.agent_type,
                    run.description,
                    _time(run.started),
                    _time(run.ended),
                    run.calls.written_at or now,
                    run.running(now),
                    _copied(run.calls, now),
                )
                for run in parsed.calls.runs
            ]
        return _Snapshot(written, main, runs)

    def _explicit(self, copied: _CallCopy, resolved: dict[int, Stored]) -> FeedEntry:
        call = copied.call
        state = ERROR if call.error else (WAITING if copied.fresh else NO_RESULT) if call.pending else DONE
        save = call.action == SAVE
        # A failed save captured nothing, so it shows as the explicit call it was.
        saved = save and not call.error
        return FeedEntry(
            f"call:{call.tool_use_id}:{copied.n}",
            _stamp(copied.at),
            CAPTURED if saved else EXPLICIT,
            SAVED if saved else call.action,
            None if save else self._cut(call.argument, TARGET_MAX_CHARS),
            None,
            state,
            tuple(_line(i, resolved) for i in call.ids),
            reason=self._cut(call.reason, REASON_MAX_CHARS) if call.reason else None,
        )

    def feed_version(self, session: str, now: datetime) -> str | None:
        """Changes whenever the session's feed may: its transcripts, the log,
        the store or the minute, which ages a waiting call and a running run."""
        listed = self._find(session)
        log_size = self._read_log_size()
        if listed is None and session not in self._log_sessions():
            return None
        files: list[tuple[str, int, int]] = []
        if listed is not None:
            directory = listed.path.with_suffix("") / SUBAGENTS_DIR
            for path in (listed.path, *sorted(_subagent_files(directory))):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                files.append((path.name, stat.st_size, stat.st_mtime_ns))
        live = self._instances()
        return _digest(session, files, log_size, self._store_version(), _minute(now), live.get(session), bool(live))

    def _header(
        self, session: str, listed: _Listed | None, lines: list[_LogLine], snapshot: _Snapshot | None
    ) -> Header:
        delivered = sum(1 for line in lines if line.ids)
        in_subagents = sum(1 for line in lines if line.agent is not None)
        instances = self._instances()
        live = instances.get(session)
        if listed is None:
            first, last = (_stamp(lines[0].at), _stamp(lines[-1].at)) if lines else (None, None)
            return Header(
                session,
                None,
                None,
                None,
                None,
                first,
                last,
                len(lines),
                in_subagents,
                delivered,
                False,
                live,
                bool(instances),
            )
        name = listed.name
        written = snapshot.written_at if snapshot is not None and snapshot.written_at else _from_ns(listed.mtime_ns)
        return Header(
            session,
            name.repo,
            name.cwd,
            name.branch,
            name.first_prompt,
            _stamp(name.started) if name.started else None,
            _stamp(written),
            len(lines),
            in_subagents,
            delivered,
            snapshot is not None,
            live,
            bool(instances),
        )

    def _find(self, session: str) -> _Listed | None:
        """A listed session, re-listing at most every `RECONCILE_EVERY_S` for one not seen yet."""
        listed = self._listing.get(session)
        if listed is not None:
            return listed
        try:
            return self._list(fresh=False).get(session)
        except ProjectsUnreadable:  # the list reports it; a feed from the log alone still shows
            return None

    def _instances(self) -> dict[str, str]:
        """The sessions a Claude Code instance runs, read again at most every
        `RECONCILE_EVERY_S`, so a list or feed poll and its version share one `ps`.
        Empty means none is seen: no directory, no instance open, or a format
        `running` no longer reads; the page then falls back to recent activity."""
        if self._sessions is None:
            return {}
        with self._running_lock:
            at = self._monotonic()
            if self._running_at is None or at - self._running_at >= RECONCILE_EVERY_S:
                self._running = running.running(self._sessions, self._starts)
                self._running_at = at
            return self._running

    # --- memories

    def memory(self, memory_id: int) -> MemoryView | None:
        with self._store() as store:
            if store is None:
                return None
            stored = store.many([memory_id], reconcile=False).get(memory_id)
            if stored is None:
                return None
            try:
                chain = tuple(_link(s) for s in store.chain(memory_id, reconcile=False))
            except StoreError:
                chain = None
            memory = stored.memory
            successor = memory.superseded_by
            if successor is None:
                successor = store.index.superseder(memory_id)
        with self._log_lock:
            self._update_log()
            lines = list(self._log.by_memory.get(memory_id, ()))
        session = memory.source.get("session")
        return MemoryView(
            memory.id,
            memory.kind,
            memory.layer,
            memory.title,
            memory.summary,
            memory.body,
            memory.scope,
            memory.tags,
            memory.status,
            format_time(memory.created),
            format_time(memory.written_at),
            format_time(memory.invalidated_at) if memory.invalidated_at else None,
            stored.status,
            memory.supersedes,
            successor,
            memory.contradicts,
            {k: list(v) if isinstance(v, tuple) else v for k, v in memory.source.items()},
            session if isinstance(session, str) else None,
            chain,
            tuple(
                Delivery(line.session, _stamp(line.at), EVENTS.get(line.event, line.event), line.agent_type)
                for line in lines
            ),
        )

    def search(self, query: str) -> SearchResult:
        """Current memories matching the query, best first, at most `SEARCH_LIMIT`."""
        query = query.strip()
        if not query:
            return SearchResult(query, (), SEARCH_LIMIT)
        with self._store() as store:
            hits = store.search(query, limit=SEARCH_LIMIT, reconcile=False) if store else []
        return SearchResult(query, tuple(_from(Stored(h.memory, "current")) for h in hits), SEARCH_LIMIT)

    # --- the store and the log

    @contextmanager
    def _store(self) -> Generator[Store | None]:
        """A store reconciled within the last `RECONCILE_EVERY_S`; None when
        the root does not exist, since opening a store would create it."""
        if not self.root.is_dir():
            yield None
            return
        with Store(self.root) as store:
            with self._store_lock:
                now = self._monotonic()
                if self._reconciled_at is None or now - self._reconciled_at >= RECONCILE_EVERY_S:
                    store.reconcile()
                    self._reconciled_at = now
                    self._version = store.version(reconcile=False)
                    if self._version.retired_ns != self._retired_ns:
                        self._retired = store.retired_memories()
                        self._retired_ns = self._version.retired_ns
            yield store

    def _store_version(self) -> Version | None:
        """The version from the last reconcile; a stale one is refreshed in
        the background, so a poll that finds nothing changed stays cheap."""
        if not self.root.is_dir():
            return None
        with self._store_lock:
            version, at = self._version, self._reconciled_at
        if version is None:
            with self._store():
                pass
            return self._version
        if at is None or self._monotonic() - at >= RECONCILE_EVERY_S:
            self._refresher.submit("reconcile", self._refresh)
        return version

    def _refresh(self) -> None:
        with self._store():
            pass

    def _captured_by_session(self) -> dict[str, int]:
        with self._store() as store:
            if store is None:
                return {}
            version = self._version
            cached = self._captured_counts
            if version is not None and cached is not None and cached[0] == version:
                return cached[1]
            counts = store.captured_counts(reconcile=False, retired=self._retired)
        if version is not None:
            self._captured_counts = (version, counts)
        return counts

    def _read_log(self) -> _LogSnapshot:
        with self._log_lock:
            self._update_log()
            return _LogSnapshot(
                {session: list(lines) for session, lines in self._log.by_session.items()}, self._log.first_empty
            )

    def _read_log_size(self) -> int:
        with self._log_lock:
            return self._update_log()

    def _update_log(self) -> int:
        """With the log lock held: read what was appended; the log's size."""
        path = self.root / LOG_DIR / INJECTION_LOG
        try:
            stat = path.stat()
            size, identity = stat.st_size, (stat.st_dev, stat.st_ino)
        except FileNotFoundError:
            size, identity = 0, None
        if identity != self._log.identity or size < self._log.offset:  # replaced, as a trim does, or cut
            self._log = _Log(identity)
        self._log.update(path, size)
        return size

    def _log_sessions(self) -> set[str]:
        with self._log_lock:
            return set(self._log.by_session)


@dataclass(frozen=True)
class _CallCopy:
    at: datetime
    call: BogCall
    n: int  # its place among the bog calls of one tool call
    fresh: bool  # its transcript was written within the active window


@dataclass(frozen=True)
class _RunCopy:
    agent_id: str
    agent_type: str | None
    description: str | None
    started: datetime | None
    ended: datetime | None
    written_at: datetime
    running: bool
    calls: list[_CallCopy]


@dataclass(frozen=True)
class _Snapshot:
    written_at: datetime | None
    main: list[_CallCopy]
    runs: list[_RunCopy]


@dataclass(frozen=True)
class _LogSnapshot:
    by_session: dict[str, list[_LogLine]]
    first_empty: datetime | None


# --- helpers ------------------------------------------------------------------------------


def load(root: Path, projects: Path, sessions: Path | None = None) -> Observer:
    """An observer with the user's never-store patterns, from the config under the root."""
    from bog import config

    return Observer(root, projects, config.load(root / config.CONFIG_FILE).never_store, sessions=sessions)


def _home_shortened(path: Path) -> str:
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) and path != home else str(path)


def _top_level(directories: list[os.DirEntry[str]]) -> Iterator[tuple[str, str]]:
    """<project>/<session>.jsonl, each name and path; subagent transcripts live deeper."""
    for directory in directories:
        if not directory.is_dir():
            continue
        try:
            entries = list(os.scandir(directory.path))
        except OSError:
            continue
        for entry in entries:
            if entry.name.endswith(TRANSCRIPT_SUFFIX) and entry.is_file():
                yield entry.name, entry.path


def _subagent_files(directory: Path) -> Iterator[Path]:
    if directory.is_dir():
        for path in directory.rglob(f"{AGENT_PREFIX}*"):
            if path.name.endswith((TRANSCRIPT_SUFFIX, META_SUFFIX)):
                yield path


def _copied(calls: TranscriptCalls, now: datetime) -> list[_CallCopy]:
    """Each call copied, at its time, else at the transcript's last write."""
    written = calls.written_at or now
    fresh = now - written < ACTIVE_WINDOW
    seen: dict[str, int] = {}
    copies: list[_CallCopy] = []
    for call in calls.calls:
        n = seen.get(call.tool_use_id, 0)
        seen[call.tool_use_id] = n + 1
        copies.append(_CallCopy(_time(call.at) or written, replace(call), n, fresh))
    return copies


def _auto(line: _LogLine, resolved: dict[int, Stored]) -> FeedEntry:
    """At session start the hook's own time; at a prompt or after tools, how
    long after the prompt; for a subagent none, since the prompt was the parent's."""
    if line.agent is not None:
        latency = None
    elif line.event == SESSION_START or line.since_prompt_ms is None:
        latency = line.hook_ms
    else:
        latency = line.since_prompt_ms
    action = EVENTS.get(line.event, line.event)
    memories = tuple(_line(i, resolved) for i in line.ids)
    key = f"log:{line.n}"
    return FeedEntry(key, _stamp(line.at), AUTO, action, None, latency, DONE, memories, agent_type=line.agent_type)


def _captured(stored: Stored) -> FeedEntry:
    """A memory captured from the session, at its created: the end of its span."""
    memory = stored.memory
    action = SUMMARY if memory.kind == SUMMARY else EXTRACTED
    return FeedEntry(
        f"memory:{memory.id}", _stamp(memory.created), CAPTURED, action, None, None, DONE, (_from(stored),)
    )


def _line(memory_id: int, resolved: dict[int, Stored]) -> MemoryLine:
    stored = resolved.get(memory_id)
    return MemoryLine(memory_id, MISSING) if stored is None else _from(stored)


def _from(stored: Stored) -> MemoryLine:
    m = stored.memory
    return MemoryLine(m.id, stored.status, m.kind, m.title, m.summary, m.body, format_time(m.created))


def _link(stored: Stored) -> ChainLink:
    m = stored.memory
    return ChainLink(m.id, m.title, format_time(m.created), stored.status)


def _label(
    lines: list[_LogLine], counts: Counts | None, started: datetime | None, first_empty: datetime | None
) -> str | None:
    if counts is None or counts.recalls or counts.captured:
        return None
    if lines:
        return None if any(line.ids for line in lines) else NOTHING_DELIVERED
    if first_empty is not None and started is not None and started > first_empty:
        return NOT_ACTIVE
    return None


def _time(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return transcripts.parse_time(text)
    except ValueError:
        return None


def _from_ns(ns: int) -> datetime:
    return datetime.fromtimestamp(ns / 1e9, UTC)


def _stamp(at: datetime) -> str:
    return format_time(at.astimezone(UTC))


def _minute(now: datetime) -> str:
    return now.astimezone(UTC).replace(second=0, microsecond=0).isoformat()


def _digest(*parts: object) -> str:
    return hashlib.blake2b(repr(parts).encode(), digest_size=8).hexdigest()
