"""Import engram's memories, with their history, into the store.

The import is a one-time cutover: it runs once, after engram has stopped
being written, into a store with no memories, and refuses a store that
holds any. An interrupted import is recovered by deleting the store's
memories and running it again.

engram's database is opened read-only and copied with SQLite's online
backup, which is consistent while engram's servers hold it open and carries
its WAL along; the import reads the copy.

Each revision of an observation becomes a memory, and the revisions of one
observation a chain: engram archives a replaced title and content in
`observation_versions`, stamped with the time of the write that replaced
them, so a version is valid from the previous one's stamp (the first from
the observation's creation) until its own. The current row is valid from
the last stamp. A session summary's current row is dated by its latest
write, `updated_at`, since summaries archived into engram from elsewhere
carry their session's start as `created_at`; a deleted one by its last
write before the deletion, which stamps `updated_at` too. A soft-deleted
observation's last memory is invalidated at the deletion, and a
`withdrawn` one's at its last write, so withdrawn content is never current;
nothing takes its place.

A project or personal memory takes its project's mapped scope, a global
one `everywhere`. Only an observation's own revisions chain: its topic key
is kept in `source.topic_key` and affects nothing else, so observations
sharing one stay current side by side, as they are in engram. A session
summary records its Claude session in `source.session` where the session
is known.

Revisions are written in time order, each superseding the one before it.
Every memory records `engram_id` and `version` in its source, which tie it
to the engram row it came from.
"""

from __future__ import annotations

import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

from bog.mask import scrub
from bog.sources.projects import ProjectMap
from bog.store.files import Memory
from bog.store.store import Draft, Store, StoreError

REQUIRED_TABLES = ("observations", "observation_versions", "sessions")
LAYER = "engram"
GLOBAL_SCOPE = "global"
EVERYWHERE = "everywhere"
SUMMARY_TYPE = "session_summary"
# engram's mark for a memory taken back: imported, but never current.
WITHDRAWN_TYPE = "withdrawn"
SUMMARY_TOPIC_PREFIX = "session-summary/"
# engram's session for saves that name no session: it identifies no session.
MANUAL_SESSION_PREFIX = "manual-save"
SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Types without a kind of their own take the nearest; any other is a note.
KINDS = {
    "learning": "learning",
    "decision": "decision",
    "preference": "preference",
    SUMMARY_TYPE: "summary",
    "wip": "checkpoint",
    "discovery": "learning",
    "pattern": "learning",
    "bugfix": "learning",
    "architecture": "decision",
}
DEFAULT_KIND = "note"
# The workflow's checkpoint topic key; a wip memory under any other is a note.
CHECKPOINT_TOPIC_RE = re.compile(r"wip/[A-Za-z0-9][A-Za-z0-9._-]*")
# A checkpoint's status as the workflow writes it into a wip memory.
STATUS_RE = re.compile(r"^[\s>*_-]*status[*_]*\s*:[*_\s]*(open|done)\b", re.I | re.M)
DEFAULT_STATUS = "open"
# engram's search preview length; a memory's summary line is no longer.
SUMMARY_CHARS = 300
ELLIPSIS = "…"
# YYYY-MM-DD HH:MM:SS from SQLite's datetime('now'), UTC; engram also writes fractions.
TIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z?")
MICROSECOND_DIGITS = 6


class EngramError(ValueError):
    """An engram database the import cannot read."""


@dataclass(frozen=True)
class Revision:
    version: int
    created: datetime  # valid from
    title: str
    content: str


@dataclass(frozen=True)
class Observation:
    id: int
    session_id: str
    type: str
    project: str
    scope: str
    topic_key: str
    revisions: tuple[Revision, ...]  # oldest first; the last is the current row
    changed: datetime  # its latest write, deletion included
    ended: datetime | None  # its deletion, or a withdrawn memory's last write


@dataclass
class Result:
    observations: int = 0
    written: int = 0  # memories written, or that a dry run would write
    invalidated: int = 0
    unmapped: dict[str, int] = field(default_factory=dict[str, int])  # project -> observations
    by_kind: Counter[str] = field(default_factory=Counter[str])
    by_project: Counter[str] = field(default_factory=Counter[str])
    by_scope: Counter[str] = field(default_factory=Counter[str])
    refused: list[str] = field(default_factory=list[str])


def kind_of(engram_type: str) -> str:
    return KINDS.get(engram_type, DEFAULT_KIND)


def parse_time(text: str) -> datetime:
    match = TIME_RE.fullmatch(text.strip())
    if match is None:
        raise EngramError(f"not an engram time: {text!r}")
    date, clock, fraction = match.groups()
    micro = int((fraction or "0")[:MICROSECOND_DIGITS].ljust(MICROSECOND_DIGITS, "0"))
    return datetime.fromisoformat(f"{date}T{clock}").replace(microsecond=micro, tzinfo=UTC)


def next_power_of_ten(n: int) -> int:
    return 10 ** len(str(n))


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


@contextmanager
def copied(source: Path) -> Generator[Path]:
    """A consistent private copy of the database, removed afterwards."""
    if not source.is_file():
        raise FileNotFoundError(f"no engram database at {source}")
    with tempfile.TemporaryDirectory(prefix="bog-engram-") as directory:
        target = Path(directory) / "engram.db"
        try:
            src = _read_only(source)
            try:
                dst = sqlite3.connect(target)
                try:
                    src.backup(dst)
                    # One file, which a read-only reader leaves as it is.
                    dst.execute("PRAGMA journal_mode = DELETE")
                finally:
                    dst.close()
            finally:
                src.close()
            db = _read_only(target)
            try:
                check = db.execute("PRAGMA integrity_check").fetchone()
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            finally:
                db.close()
        except sqlite3.Error as e:
            raise EngramError(f"{source}: {e}") from None
        if not check or check[0] != "ok":
            raise EngramError(f"{source}: integrity check: {check[0] if check else 'no result'}")
        missing = [name for name in REQUIRED_TABLES if name not in tables]
        if missing:
            raise EngramError(f"{source}: no {', '.join(missing)} table")
        yield target


def read(path: Path) -> tuple[list[Observation], int]:
    """Every observation, oldest revision first, and engram's highest id."""
    db = _read_only(path)
    try:
        versions: dict[int, list[tuple[int, str | None, str, str | None]]] = {}
        for obs_id, version, title, content, created in db.execute(
            "SELECT observation_id, version, title, content, created_at FROM observation_versions"
            " ORDER BY observation_id, version"
        ):
            versions.setdefault(obs_id, []).append((version, title, content, created))
        rows = db.execute(
            "SELECT id, session_id, type, title, content, IFNULL(project, ''), scope, IFNULL(topic_key, ''),"
            " revision_count, created_at, updated_at, deleted_at FROM observations ORDER BY id"
        ).fetchall()
    finally:
        db.close()
    observations: list[Observation] = []
    for row in rows:
        obs_id, session_id, type_, title, content, project, scope, topic_key, count, created, updated, deleted = row
        start = parse_time(created)
        updated_at = parse_time(updated)
        deleted_at = parse_time(deleted) if deleted else None
        revisions: list[Revision] = []
        last = 0
        for version, v_title, v_content, stamp in versions.get(obs_id, []):
            if stamp is None:
                raise EngramError(f"observation {obs_id} version {version} has no time")
            revisions.append(Revision(version, start, v_title or title, v_content))
            start, last = parse_time(stamp), version
        # A deletion stamps updated_at too; a deleted summary keeps its last write before it.
        current_start = updated_at if type_ == SUMMARY_TYPE and deleted_at is None else start
        revisions.append(Revision(max(count, last + 1), current_start, title, content))
        # Written in that order, a later version dated earlier would leave the older one current.
        for earlier, later in pairwise(revisions):
            if later.created < earlier.created:
                raise EngramError(f"engram {obs_id}: version {later.version} is dated before version {earlier.version}")
        written = max(updated_at, start)
        changed = written if deleted_at is None else max(written, deleted_at)
        ended = deleted_at or (written if type_ == WITHDRAWN_TYPE else None)
        observations.append(
            Observation(obs_id, session_id, type_, project, scope, topic_key, tuple(revisions), changed, ended)
        )
    top = max((o.id for o in observations), default=0)
    return observations, top


def session_of(observation: Observation) -> str:
    """The Claude session a summary is of, or "" when it names none."""
    for candidate in (observation.topic_key.removeprefix(SUMMARY_TOPIC_PREFIX), observation.session_id):
        if SESSION_ID_RE.fullmatch(candidate) and not candidate.startswith(MANUAL_SESSION_PREFIX):
            return candidate
    return ""


def summary_line(content: str) -> str:
    """The first line with words; masked before the cut, which then cannot leave half a secret."""
    for line in content.splitlines():
        text = " ".join(line.replace("**", "").strip().lstrip("#>*-").split())
        if text:
            if len(text) <= SUMMARY_CHARS:
                return text
            return text[: SUMMARY_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return ""


def draft(observation: Observation, revision: Revision, scope: str, store: Store) -> Draft:
    kind = kind_of(observation.type)
    status = ""
    if kind == "checkpoint":
        if CHECKPOINT_TOPIC_RE.fullmatch(observation.topic_key):
            match = STATUS_RE.search(revision.content)
            status = match.group(1).lower() if match else DEFAULT_STATUS
        else:
            kind = DEFAULT_KIND
    source = {
        "type": LAYER,
        "engram_id": str(observation.id),
        "version": str(revision.version),
        "engram_type": observation.type,
        "project": observation.project,
        "topic_key": observation.topic_key,
    }
    if observation.type == SUMMARY_TYPE and (session := session_of(observation)):
        source["session"] = session
    return Draft(
        kind=kind,
        title=revision.title.strip() or observation.topic_key or f"engram {observation.id}",
        summary=summary_line(scrub(revision.content, store.never_store)),
        body=revision.content,
        scope=(scope,),
        status=status,
        created=revision.created,
        source=source,
    )


def scope_of(observation: Observation, projects: ProjectMap) -> str | None:
    """`everywhere` for a global memory; a project or personal one, or one in a
    scope engram may add later, takes its project's scope."""
    if observation.scope == GLOBAL_SCOPE:
        return EVERYWHERE
    return projects.scope(observation.project)


def import_engram(store: Store, db_path: Path, projects: ProjectMap, now: datetime, dry_run: bool = False) -> Result:
    """Import every observation, each with its whole history, into a store
    with no memories. Writes nothing while any project is unmapped, nor in a
    dry run."""
    status = store.status()
    if status.memories or status.errors:
        raise StoreError(
            "the store is not empty: the engram import runs once, into a store with no memories"
            " (to retry an interrupted import, delete its memories first)"
        )
    with copied(db_path) as copy:
        observations, top_id = read(copy)
    result = Result(observations=len(observations))
    scopes: dict[int, str] = {}
    unmapped: Counter[str] = Counter()
    for o in observations:
        scope = scope_of(o, projects)
        if scope is None:
            unmapped[o.project] += 1
        else:
            scopes[o.id] = scope
    result.unmapped = dict(sorted(unmapped.items()))
    if unmapped and not dry_run:
        return result
    if not dry_run and top_id:
        store.reserve(next_power_of_ten(top_id))

    by_id = {o.id: o for o in observations if o.id in scopes}
    # Writes before deletions at the same time, each observation's in version order.
    events: list[tuple[datetime, int, int, int]] = []
    for o in by_id.values():
        events.extend((r.created, 0, o.id, i) for i, r in enumerate(o.revisions))
        if o.ended is not None:
            events.append((o.ended, 1, o.id, len(o.revisions) - 1))
    last: dict[int, Memory] = {}  # an observation's latest revision in the store
    for _, deletion, obs_id, index in sorted(events):
        o = by_id[obs_id]
        revision = o.revisions[index]
        if deletion:
            _invalidate(store, o, revision, last.get(obs_id), now, dry_run, result)
            continue
        d = draft(o, revision, scopes[obs_id], store)
        if not dry_run:
            previous = last.get(obs_id)
            try:
                memory = store.save(d, now) if previous is None else store.supersede(previous.id, d, now)
            except StoreError as e:
                result.refused.append(f"engram {o.id} version {revision.version}: {e}")
                continue
            last[obs_id] = memory
        result.written += 1
        result.by_kind[d.kind] += 1
        result.by_project[o.project] += 1
        result.by_scope[scopes[obs_id]] += 1
    return result


def _invalidate(
    store: Store,
    o: Observation,
    final: Revision,
    latest: Memory | None,
    now: datetime,
    dry_run: bool,
    result: Result,
) -> None:
    assert o.ended is not None
    if dry_run:
        result.invalidated += 1
        return
    if latest is None or latest.source.get("version") != str(final.version):
        return  # its last revision is not in the store; that was reported
    try:
        gone = store.invalidate(latest.id, o.ended, now)
    except StoreError as e:
        result.refused.append(f"engram {o.id} deletion: {e}")
        return
    if gone is not None:
        result.invalidated += 1
