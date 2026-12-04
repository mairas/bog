"""Import engram's memories, with their history, into the store.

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
carry their session's start as `created_at`. A soft-deleted observation's
last memory is invalidated at the deletion.

The topic key becomes the memory's key in its scope: a project or personal
memory takes its project's mapped scope, a global one `everywhere`. A
session summary is keyed `session/<session id>` where the session is known.

Revisions are written in time order, each after any memory already holding
its key or chain; one earlier than that memory is reported, not written,
since the store does not splice a backdated write into a chain. Every
memory records `engram_id` and `version` in its source, so a re-run skips
what is already in the store.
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
from pathlib import Path

from bog.mask import scrub
from bog.sources.projects import ProjectMap
from bog.store.files import Memory, key_space
from bog.store.store import CHECKPOINT_KEY_RE, Draft, OutOfOrder, Store, StoreError

REQUIRED_TABLES = ("observations", "observation_versions", "sessions")
LAYER = "engram"
GLOBAL_SCOPE = "global"
EVERYWHERE = "everywhere"
SUMMARY_TYPE = "session_summary"
SUMMARY_TOPIC_PREFIX = "session-summary/"
SESSION_KEY_PREFIX = "session/"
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
    deleted_at: datetime | None


@dataclass
class Result:
    selected: int = 0  # observations the run considered
    skipped: int = 0  # observations unchanged since --since
    written: int = 0  # memories written, or that a dry run would write
    already: int = 0  # revisions already in the store
    invalidated: int = 0
    # Live observations superseded by another with their key in the same key space.
    shared_keys: int = 0
    unmapped: dict[str, int] = field(default_factory=dict[str, int])  # project -> observations
    by_kind: Counter[str] = field(default_factory=Counter[str])
    by_project: Counter[str] = field(default_factory=Counter[str])
    by_scope: Counter[str] = field(default_factory=Counter[str])
    out_of_order: list[str] = field(default_factory=list[str])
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
        raise EngramError(f"no engram database at {source}")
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
        current_start = updated_at if type_ == SUMMARY_TYPE else start
        revisions.append(Revision(max(count, last + 1), current_start, title, content))
        changed = max(updated_at, start, *([deleted_at] if deleted_at else []))
        observations.append(
            Observation(obs_id, session_id, type_, project, scope, topic_key, tuple(revisions), changed, deleted_at)
        )
    top = max((o.id for o in observations), default=0)
    return observations, top


def session_key(observation: Observation) -> str:
    for candidate in (observation.topic_key.removeprefix(SUMMARY_TOPIC_PREFIX), observation.session_id):
        if SESSION_ID_RE.fullmatch(candidate) and not candidate.startswith(MANUAL_SESSION_PREFIX):
            return SESSION_KEY_PREFIX + candidate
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
    key = session_key(observation) if observation.type == SUMMARY_TYPE else observation.topic_key
    status = ""
    if kind == "checkpoint":
        if CHECKPOINT_KEY_RE.fullmatch(key):
            match = STATUS_RE.search(revision.content)
            status = match.group(1).lower() if match else DEFAULT_STATUS
        else:
            kind = DEFAULT_KIND
    return Draft(
        kind=kind,
        title=revision.title.strip() or observation.topic_key or f"engram {observation.id}",
        summary=summary_line(scrub(revision.content, store.never_store)),
        body=revision.content,
        scope=(scope,),
        key=key,
        status=status,
        created=revision.created,
        source={
            "type": LAYER,
            "engram_id": str(observation.id),
            "version": str(revision.version),
            "engram_type": observation.type,
            "project": observation.project,
        },
    )


def scope_of(observation: Observation, projects: ProjectMap) -> str | None:
    """`everywhere` for a global memory; a project or personal one, or one in a
    scope engram may add later, takes its project's scope."""
    if observation.scope == GLOBAL_SCOPE:
        return EVERYWHERE
    return projects.scope(observation.project)


def import_engram(
    store: Store,
    db_path: Path,
    projects: ProjectMap,
    now: datetime,
    since: datetime | None = None,
    dry_run: bool = False,
) -> Result:
    """Import the observations changed at or after `since` (all without it),
    each with its whole history: a chain is never cut. Writes nothing while
    any of their projects is unmapped, nor in a dry run."""
    with copied(db_path) as copy:
        observations, top_id = read(copy)
    selected = [o for o in observations if since is None or o.changed >= since]
    result = Result(selected=len(selected), skipped=len(observations) - len(selected))
    scopes: dict[int, str] = {}
    unmapped: Counter[str] = Counter()
    for o in selected:
        scope = scope_of(o, projects)
        if scope is None:
            unmapped[o.project] += 1
        else:
            scopes[o.id] = scope
    result.unmapped = dict(sorted(unmapped.items()))
    if unmapped and not dry_run:
        return result

    existing: dict[tuple[str, str], Memory] = {
        (str(m.source.get("engram_id")), str(m.source.get("version"))): m for m in store.history() if m.layer == LAYER
    }
    if not dry_run and not existing and top_id:
        store.reserve(next_power_of_ten(top_id))

    by_id = {o.id: o for o in selected if o.id in scopes}
    holders: Counter[tuple[str, str]] = Counter()
    for o in by_id.values():
        d = draft(o, o.revisions[-1], scopes[o.id], store)
        if d.key and o.deleted_at is None:
            holders[d.key, key_space(d.scope)] += 1
    result.shared_keys = sum(n - 1 for n in holders.values())

    # Writes before deletions at the same time, each observation's in version order.
    events: list[tuple[datetime, int, int, int]] = []
    for o in by_id.values():
        events.extend((r.created, 0, o.id, i) for i, r in enumerate(o.revisions))
        if o.deleted_at is not None:
            events.append((o.deleted_at, 1, o.id, len(o.revisions) - 1))
    last: dict[int, Memory] = {}  # an observation's latest revision in the store
    for _, deletion, obs_id, index in sorted(events):
        o = by_id[obs_id]
        revision = o.revisions[index]
        if deletion:
            _invalidate(store, o, revision, last.get(obs_id), existing, now, dry_run, result)
            continue
        found = existing.get((str(o.id), str(revision.version)))
        if found is not None:
            result.already += 1
            last[obs_id] = found
            continue
        d = draft(o, revision, scopes[obs_id], store)
        if not dry_run:
            previous = last.get(obs_id)
            try:
                if previous is None:
                    memory = store.save(d, now, in_order=True)
                else:
                    memory = store.supersede(previous.id, d, now, in_order=True)
            except OutOfOrder as e:
                result.out_of_order.append(f"engram {o.id} version {revision.version}: {e}")
                continue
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
    existing: dict[tuple[str, str], Memory],
    now: datetime,
    dry_run: bool,
    result: Result,
) -> None:
    assert o.deleted_at is not None
    if dry_run:
        found = existing.get((str(o.id), str(final.version)))
        if found is None or (found.invalidated_at is None and found.superseded_by is None):
            result.invalidated += 1
        return
    if latest is None or latest.source.get("version") != str(final.version):
        return  # its last revision is not in the store; that was reported
    # A summary is dated by its latest write, which a deletion may also stamp.
    at = max(o.deleted_at, latest.created)
    try:
        if store.invalidate(latest.id, at, now) is not None:
            result.invalidated += 1
    except StoreError as e:
        result.refused.append(f"engram {o.id} deletion: {e}")
