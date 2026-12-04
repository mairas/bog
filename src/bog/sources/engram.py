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
carry their session's start as `created_at`; a deleted one by its last
write before the deletion, which stamps `updated_at` too. A soft-deleted
observation's last memory is invalidated at the deletion, and a
`withdrawn` one's at its last write, so withdrawn content is never current;
nothing takes its place.

The topic key becomes the memory's key in its scope: a project or personal
memory takes its project's mapped scope, a global one `everywhere`. A
session summary is keyed `session/<session id>` where the session is known.
The import supersedes only an observation's own memories, since engram
keeps observations that share a key live at once: one whose first revision
finds its key held by another memory, imported from another observation or
saved in bog, takes a key of its own, `<key>-engram-<id>`, for its whole
chain.

Revisions are written in time order, each superseding its chain's head; one
that would supersede another memory holding its key, or be earlier than it,
is reported, not written. Every
memory records `engram_id` and `version` in its source, so a re-run skips
what is already in the store. A run that would give a revision already
imported another scope than it is in writes nothing and lists them, so one
observation's chain never spans two scopes.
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
from bog.scopes import fold
from bog.sources.projects import ProjectMap
from bog.store.files import Memory, format_time, key_spaces
from bog.store.store import CHECKPOINT_KEY_RE, Draft, OutOfOrder, Store, StoreError

REQUIRED_TABLES = ("observations", "observation_versions", "sessions")
LAYER = "engram"
GLOBAL_SCOPE = "global"
EVERYWHERE = "everywhere"
SUMMARY_TYPE = "session_summary"
# engram's mark for a memory taken back: imported, but never current.
WITHDRAWN_TYPE = "withdrawn"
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
    ended: datetime | None  # its deletion, or a withdrawn memory's last write


@dataclass
class Result:
    selected: int = 0  # observations the run considered
    skipped: int = 0  # observations unchanged since --since
    written: int = 0  # memories written, or that a dry run would write
    already: int = 0  # revisions already in the store
    invalidated: int = 0
    # (key, key space) -> the live observations holding it, when more than one:
    # all but the first to hold it take keys of their own.
    shared_keys: dict[tuple[str, str], tuple[int, ...]] = field(default_factory=dict[tuple[str, str], tuple[int, ...]])
    unmapped: dict[str, int] = field(default_factory=dict[str, int])  # project -> observations
    by_kind: Counter[str] = field(default_factory=Counter[str])
    by_project: Counter[str] = field(default_factory=Counter[str])
    by_scope: Counter[str] = field(default_factory=Counter[str])
    out_of_order: list[str] = field(default_factory=list[str])
    refused: list[str] = field(default_factory=list[str])
    # Revisions already imported into another scope than the mapping now gives: nothing is written.
    rescoped: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class Holder:
    """The current memory holding a key in a key space."""

    engram_id: str  # "" for a memory not imported from engram
    memory_id: int  # 0 for one a dry run would write
    created: datetime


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
        # A deletion stamps updated_at too; a deleted summary keeps its last write before it.
        current_start = updated_at if type_ == SUMMARY_TYPE and deleted_at is None else start
        revisions.append(Revision(max(count, last + 1), current_start, title, content))
        written = max(updated_at, start)
        changed = written if deleted_at is None else max(written, deleted_at)
        ended = deleted_at or (written if type_ == WITHDRAWN_TYPE else None)
        observations.append(
            Observation(obs_id, session_id, type_, project, scope, topic_key, tuple(revisions), changed, ended)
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


def base_key(observation: Observation) -> str:
    return session_key(observation) if observation.type == SUMMARY_TYPE else observation.topic_key


def own_key(key: str, engram_id: int) -> str:
    """Suffixed, not nested, so a checkpoint's keeps the wip/<slug> shape."""
    return f"{key}-engram-{engram_id}"


def draft(observation: Observation, revision: Revision, scope: str, key: str, store: Store) -> Draft:
    kind = kind_of(observation.type)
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
    any of their projects is unmapped or any revision already imported is in
    another scope than the mapping gives, nor in a dry run."""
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
    by_id = {o.id: o for o in selected if o.id in scopes}
    holders: dict[tuple[str, str], list[int]] = {}
    for o in by_id.values():
        if base_key(o) and o.ended is None:
            # The key as the store writes it, which is also the one it keeps unique.
            key = scrub(base_key(o), store.never_store)
            for space in key_spaces((scopes[o.id],)):
                holders.setdefault((key, space), []).append(o.id)
    result.shared_keys = {k: tuple(sorted(ids)) for k, ids in sorted(holders.items()) if len(ids) > 1}

    for o in by_id.values():
        for revision in o.revisions:
            found = existing.get((str(o.id), str(revision.version)))
            if found is not None and tuple(map(fold, found.scope)) != (fold(scopes[o.id]),):
                result.rescoped.append(
                    f"engram {o.id} version {revision.version}: bog:{found.id} is in {', '.join(found.scope)},"
                    f" the mapping gives {scopes[o.id]}"
                )
    if result.rescoped and not dry_run:
        return result
    if not dry_run and not existing and top_id:
        store.reserve(next_power_of_ten(top_id))

    # Writes before deletions at the same time, each observation's in version order.
    events: list[tuple[datetime, int, int, int]] = []
    for o in by_id.values():
        events.extend((r.created, 0, o.id, i) for i, r in enumerate(o.revisions))
        if o.ended is not None:
            events.append((o.ended, 1, o.id, len(o.revisions) - 1))
    # Followed through the run, so that a dry run decides keys as the real one does.
    held: dict[tuple[str, str], Holder] = {}
    for m in store.memories():
        if m.key:
            owner = str(m.source.get("engram_id", "")) if m.layer == LAYER else ""
            for space in m.key_spaces:
                held[m.key, space] = Holder(owner, m.id, m.created)
    keys: dict[int, str] = {}
    last: dict[int, Memory] = {}  # an observation's latest revision in the store
    for _, deletion, obs_id, index in sorted(events):
        o = by_id[obs_id]
        revision = o.revisions[index]
        if obs_id not in keys:
            keys[obs_id] = _key(o, scopes[obs_id], existing, held, store)
        stored = scrub(keys[obs_id], store.never_store)
        spaces = key_spaces((scopes[obs_id],))
        if deletion:
            if _invalidate(store, o, revision, last.get(obs_id), existing, now, dry_run, result) and stored:
                for space in spaces:
                    if (h := held.get((stored, space))) is not None and h.engram_id == str(obs_id):
                        del held[stored, space]
            continue
        found = existing.get((str(o.id), str(revision.version)))
        if found is not None:
            result.already += 1
            last[obs_id] = found
            continue
        problem = f"engram {o.id} version {revision.version}"
        other = (
            next((h for space in spaces if (h := held.get((stored, space))) and h.engram_id != str(obs_id)), None)
            if stored
            else None
        )
        if other is not None:
            if revision.created < other.created:
                result.out_of_order.append(
                    f"{problem}: created {format_time(revision.created)} is earlier than bog:{other.memory_id}'s"
                    f" {format_time(other.created)}, which holds {stored}"
                )
            else:
                result.refused.append(f"{problem}: bog:{other.memory_id}, not imported from it, holds {stored}")
            continue
        d = draft(o, revision, scopes[obs_id], keys[obs_id], store)
        memory_id = 0
        if not dry_run:
            previous = last.get(obs_id)
            try:
                if previous is None:
                    memory = store.save(d, now, in_order=True)
                else:
                    memory = store.supersede(previous.id, d, now, in_order=True)
            except OutOfOrder as e:
                result.out_of_order.append(f"{problem}: {e}")
                continue
            except StoreError as e:
                result.refused.append(f"{problem}: {e}")
                continue
            last[obs_id] = memory
            memory_id = memory.id
        if stored:
            for space in spaces:
                held[stored, space] = Holder(str(obs_id), memory_id, revision.created)
        result.written += 1
        result.by_kind[d.kind] += 1
        result.by_project[o.project] += 1
        result.by_scope[scopes[obs_id]] += 1
    return result


def _key(
    o: Observation,
    scope: str,
    existing: dict[tuple[str, str], Memory],
    held: dict[tuple[str, str], Holder],
    store: Store,
) -> str:
    """The key the observation's chain is under: as its first imported
    revision has it, else its own key when another memory holds the plain one."""
    key = base_key(o)
    if not key:
        return key
    # Suffixed to the key as stored: a mask running to the end of the key would swallow a suffix added before it.
    own = own_key(scrub(key, store.never_store), o.id)
    for revision in o.revisions:
        found = existing.get((str(o.id), str(revision.version)))
        if found is not None:
            return own if found.key == scrub(own, store.never_store) else key
    stored = scrub(key, store.never_store)
    return own if any((stored, space) in held for space in key_spaces((scope,))) else key


def _invalidate(
    store: Store,
    o: Observation,
    final: Revision,
    latest: Memory | None,
    existing: dict[tuple[str, str], Memory],
    now: datetime,
    dry_run: bool,
    result: Result,
) -> bool:
    """Whether the observation's memory was invalidated, or a dry run would invalidate it."""
    assert o.ended is not None
    if dry_run:
        found = existing.get((str(o.id), str(final.version)))
        if found is None or (found.invalidated_at is None and found.superseded_by is None):
            result.invalidated += 1
            return True
        return False
    if latest is None or latest.source.get("version") != str(final.version):
        return False  # its last revision is not in the store; that was reported
    try:
        gone = store.invalidate(latest.id, o.ended, now)
    except StoreError as e:
        result.refused.append(f"engram {o.id} deletion: {e}")
        return False
    if gone is not None:
        result.invalidated += 1
    return gone is not None
