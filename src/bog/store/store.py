"""The store: memory files under one lock, with ids and supersession.

A memory is immutable once written, except for the two fields that mark it
superseded (`superseded_by`, `invalidated_at`). An update writes a new
memory that supersedes the head of the old one's chain; `restore` writes a
copy of an older memory the same way, so as-of answers never change. A save
without a target supersedes nothing: it starts a new chain. `rescope` moves
current memories from one repo: or dir: scope to another the same way, each
copy keeping its original's `created`, so it replaces the original at every
time the original was valid.

A rebuild of the extracted layer retires the memories it replaces: their
files move unchanged from `memories/<kind>/` to `retired/<kind>/`, which
no search, listing or reindex reads, and their ids are never given again. A
chain whose next memory was retired ends at the memory before it, which
stays as it is, not current.

Writers hold one flock while they allocate an id, write, move or index
files. Readers never take it: they reconcile the index from the files.
"""

from __future__ import annotations

import fcntl
import os
import re
import tempfile
import warnings
from collections.abc import Collection, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Literal

from bog.mask import scrub
from bog.scopes import DIR_PREFIX, SCOPE_RE, ScopeError, fold, normalize, project_scope, shapes
from bog.store.files import (
    CHECKPOINT_STATUSES,
    KINDS,
    LAYERS,
    MAX_ID,
    Memory,
    MemoryFileError,
    SourceValue,
    filename,
    format_time,
    parse,
    render,
)
from bog.store.index import MEMORIES_DIR, SEARCH_LIMIT, FileError, Hit, Index, Listed

PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600
STATE_DIR = "state"
RETIRED_DIR = "retired"
# The one layer a rebuild replaces, and so the one that can be retired.
REBUILT_LAYER = "extracted"
LOCK_FILE = "store.lock"
COUNTER_FILE = "counter"
# A hand edit landing between reading a file and replacing it; past this
# many in a row, something other than a person is rewriting the file.
REWRITE_ATTEMPTS = 3


@dataclass(frozen=True)
class Draft:
    """A memory to write: the store adds the id, the times and supersession."""

    kind: str
    title: str
    summary: str = ""
    body: str = ""
    scope: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    status: str = ""
    created: datetime | None = None  # valid time; None is the save time
    source: Mapping[str, SourceValue] = field(default_factory=lambda: {"type": "explicit"})
    # Memories it disagrees with that stay current beside it.
    contradicts: tuple[int, ...] = ()


@dataclass(frozen=True)
class Changes:
    """Fields to change from a chain's head; None keeps the head's value."""

    kind: str | None = None
    title: str | None = None
    summary: str | None = None
    body: str | None = None
    scope: tuple[str, ...] | None = None
    tags: tuple[str, ...] | None = None
    status: str | None = None
    created: datetime | None = None  # valid time; None is the save time


@dataclass(frozen=True)
class Stored:
    """A memory as the store holds it now."""

    memory: Memory
    status: Literal["current", "superseded", "retired"]


@dataclass(frozen=True)
class Version:
    """Changes whenever a memory is written, marked, edited, removed or
    retired: the index's newest file time and file count after a reconcile,
    and the newest time of `retired/` and its kind directories, which a move
    into them changes though the moved file keeps its own."""

    newest_ns: int
    files: int
    retired_ns: int


@dataclass(frozen=True)
class Status:
    memories: int
    current: int
    errors: list[FileError]
    listed_only: list[Listed]
    cycles: list[tuple[int, ...]]


class StoreError(ValueError):
    """A write the store refuses."""


class StoreWarning(UserWarning):
    """A write that landed, with something its caller should know."""


def write_temp(target: Path, text: str) -> Path:
    """A durable temp file beside the target, named with a dot so the index skips it."""
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")  # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def write_atomic(path: Path, text: str) -> None:
    tmp = write_temp(path, text)
    try:
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class Store:
    def __init__(self, root: Path, never_store: Iterable[re.Pattern[str]] = ()) -> None:
        self.root = root
        self.never_store = tuple(never_store)
        root.mkdir(mode=PRIVATE_DIR, parents=True, exist_ok=True)
        for name in (MEMORIES_DIR, STATE_DIR):
            (root / name).mkdir(mode=PRIVATE_DIR, exist_ok=True)
        self.index = Index(root)

    def close(self) -> None:
        self.index.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()

    @contextmanager
    def _lock(self) -> Generator[None]:
        fd = os.open(self.root / STATE_DIR / LOCK_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    # Reading
    #
    # Each read reconciles the index first. The reads given `reconcile=False`
    # skip that, for a caller that reconciled once and reads several times.

    def reconcile(self) -> None:
        self.index.reconcile()

    def get(self, memory_id: int) -> Memory | None:
        self.index.reconcile()
        return self.index.get(memory_id)

    def search(
        self,
        query: str,
        at: datetime | None = None,
        limit: int = SEARCH_LIMIT,
        hide: Collection[int] = (),
        *,
        reconcile: bool = True,
    ) -> list[Hit]:
        if reconcile:
            self.index.reconcile()
        return self.index.search(query, at, limit, hide)

    def ranks(self, query: str, at: datetime | None = None, limit: int = SEARCH_LIMIT) -> dict[int, float]:
        self.index.reconcile()
        return self.index.ranks(query, at, limit)

    def memories(self, at: datetime | None = None, kind: str | None = None) -> list[Memory]:
        self.index.reconcile()
        return self.index.memories(at, kind)

    def history(self, kind: str) -> list[Memory]:
        """Every memory of a kind, current or superseded, newest first."""
        self.index.reconcile()
        return self.index.history(kind)

    def head(self, memory_id: int) -> Memory:
        """The current end of a memory's chain; StoreError when it has none."""
        self.index.reconcile()
        return self._head(memory_id)

    def many(self, memory_ids: Iterable[int], *, reconcile: bool = True) -> dict[int, Stored]:
        """The memories of these ids, indexed or retired; an id the store
        holds neither way is left out."""
        if reconcile:
            self.index.reconcile()
        wanted = set(memory_ids)
        found = {i: self._stored(m, current) for i, (m, current) in self.index.many(wanted).items()}
        for memory_id in wanted - found.keys():
            if (memory := self.retired_memory(memory_id)) is not None:
                found[memory_id] = Stored(memory, "retired")
        return found

    def chain(self, memory_id: int, *, reconcile: bool = True) -> list[Stored]:
        """Every memory a memory's supersession chain holds, oldest first,
        retired ones included: forward as `head` walks, raising on a loop,
        and back through each member's `supersedes` and the memories whose
        file names it as their successor. Empty for an unknown id; a
        successor that does not exist ends the chain."""
        if reconcile:
            self.index.reconcile()
        start = self._one(memory_id)
        if start is None:
            return []
        found = {start.memory.id: start}
        memory = start.memory
        while True:
            successor_id = memory.superseded_by
            if successor_id is None:
                successor_id = self.index.superseder(memory.id)
            if successor_id is None or (successor := self._one(successor_id)) is None:
                break
            if successor_id in found:
                raise StoreError(f"the supersession chain of bog:{memory_id} loops")
            found[successor_id] = successor
            memory = successor.memory
        behind = list(found.values())
        while behind:
            memory = behind.pop().memory
            earlier = [self._one(i) for i in memory.supersedes]
            earlier += [self._one(m.id) for m in self.index.marked_superseded_by(memory.id)]
            for stored in earlier:
                if stored is not None and stored.memory.id not in found:
                    found[stored.memory.id] = stored
                    behind.append(stored)
        return sorted(found.values(), key=lambda s: (s.memory.created, s.memory.id))

    def captured(
        self, session: str, *, reconcile: bool = True, retired: Iterable[Memory] | None = None
    ) -> list[Stored]:
        """The memories whose `source.session` is this session, extracted
        lessons and summaries, retired ones included, oldest first. A caller
        that keeps `retired_memories` gives them, sparing a scan of `retired/`."""
        if reconcile:
            self.index.reconcile()
        retired = self.retired_memories() if retired is None else retired
        found = [self._stored(m, current) for m, current in self.index.captured(session)]
        found += [Stored(m, "retired") for m in retired if m.source.get("session") == session]
        return sorted(found, key=lambda s: (s.memory.created, s.memory.id))

    def captured_counts(self, *, reconcile: bool = True, retired: Iterable[Memory] | None = None) -> dict[str, int]:
        """How many memories each session's captures hold, as `captured` counts them."""
        if reconcile:
            self.index.reconcile()
        counts = self.index.captured_counts()
        for memory in self.retired_memories() if retired is None else retired:
            if isinstance(session := memory.source.get("session"), str):
                counts[session] = counts.get(session, 0) + 1
        return counts

    def version(self, *, reconcile: bool = True) -> Version:
        if reconcile:
            self.index.reconcile()
        newest_ns, files = self.index.version()
        retired = self.root / RETIRED_DIR
        retired_ns = 0
        for directory in (retired, *retired.glob("*/")):
            try:
                retired_ns = max(retired_ns, directory.stat().st_mtime_ns)
            except FileNotFoundError:
                continue
        return Version(newest_ns, files, retired_ns)

    def retired_memory(self, memory_id: int) -> Memory | None:
        """A memory a rebuild retired; None when no readable retired file holds it."""
        for path in self._retired_paths(memory_id):
            memory = _read(path)
            if memory is not None and memory.id == memory_id:
                return memory
        return None

    def retired_memories(self) -> list[Memory]:
        """Every readable retired memory, by id."""
        found = (_read(p) for p in (self.root / RETIRED_DIR).glob("*/*.md") if not p.name.startswith("."))
        return sorted((m for m in found if m is not None), key=lambda m: m.id)

    def _one(self, memory_id: int) -> Stored | None:
        return self.many([memory_id], reconcile=False).get(memory_id)

    @staticmethod
    def _stored(memory: Memory, current: bool) -> Stored:
        return Stored(memory, "current" if current else "superseded")

    def status(self) -> Status:
        self.index.reconcile()
        memories, current = self.index.counts()
        cycles = self.index.cycles()
        in_cycles = {memory_id for cycle in cycles for memory_id in cycle}
        listed_only = [listed for listed in self.index.listed_only() if listed.memory_id not in in_cycles]
        return Status(memories, current, self.index.errors(), listed_only, cycles)

    # Writing

    def save(self, draft: Draft, now: datetime) -> Memory:
        """Write a memory that starts a new chain."""
        draft = self.checked(draft, now)
        with self._lock():
            self.index.reconcile()
            return self._write(draft, None, now)

    def supersede(self, old_id: int, draft: Draft, now: datetime) -> Memory:
        draft = self.checked(draft, now)
        with self._lock():
            self.index.reconcile()
            return self._write(draft, old_id, now)

    def revise(self, old_id: int, changes: Changes, now: datetime) -> Memory:
        """Supersede the head of a memory's chain with the head plus the
        changes. The head is read under the lock, so an edit that lands
        meanwhile is built on, not reverted."""
        with self._lock():
            self.index.reconcile()
            head = self._head(old_id)
            given: dict[str, object] = {
                f.name: value for f in fields(changes) if (value := getattr(changes, f.name)) is not None
            }
            draft = replace(
                Draft(head.kind, head.title, head.summary, head.body, head.scope, head.tags, head.status),
                **given,
            )
            return self._write(self.checked(draft, now), old_id, now)

    def restore(self, old_id: int, now: datetime) -> Memory:
        """Write a copy of an older memory that supersedes its chain's head."""
        with self._lock():
            self.index.reconcile()
            old = self.index.get(old_id)
            if old is None:
                raise StoreError(f"no memory bog:{old_id}")
            if old.invalidated_at is None and self._head(old_id).id == old_id:
                raise StoreError(f"bog:{old_id} is already current")
            source = {"type": "explicit", "restored_from": str(old.id)}
            draft = Draft(old.kind, old.title, old.summary, old.body, old.scope, old.tags, old.status, None, source)
            return self._write(self.checked(draft, now), old_id, now)

    def invalidate(self, memory_id: int, at: datetime, now: datetime) -> Memory | None:
        """End a current memory's valid time with no successor, as a deletion
        does; None, with nothing changed, for a memory that is not current."""
        if at.tzinfo is None:
            raise StoreError(f"the invalidation time has no timezone: {at}")
        if at > now:
            raise StoreError(f"the invalidation time is later than now: {format_time(at)}")
        with self._lock():
            self.index.reconcile()
            memory = self.index.get(memory_id)
            if memory is None:
                raise StoreError(f"no memory bog:{memory_id}")
            if self._head(memory_id).id != memory_id or memory.invalidated_at is not None:
                return None
            if at < memory.created:
                raise StoreError(f"the invalidation time is earlier than its created: {format_time(at)}")
            self._mark_superseded(memory_id, None, at)
            return self.index.get(memory_id)

    def rescope(self, old: str, new: str, now: datetime, dry_run: bool = False) -> list[Memory]:
        """Supersede every current memory holding the old scope, in any
        letter case, with a copy holding the new one in its place; the
        memories replaced, or in a dry run those that would be. The copy
        keeps every field but `written_at`, `created` included, so it wins
        the tie and an as-of read at any past time finds it; of its
        `contradicts`, only the memories the store still holds, since a
        rebuild retires some. Every copy is checked before the first is
        written."""
        old, new = (self._project_scope(text, side) for text, side in ((old, "old"), (new, "new")))
        if fold(old) == fold(new):
            raise StoreError("the old and new scopes are the same scope")
        if new.startswith(DIR_PREFIX) and (withheld := scrub(new, self.never_store)) != new:
            raise StoreError(f"the new scope {withheld!r} holds never_store text")
        with self._lock():
            self.index.reconcile()
            found = [m for m in self.index.memories() if fold(old) in (fold(s) for s in m.scope)]
            drafts = [(m.id, self.checked(self._rescoped(m, old, new), now)) for m in found]
            if not dry_run:
                for memory_id, draft in drafts:
                    self._write(draft, memory_id, now)
            return found

    @staticmethod
    def _project_scope(text: str, side: str) -> str:
        try:
            return project_scope(text)
        except ScopeError as e:
            raise StoreError(f"the {side} scope {e}") from None

    def _rescoped(self, memory: Memory, old: str, new: str) -> Draft:
        """With the lock held and the index reconciled."""
        replaced = [new if fold(s) == fold(old) else s for s in memory.scope]
        first = next(i for i, s in enumerate(replaced) if fold(s) == fold(new))
        scope = tuple(s for i, s in enumerate(replaced) if i == first or fold(s) != fold(new))
        return Draft(
            memory.kind,
            memory.title,
            memory.summary,
            memory.body,
            scope,
            memory.tags,
            memory.status,
            memory.created,
            memory.source,
            tuple(i for i in memory.contradicts if self.index.get(i) is not None),
        )

    def retire(self, memory_ids: Iterable[int]) -> int:
        """Move extracted memories to `retired/<kind>/`, their files unchanged;
        the number moved. A memory already gone is skipped, so retiring again
        moves nothing; any other layer is refused before anything moves."""
        with self._lock():
            self.index.reconcile()
            found = [m for m in (self.index.get(i) for i in dict.fromkeys(memory_ids)) if m is not None]
            for memory in found:
                if memory.layer != REBUILT_LAYER:
                    raise StoreError(f"bog:{memory.id} is not extracted: only the extracted layer is retired")
            for memory in found:
                path = self.index.path(memory.id)
                assert path is not None  # indexed, under the lock
                directory = self.root / RETIRED_DIR / memory.kind
                for d in (directory.parent, directory):
                    d.mkdir(mode=PRIVATE_DIR, exist_ok=True)
                os.replace(path, directory / path.name)
                self.index.remove(path)
            return len(found)

    def reserve(self, below: int) -> None:
        """Never allocate an id below this one."""
        with self._lock():
            counter = self.root / STATE_DIR / COUNTER_FILE
            if self._counter(counter) < below:
                write_atomic(counter, f"{below}\n")

    def reindex(self) -> int:
        """Rebuild the index from the files; the number of memories indexed."""
        with self._lock():
            self.index.rebuild()
            return self.index.counts()[0]

    def checked(self, draft: Draft, now: datetime) -> Draft:
        """The draft through the write-path filters, then validated."""

        def clean(text: str) -> str:
            return scrub(text, self.never_store)

        tags = tuple(t for t in (clean(tag) for tag in draft.tags) if t)
        # Not type: it is one of LAYERS, checked below.
        source = {
            k: v if k == "type" else tuple(clean(i) for i in v) if isinstance(v, tuple) else clean(v)
            for k, v in draft.source.items()
        }
        draft = replace(
            draft,
            title=clean(draft.title),
            summary=clean(draft.summary),
            body=clean(draft.body),
            scope=tuple(normalize(s) for s in draft.scope),
            tags=tags,
            source=source,
        )
        if draft.kind not in KINDS:
            raise StoreError(f"kind must be one of {', '.join(KINDS)}: {clean(draft.kind)!r}")
        if not draft.title:
            raise StoreError("a memory needs a title")
        for s in draft.scope:
            # A credential can fit the plain shape; masking would change it, so it is refused.
            if not SCOPE_RE.fullmatch(s) or scrub(s, ()) != s:
                raise StoreError(f"scope {clean(s)!r} is not {shapes(s)}")
            # A path carries folder names, such as a client's, that the user may have asked never to store.
            if s.startswith(DIR_PREFIX) and (withheld := scrub(s, self.never_store)) != s:
                raise StoreError(f"scope {withheld!r} holds never_store text")
        if draft.kind == "checkpoint":
            if draft.status not in CHECKPOINT_STATUSES:
                statuses = " or ".join(CHECKPOINT_STATUSES)
                raise StoreError(f"a checkpoint's status is {statuses}: {clean(draft.status)!r}")
        elif draft.status:
            raise StoreError("only a checkpoint has a status")
        if draft.created is not None and draft.created.tzinfo is None:
            raise StoreError(f"created has no timezone: {draft.created}")
        # A future valid time would make every later update of its chain superseded on arrival.
        if draft.created is not None and draft.created > now:
            raise StoreError(f"created is later than now: {format_time(draft.created)}")
        if draft.source.get("type") not in LAYERS:
            raise StoreError(f"source.type must be one of {', '.join(LAYERS)}")
        return draft

    def _write(self, draft: Draft, target: int | None, now: datetime) -> Memory:
        """With the lock held and the index reconciled."""
        head = None if target is None else self._head(target)
        for other in draft.contradicts:
            if self.index.get(other) is None:
                raise StoreError(f"no memory bog:{other}")
        created = now if draft.created is None else draft.created
        memory = Memory(
            id=self._next_id(),
            kind=draft.kind,
            title=draft.title,
            summary=draft.summary,
            created=created,
            written_at=now,
            source=dict(draft.source),
            scope=draft.scope,
            tags=draft.tags,
            status=draft.status,
            contradicts=draft.contradicts,
            body=draft.body,
        )
        if head is not None:
            # A tie goes to the new write: it is the later word on the matter.
            if created >= head.created:
                memory = replace(memory, supersedes=(head.id,))
            else:
                # It lost the race to a later memory, or was backdated behind
                # its head: it ends where the head begins.
                memory = replace(memory, superseded_by=head.id, invalidated_at=head.created)
        directory = self.root / MEMORIES_DIR / memory.kind
        directory.mkdir(mode=PRIVATE_DIR, exist_ok=True)
        path = directory / filename(memory)
        # The new memory first: a crash before the head is marked leaves a
        # head that only the new memory's supersedes marks, which the index
        # honours, not a head pointing at a memory that never landed.
        write_atomic(path, render(memory))
        self.index.update(path)
        for head_id in memory.supersedes:
            try:
                self._mark_superseded(head_id, memory.id, created)
            except (StoreError, OSError) as e:
                # Raising would report a save that landed as failed, and a retry would save it twice.
                warnings.warn(
                    f"bog:{memory.id} is saved, but bog:{head_id} is not marked superseded by it: {e}",
                    StoreWarning,
                    stacklevel=3,
                )
        return memory

    def _head(self, memory_id: int) -> Memory:
        memory = self.index.get(memory_id)
        if memory is None:
            raise StoreError(f"no memory bog:{memory_id}")
        seen = {memory.id}
        while True:
            # A head a writer did not mark is followed through the memory that supersedes it.
            successor_id = memory.superseded_by
            if successor_id is None:
                successor_id = self.index.superseder(memory.id)
            if successor_id is None:
                return memory
            successor = self.index.get(successor_id)
            if successor is None and self._retired(successor_id):
                # Its successor was replaced by a rebuild: the chain ends here, not current.
                return memory
            if successor is None:
                raise StoreError(f"bog:{memory.id} is superseded by bog:{successor_id}, which does not exist")
            if successor.id in seen:
                raise StoreError(f"the supersession chain of bog:{memory_id} loops")
            seen.add(successor.id)
            memory = successor

    def _retired(self, memory_id: int) -> bool:
        return bool(self._retired_paths(memory_id))

    def _retired_paths(self, memory_id: int) -> list[Path]:
        return [
            p
            for p in (self.root / RETIRED_DIR).glob(f"*/{memory_id}*.md")
            if p.name == f"{memory_id}.md" or p.name.startswith(f"{memory_id}-")
        ]

    def _mark_superseded(self, memory_id: int, by: int | None, at: datetime) -> None:
        """Set the supersession fields on the file as it is now, so a hand
        edit made since the index last read it is kept. With no successor,
        only the invalidation time."""
        path = self.index.path(memory_id)
        if path is None:
            raise StoreError(f"no memory bog:{memory_id}")
        for _ in range(REWRITE_ATTEMPTS):
            raw = path.read_bytes()
            try:
                memory = parse(raw.decode("utf-8"))
            except (UnicodeDecodeError, MemoryFileError) as e:
                raise StoreError(f"{path}: {e}") from None
            if memory.id != memory_id:
                raise StoreError(f"{path} now holds bog:{memory.id}")
            invalidated = at if memory.invalidated_at is None else memory.invalidated_at
            superseded_by = memory.superseded_by if by is None else by
            tmp = write_temp(path, render(replace(memory, superseded_by=superseded_by, invalidated_at=invalidated)))
            if path.read_bytes() == raw:
                os.replace(tmp, path)
                self.index.update(path)
                return
            tmp.unlink()
        raise StoreError(f"{path} keeps changing")

    def _next_id(self) -> int:
        """Never reused: the counter only rises, and stays above every indexed id."""
        counter = self.root / STATE_DIR / COUNTER_FILE
        memory_id = max(self._counter(counter), self.index.max_id() + 1)
        if memory_id > MAX_ID:
            raise StoreError(f"no ids left: the next id {memory_id} is past {MAX_ID}")
        write_atomic(counter, f"{memory_id + 1}\n")
        return memory_id

    def _counter(self, counter: Path) -> int:
        try:
            text = counter.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = "1"
        if not text.isascii() or not text.isdigit():
            raise StoreError(f"{counter} does not hold a number: {text!r}")
        return int(text)


def _read(path: Path) -> Memory | None:
    try:
        return parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, MemoryFileError):
        return None
