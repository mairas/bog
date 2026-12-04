"""The store: memory files under one lock, with ids, keys and supersession.

A memory is immutable once written, except for the two fields that mark it
superseded (`superseded_by`, `invalidated_at`). An update writes a new
memory that supersedes the head of the old one's chain; `restore` writes a
copy of an older memory the same way, so as-of answers never change.

Writers hold one flock while they allocate an id, write files and index
them. Readers never take it: they reconcile the index from the files.
"""

from __future__ import annotations

import fcntl
import os
import re
import tempfile
import warnings
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from types import TracebackType

from bog.mask import scrub
from bog.scopes import DIR_PREFIX, KEY_SPACE_PREFIXES, SCOPE_RE, normalize, shapes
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
    key_spaces,
    parse,
    render,
)
from bog.store.index import MEMORIES_DIR, SEARCH_LIMIT, FileError, Hit, Index

PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600
STATE_DIR = "state"
LOCK_FILE = "store.lock"
COUNTER_FILE = "counter"
CHECKPOINT_KEY_RE = re.compile(r"wip/[A-Za-z0-9][A-Za-z0-9._-]*")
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
    key: str = ""
    status: str = ""
    created: datetime | None = None  # valid time; None is the save time
    source: Mapping[str, SourceValue] = field(default_factory=lambda: {"type": "explicit"})


@dataclass(frozen=True)
class Changes:
    """Fields to change from a chain's head; None keeps the head's value."""

    kind: str | None = None
    title: str | None = None
    summary: str | None = None
    body: str | None = None
    scope: tuple[str, ...] | None = None
    tags: tuple[str, ...] | None = None
    key: str | None = None
    status: str | None = None
    created: datetime | None = None  # valid time; None is the save time


@dataclass(frozen=True)
class Status:
    memories: int
    current: int
    errors: list[FileError]


class StoreError(ValueError):
    """A write the store refuses."""


class OutOfOrder(StoreError):
    """An in-order write whose valid time is earlier than a head it would
    supersede, in any of its key spaces; `head` is the latest such. Written
    anyway, it would be superseded on arrival while the head's predecessor
    stayed valid until the head: two memories at once in between."""

    def __init__(self, head: Memory, created: datetime) -> None:
        super().__init__(
            f"created {format_time(created)} is earlier than bog:{head.id}'s {format_time(head.created)}, the head"
        )
        self.head = head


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

    def get(self, memory_id: int) -> Memory | None:
        self.index.reconcile()
        return self.index.get(memory_id)

    def search(self, query: str, at: datetime | None = None, limit: int = SEARCH_LIMIT) -> list[Hit]:
        self.index.reconcile()
        return self.index.search(query, at, limit)

    def memories(self, at: datetime | None = None, kind: str | None = None) -> list[Memory]:
        self.index.reconcile()
        return self.index.memories(at, kind)

    def history(self) -> list[Memory]:
        """Every memory, current or not."""
        self.index.reconcile()
        return self.index.history()

    def status(self) -> Status:
        self.index.reconcile()
        memories, current = self.index.counts()
        return Status(memories, current, self.index.errors())

    # Writing

    def save(self, draft: Draft, now: datetime, *, in_order: bool = False) -> Memory:
        """Write a memory; one with a held key supersedes its holders. In
        order, one earlier than any of those holders is refused with OutOfOrder."""
        draft = self._checked(draft, now)
        with self._lock():
            self.index.reconcile()
            return self._write(draft, None, now, in_order)

    def supersede(self, old_id: int, draft: Draft, now: datetime, *, in_order: bool = False) -> Memory:
        draft = self._checked(draft, now)
        with self._lock():
            self.index.reconcile()
            return self._write(draft, old_id, now, in_order)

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
                Draft(head.kind, head.title, head.summary, head.body, head.scope, head.tags, head.key, head.status),
                **given,
            )
            return self._write(self._checked(draft, now), old_id, now)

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
            draft = Draft(
                old.kind, old.title, old.summary, old.body, old.scope, old.tags, old.key, old.status, None, source
            )
            return self._write(self._checked(draft, now), old_id, now)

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

    def _checked(self, draft: Draft, now: datetime) -> Draft:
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
            key=clean(draft.key),
            source=source,
        )
        if draft.kind not in KINDS:
            raise StoreError(f"kind must be one of {', '.join(KINDS)}: {draft.kind}")
        if not draft.title:
            raise StoreError("a memory needs a title")
        for s in draft.scope:
            # A credential can fit the plain shape; masking would change it, so it is refused.
            masked = scrub(s, ())
            if not SCOPE_RE.fullmatch(s) or masked != s:
                raise StoreError(f"scope {masked!r} is not {shapes(s)}")
            # A path carries folder names, such as a client's, that the user may have asked never to store.
            if s.startswith(DIR_PREFIX) and (withheld := scrub(s, self.never_store)) != s:
                raise StoreError(f"scope {withheld!r} holds never_store text")
        if draft.kind == "checkpoint":
            if not CHECKPOINT_KEY_RE.fullmatch(draft.key):
                raise StoreError(f"a checkpoint's key is wip/<slug>: {draft.key!r}")
            if draft.status not in CHECKPOINT_STATUSES:
                raise StoreError(f"a checkpoint's status is {' or '.join(CHECKPOINT_STATUSES)}: {draft.status!r}")
        elif draft.status:
            raise StoreError("only a checkpoint has a status")
        if draft.key and any(sum(s.startswith(p) for s in draft.scope) > 1 for p in KEY_SPACE_PREFIXES):
            raise StoreError("a memory with a key has at most one repo and one dir scope: its key spaces")
        if draft.created is not None and draft.created.tzinfo is None:
            raise StoreError(f"created has no timezone: {draft.created}")
        # A future valid time would make every later save to its key superseded on arrival.
        if draft.created is not None and draft.created > now:
            raise StoreError(f"created is later than now: {format_time(draft.created)}")
        if draft.source.get("type") not in LAYERS:
            raise StoreError(f"source.type must be one of {', '.join(LAYERS)}")
        return draft

    def _write(self, draft: Draft, target: int | None, now: datetime, in_order: bool = False) -> Memory:
        """With the lock held and the index reconciled. A keyed save
        supersedes the key's holder in each of its key spaces."""
        heads = [] if target is None else [self._head(target)]
        if draft.key:
            holders = self.index.key_holders(draft.key, key_spaces(draft.scope))
            for holder in holders:
                if heads and holder.id != heads[0].id:
                    raise StoreError(f"key {draft.key} is held by bog:{holder.id}, outside the chain of bog:{target}")
            if not heads:
                heads = holders
        created = now if draft.created is None else draft.created
        later = [h for h in heads if created < h.created]
        if in_order and later:
            raise OutOfOrder(max(later, key=lambda h: (h.created, h.id)), created)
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
            key=draft.key,
            status=draft.status,
            body=draft.body,
        )
        # A tie goes to the new write: it is the later word on the matter.
        memory = replace(memory, supersedes=tuple(sorted(h.id for h in heads if created >= h.created)))
        if later:
            # It lost the race to a later memory, or was backdated behind one.
            # It ends at the earliest, which takes over its key there; the chain
            # leads to the newest, the key's current holder.
            latest = max(later, key=lambda h: (h.created, h.id))
            ends = min(h.created for h in later)
            memory = replace(memory, superseded_by=latest.id, invalidated_at=ends)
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
            if successor is None:
                raise StoreError(f"bog:{memory.id} is superseded by bog:{successor_id}, which does not exist")
            if successor.id in seen:
                raise StoreError(f"the supersession chain of bog:{memory_id} loops")
            seen.add(successor.id)
            memory = successor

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
