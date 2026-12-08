"""The derived index: SQLite with an FTS5 table over the memory files.

The files are the truth and the index a cache of them. A reader brings it up
to date by comparing each file's (path, mtime_ns, size) with the index and
reading only the files that differ; a writer indexes its own writes. `bog
reindex` rebuilds the index in place, and an index of another schema
version is rebuilt when opened. A deleted index is rebuilt by the next
reader, but deleting it is safe only while no bog process runs: a process
holding it open makes every other opener fail with a disk I/O error. A file
that cannot be read as a memory, or that repeats another file's id, gets an
error row instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from bog.store.files import Memory, MemoryFileError, parse

INDEX_FILE = "index.sqlite"
MEMORIES_DIR = "memories"
PRIVATE_FILE = 0o600
# Title, summary, tags and body; starting values that the harness tunes.
BM25_WEIGHTS = (10.0, 5.0, 3.0, 1.0)
SEARCH_LIMIT = 10
BUSY_TIMEOUT_S = 30.0
WAL_RETRY_S = 0.01
# A double-quoted phrase, or a run of non-space characters.
TERM_RE = re.compile(r'"([^"]*)"|(\S+)')
# Each phrase adds to a query's cost, and one whitespace-free word of
# back-to-back quoted strings is many phrases.
MAX_QUERY_PHRASES = 200
FRONTMATTER_END = "\n---"
# A file's `source:`, in the flow style the store writes or the block style of a hand edit.
SOURCE_RE = re.compile(r"^source:(?: \{(?P<flow>.*)\}|(?P<block>(?:\n  .*)*))$", re.M)
SOURCE_SESSION_RE = re.compile(r"(?:^|, |\n  )session: ('?)(?P<session>[^,'\n]*)\1(?=,|\n|$)")
# Raised when the schema, or what a row derives from a file, changes: an index
# of another version is dropped and rebuilt from the files.
INDEX_VERSION = 2

SCHEMA = {
    "files": """CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY,
        mtime_ns INTEGER NOT NULL,
        size INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        id INTEGER,
        error TEXT
    )""",
    "memories": """CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY,
        path TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL,
        created TEXT NOT NULL,
        invalidated_at TEXT,
        superseded_by INTEGER,
        text TEXT NOT NULL
    )""",
    # Each indexed memory's `supersedes`: a memory listed there is superseded
    # even when a writer stopped before marking its file.
    "supersessions": """CREATE TABLE IF NOT EXISTS supersessions (
        id INTEGER NOT NULL,
        superseded INTEGER NOT NULL
    )""",
    "supersessions_superseded": "CREATE INDEX IF NOT EXISTS supersessions_superseded ON supersessions (superseded)",
    "fts": """CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5 (
        title, summary, tags, body, tokenize = 'unicode61 remove_diacritics 2', prefix = '2 3'
    )""",
}
# Tables of earlier versions that this one no longer has: a rebuild drops them.
RETIRED_TABLES = ("key_spaces",)
CURRENT = (
    "m.superseded_by IS NULL AND m.invalidated_at IS NULL"
    " AND NOT EXISTS (SELECT 1 FROM supersessions s WHERE s.superseded = m.id)"
)
AS_OF = (
    "m.created <= :t AND (m.invalidated_at IS NULL OR m.invalidated_at > :t)"
    " AND NOT EXISTS (SELECT 1 FROM supersessions s JOIN memories n ON n.id = s.id"
    " WHERE s.superseded = m.id AND n.created <= :t)"
)


@dataclass(frozen=True)
class Hit:
    memory: Memory
    rank: float  # bm25: lower is better


@dataclass(frozen=True)
class FileError:
    path: Path
    error: str


@dataclass(frozen=True)
class Listed:
    """A memory that only other memories' `supersedes` mark as superseded."""

    memory_id: int
    listed_by: tuple[int, ...]


def index_time(t: datetime) -> str:
    """Fixed width, so that times compare as strings."""
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def fts_query(query: str) -> str:
    """Each distinct term an FTS5 phrase, ORed: no word in a query is an
    operator. FTS5 ends a query string at a NUL, so a NUL separates words; a
    repeated term is dropped and the phrases are capped, because each adds
    to the query's cost."""
    query = query.replace("\0", " ")
    terms = [m.group(1) if m.group(1) is not None else m.group(2) for m in TERM_RE.finditer(query)]
    distinct: dict[str, str] = {}
    for term in terms:
        if len(distinct) == MAX_QUERY_PHRASES:
            break
        if any(c.isalnum() for c in term):
            distinct.setdefault(term.casefold(), term)
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in distinct.values())


class Index:
    def __init__(self, root: Path) -> None:
        self.memories_dir = root / MEMORIES_DIR
        path = root / INDEX_FILE
        # SQLite gives the WAL and shared-memory files the database file's mode.
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, PRIVATE_FILE))
        self.db = sqlite3.connect(path, timeout=BUSY_TIMEOUT_S, isolation_level=None)
        self._use_wal()
        # The write lock only to create the schema: readers opening the index
        # then do not wait behind a writer or a reindex.
        if not self._has_schema():
            with self._transaction():
                if not self._has_schema():
                    self._create_schema()

    def _has_schema(self) -> bool:
        if self.db.execute("PRAGMA user_version").fetchone()[0] != INDEX_VERSION:
            return False
        names = list(SCHEMA)
        found = self.db.execute(
            f"SELECT count(*) FROM sqlite_master WHERE name IN ({', '.join('?' * len(names))})", names
        ).fetchone()[0]
        return found == len(names)

    def _create_schema(self) -> None:
        """With the write lock held. Dropping the files table too makes the
        next reconcile index every file."""
        for name, statement in SCHEMA.items():
            if " TABLE " in statement:
                self.db.execute(f"DROP TABLE IF EXISTS {name}")
        for name in RETIRED_TABLES:
            self.db.execute(f"DROP TABLE IF EXISTS {name}")
        for statement in SCHEMA.values():
            self.db.execute(statement)
        self.db.execute(f"PRAGMA user_version = {INDEX_VERSION}")

    def _use_wal(self) -> None:
        """Switching a new database to WAL fails at once, without waiting on
        the busy timeout, while another process is switching it too."""
        deadline = time.monotonic() + BUSY_TIMEOUT_S
        while True:
            try:
                self.db.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.monotonic() > deadline:
                    raise
                time.sleep(WAL_RETRY_S)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Index:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Generator[None]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def reconcile(self) -> None:
        """Index the files that changed since the index last saw them."""
        # The rows before the scan: a file a writer saves and indexes between
        # the two is then new to the scan, not a row whose file is gone.
        known: dict[str, tuple[int, int]] = {}
        duplicates: list[str] = []
        for path, mtime_ns, size, duplicate in self.db.execute(
            "SELECT path, mtime_ns, size, id IS NOT NULL AND error IS NOT NULL FROM files"
        ):
            known[path] = (mtime_ns, size)
            if duplicate:
                duplicates.append(path)
        on_disk = self._scan()
        duplicates = [p for p in duplicates if p in on_disk]
        gone = [p for p in known if p not in on_disk]
        changed = [p for p, st in on_disk.items() if known.get(p) != st]
        if not gone and not changed:
            return
        with self._transaction():
            for path in gone:
                self._forget(path)
            # A duplicate is read again whenever anything changed: a change
            # elsewhere may have freed the id it repeats.
            for path in sorted({*changed, *duplicates}):
                self._index(path)

    def rebuild(self) -> None:
        with self._transaction():
            self.db.execute("DELETE FROM files")
            self.db.execute("DELETE FROM memories")
            self.db.execute("DELETE FROM supersessions")
            self.db.execute("DELETE FROM fts")
            for path in sorted(self._scan()):
                self._index(path)

    def update(self, path: Path) -> None:
        """Index one file a writer has just written."""
        with self._transaction():
            self._index(path.relative_to(self.memories_dir).as_posix())

    def remove(self, path: Path) -> None:
        """Forget one file a writer has just moved away."""
        with self._transaction():
            self._forget(path.relative_to(self.memories_dir).as_posix())

    def _scan(self) -> dict[str, tuple[int, int]]:
        found: dict[str, tuple[int, int]] = {}
        for path in self.memories_dir.rglob("*.md"):
            # A dot name is a writer's temp file.
            if path.name.startswith("."):
                continue
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                found[path.relative_to(self.memories_dir).as_posix()] = (st.st_mtime_ns, st.st_size)
        return found

    def _forget(self, path: str) -> None:
        self._drop_memory(path)
        self.db.execute("DELETE FROM files WHERE path = ?", (path,))

    def _drop_memory(self, path: str) -> None:
        self.db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM memories WHERE path = ?)", (path,))
        self.db.execute("DELETE FROM supersessions WHERE id IN (SELECT id FROM memories WHERE path = ?)", (path,))
        self.db.execute("DELETE FROM memories WHERE path = ?", (path,))

    def _file_row(self, path: str, st: os.stat_result, sha: str, memory_id: int | None, error: str | None) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO files (path, mtime_ns, size, sha256, id, error) VALUES (?, ?, ?, ?, ?, ?)",
            (path, st.st_mtime_ns, st.st_size, sha, memory_id, error),
        )

    def _error_row(self, path: str, error: str) -> None:
        """For a file that cannot be read: no size or time, so the next scan reads it again."""
        self.db.execute(
            "INSERT OR REPLACE INTO files (path, mtime_ns, size, sha256, id, error) VALUES (?, -1, -1, '', NULL, ?)",
            (path, error),
        )

    def _index(self, path: str) -> None:
        try:
            with (self.memories_dir / path).open("rb") as f:
                raw = f.read()
                st = os.fstat(f.fileno())
        except FileNotFoundError:
            self._forget(path)
            return
        except OSError as e:
            self._drop_memory(path)
            self._error_row(path, f"cannot read: {e.strerror}")
            return
        sha = hashlib.sha256(raw).hexdigest()
        previous = self.db.execute("SELECT sha256, error FROM files WHERE path = ?", (path,)).fetchone()
        if previous == (sha, None):
            self.db.execute(
                "UPDATE files SET mtime_ns = ?, size = ? WHERE path = ?", (st.st_mtime_ns, st.st_size, path)
            )
            return
        self._drop_memory(path)
        try:
            text = raw.decode("utf-8")
            memory = parse(text)
        except UnicodeDecodeError:
            self._file_row(path, st, sha, None, "not UTF-8 text")
            return
        except MemoryFileError as e:
            self._file_row(path, st, sha, None, str(e))
            return
        holder = self.db.execute("SELECT path FROM memories WHERE id = ?", (memory.id,)).fetchone()
        if holder is not None:
            self._file_row(path, st, sha, memory.id, f"duplicate id {memory.id}: also in {holder[0]}")
            return
        self.db.execute(
            "INSERT INTO memories (id, path, kind, created, invalidated_at, superseded_by, text)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                memory.id,
                path,
                memory.kind,
                index_time(memory.created),
                None if memory.invalidated_at is None else index_time(memory.invalidated_at),
                memory.superseded_by,
                text,
            ),
        )
        self.db.executemany(
            "INSERT INTO supersessions (id, superseded) VALUES (?, ?)", ((memory.id, s) for s in memory.supersedes)
        )
        self.db.execute(
            "INSERT INTO fts (rowid, title, summary, tags, body) VALUES (?, ?, ?, ?, ?)",
            (memory.id, memory.title, memory.summary, " ".join(memory.tags), memory.body),
        )
        self._file_row(path, st, sha, memory.id, None)

    def path(self, memory_id: int) -> Path | None:
        row = self.db.execute("SELECT path FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return None if row is None else self.memories_dir / row[0]

    def get(self, memory_id: int) -> Memory | None:
        row = self.db.execute("SELECT text FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return None if row is None else parse(row[0])

    def search(
        self, query: str, at: datetime | None = None, limit: int = SEARCH_LIMIT, hide: Collection[int] = ()
    ) -> list[Hit]:
        """Current memories, or those valid at a time, best first, but those in `hide`."""
        return [Hit(parse(text), rank) for text, rank in self._search("m.text", query, at, limit, hide)]

    def ranks(self, query: str, at: datetime | None = None, limit: int = SEARCH_LIMIT) -> dict[int, float]:
        """The search's ids and ranks, without reading the memories."""
        return {memory_id: rank for memory_id, rank in self._search("m.id", query, at, limit)}

    def _search(
        self, column: str, query: str, at: datetime | None, limit: int, hide: Collection[int] = ()
    ) -> Iterable[sqlite3.Row]:
        match = fts_query(query)
        if not match:
            return ()
        weights = ", ".join(str(w) for w in BM25_WEIGHTS)
        hidden = " AND m.id NOT IN (SELECT value FROM json_each(:hide))" if hide else ""
        return self.db.execute(
            f"SELECT {column}, bm25(fts, {weights}) AS rank FROM fts JOIN memories m ON m.id = fts.rowid"
            f" WHERE fts MATCH :match AND {CURRENT if at is None else AS_OF}{hidden}"
            " ORDER BY rank, m.created DESC LIMIT :limit",
            {
                "match": match,
                "limit": limit,
                "t": None if at is None else index_time(at),
                "hide": json.dumps(sorted(hide)),
            },
        )

    def memories(self, at: datetime | None = None, kind: str | None = None) -> list[Memory]:
        """Current memories, or those valid at a time, newest first."""
        rows = self.db.execute(
            f"SELECT m.text FROM memories m WHERE {CURRENT if at is None else AS_OF}"
            " AND (:kind IS NULL OR m.kind = :kind) ORDER BY m.created DESC, m.id DESC",
            {"kind": kind, "t": None if at is None else index_time(at)},
        )
        return [parse(text) for (text,) in rows]

    def history(self, kind: str) -> list[Memory]:
        """Every memory of a kind, current or not, newest first."""
        rows = self.db.execute(
            "SELECT m.text FROM memories m WHERE m.kind = ? ORDER BY m.created DESC, m.id DESC", (kind,)
        )
        return [parse(text) for (text,) in rows]

    def many(self, memory_ids: Iterable[int]) -> dict[int, tuple[Memory, bool]]:
        """The indexed memories of these ids, each with whether it is current."""
        rows = self.db.execute(
            f"SELECT m.text, {CURRENT} FROM memories m WHERE m.id IN (SELECT value FROM json_each(?))",
            (json.dumps(sorted(set(memory_ids))),),
        )
        found = ((parse(text), bool(current)) for text, current in rows)
        return {m.id: (m, current) for m, current in found}

    def captured(self, session: str) -> list[tuple[Memory, bool]]:
        """The memories whose `source.session` is this session, each with
        whether it is current, oldest first. The text match only narrows the
        rows: a body or title can name the session too."""
        if not session:
            return []
        rows = self.db.execute(
            f"SELECT m.text, {CURRENT} FROM memories m WHERE instr(m.text, ?) > 0 ORDER BY m.created, m.id",
            (session,),
        )
        found = ((parse(text), bool(current)) for text, current in rows)
        return [(m, current) for m, current in found if m.source.get("session") == session]

    def captured_counts(self) -> dict[str, int]:
        """How many memories, current or not, each session's `source.session`
        names: read from the source line of each file's frontmatter, since
        parsing every file would take seconds."""
        counts: dict[str, int] = {}
        for (text,) in self.db.execute("SELECT text FROM memories WHERE instr(text, 'session: ') > 0"):
            if (session := source_session(text)) is not None:
                counts[session] = counts.get(session, 0) + 1
        return counts

    def marked_superseded_by(self, memory_id: int) -> list[Memory]:
        """The memories whose own file names this one as their successor."""
        rows = self.db.execute("SELECT text FROM memories WHERE superseded_by = ? ORDER BY created, id", (memory_id,))
        return [parse(text) for (text,) in rows]

    def version(self) -> tuple[int, int]:
        """The newest file time and the number of files the index holds:
        any write, move or edit a reconcile has seen changes one of them."""
        return self.db.execute("SELECT coalesce(max(mtime_ns), 0), count(*) FROM files").fetchone()

    def superseder(self, memory_id: int) -> int | None:
        """The latest memory that lists this one in its `supersedes`."""
        row = self.db.execute(
            "SELECT s.id FROM supersessions s JOIN memories n ON n.id = s.id WHERE s.superseded = ?"
            " ORDER BY n.created DESC, n.id DESC LIMIT 1",
            (memory_id,),
        ).fetchone()
        return None if row is None else row[0]

    def max_id(self) -> int:
        return self.db.execute("SELECT coalesce(max(id), 0) FROM memories").fetchone()[0]

    def counts(self) -> tuple[int, int]:
        """All indexed memories, and the current ones."""
        return self.db.execute(f"SELECT count(*), coalesce(sum({CURRENT}), 0) FROM memories m").fetchone()

    def listed_only(self) -> list[Listed]:
        """Memories whose own file is unmarked but which another memory's `supersedes` lists:
        an interrupted supersession, or a wrong id in a hand edit."""
        listed: dict[int, list[int]] = {}
        for memory_id, lister in self.db.execute(
            "SELECT m.id, s.id FROM memories m JOIN supersessions s ON s.superseded = m.id"
            " WHERE m.superseded_by IS NULL AND m.invalidated_at IS NULL ORDER BY m.id, s.id"
        ):
            listed.setdefault(memory_id, []).append(lister)
        return [Listed(memory_id, tuple(listers)) for memory_id, listers in listed.items()]

    def cycles(self) -> list[tuple[int, ...]]:
        """The groups of memories that reach themselves through `supersedes`."""
        edges: dict[int, list[int]] = {}
        for lister, listed in self.db.execute("SELECT id, superseded FROM supersessions"):
            edges.setdefault(lister, []).append(listed)
        return sorted(
            tuple(sorted(group))
            for group in _strongly_connected(edges)
            if len(group) > 1 or group[0] in edges.get(group[0], ())
        )

    def errors(self) -> list[FileError]:
        rows = self.db.execute("SELECT path, error FROM files WHERE error IS NOT NULL ORDER BY path")
        return [FileError(self.memories_dir / path, error) for path, error in rows]


def source_session(text: str) -> str | None:
    """The session a memory file's `source` names, read from its frontmatter's text."""
    head = text[: text.find(FRONTMATTER_END, 1)]
    source = SOURCE_RE.search(head)
    if source is None:
        return None
    found = SOURCE_SESSION_RE.search(source["flow"] if source["flow"] is not None else source["block"])
    return found["session"] if found else None


def _strongly_connected(edges: Mapping[int, Sequence[int]]) -> list[list[int]]:
    """Tarjan's components, iteratively: linear in the edges, and a long
    chain reaches no recursion limit."""
    order: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    groups: list[list[int]] = []
    for root in edges:
        if root in order:
            continue
        work: list[tuple[int, int]] = [(root, 0)]
        while work:
            node, i = work.pop()
            if i == 0:
                order[node] = low[node] = len(order)
                stack.append(node)
                on_stack.add(node)
            successors = edges.get(node, ())
            if i < len(successors):
                work.append((node, i + 1))
                nxt = successors[i]
                if nxt not in order:
                    work.append((nxt, 0))
                elif nxt in on_stack:
                    low[node] = min(low[node], order[nxt])
                continue
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == order[node]:
                group: list[int] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    group.append(member)
                    if member == node:
                        break
                groups.append(group)
    return groups
