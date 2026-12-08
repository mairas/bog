from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from bog.store import index as index_module
from bog.store.files import Memory, filename, render
from bog.store.index import Index

T = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def memory(id: int, **changes: object) -> Memory:
    base = Memory(
        id=id,
        kind="learning",
        title=f"Memory {id}",
        summary="An ordinary summary",
        created=T,
        written_at=T,
        source={"type": "explicit"},
    )
    return replace(base, **changes)


def put(root: Path, m: Memory, name: str | None = None) -> Path:
    directory = root / "memories" / m.kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name or filename(m))
    path.write_text(render(m))
    return path


@pytest.fixture
def root(work: Path) -> Path:
    return work / "bog"


@pytest.fixture
def index(root: Path) -> Iterator[Index]:
    root.mkdir()
    ix = Index(root)
    try:
        yield ix
    finally:
        ix.close()


def ids(index: Index, query: str, at: datetime | None = None) -> list[int]:
    index.reconcile()
    return [hit.memory.id for hit in index.search(query, at=at)]


def test_search_by_summary_word_phrase_and_word_within_a_phrase(root: Path, index: Index) -> None:
    put(root, memory(1, summary="Scrape node_exporter on port nine"))
    put(root, memory(2, summary="Unrelated words"))
    assert ids(index, "scrape") == [1]
    assert ids(index, '"node_exporter"') == [1]
    assert ids(index, "exporter") == [1]
    assert sorted(ids(index, "exporter unrelated")) == [1, 2], "terms are ORed"


def test_search_covers_title_tags_and_body(root: Path, index: Index) -> None:
    put(root, memory(1, title="Zebra crossing"))
    put(root, memory(2, tags=("giraffe",)))
    put(root, memory(3, body="An okapi in the body"))
    assert (ids(index, "zebra"), ids(index, "giraffe"), ids(index, "okapi")) == ([1], [2], [3])


def test_a_title_match_ranks_above_a_body_match(root: Path, index: Index) -> None:
    put(root, memory(1, body="walrus " + "filler " * 20))
    put(root, memory(2, title="Walrus"))
    assert ids(index, "walrus") == [2, 1]


def test_diacritics_are_folded(root: Path, index: Index) -> None:
    put(root, memory(1, summary="Väylä café"))
    assert ids(index, "vayla") == [1]
    assert ids(index, "cafe") == [1]


@pytest.mark.parametrize("query", ["", "   ", "-", '"', "* ( )", '""'])
def test_a_query_without_words_finds_nothing_and_does_not_fail(root: Path, index: Index, query: str) -> None:
    put(root, memory(1, summary="words"))
    assert ids(index, query) == []


@pytest.mark.parametrize("query", ["AND", "OR NOT", 'NOT "', 'AND"OR', "(and)"])
def test_fts_keywords_in_a_query_are_words(root: Path, index: Index, query: str) -> None:
    put(root, memory(1, summary="and or not words"))
    assert ids(index, query) == [1]


def test_fts_operators_in_a_query_are_plain_words(root: Path, index: Index) -> None:
    put(root, memory(1, summary="near the dock"))
    assert ids(index, "NEAR(dock") == [], "an operator-looking word is one quoted term"
    assert ids(index, "near") == [1]


def test_current_view_excludes_superseded_and_as_of_follows_valid_time(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha", superseded_by=2, invalidated_at=T + timedelta(hours=2)))
    put(root, memory(2, summary="alpha", created=T + timedelta(hours=2), supersedes=(1,)))
    put(root, memory(3, summary="alpha", created=T + timedelta(hours=5)))
    assert sorted(ids(index, "alpha")) == [2, 3]
    assert ids(index, "alpha", at=T - timedelta(seconds=1)) == []
    assert ids(index, "alpha", at=T) == [1], "created at T exists at T"
    assert ids(index, "alpha", at=T + timedelta(hours=1)) == [1]
    assert ids(index, "alpha", at=T + timedelta(hours=2)) == [2], "invalidated at T is gone at T"
    assert sorted(ids(index, "alpha", at=T + timedelta(hours=6))) == [2, 3]


def test_an_invalidated_memory_without_a_successor_is_not_current(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha", invalidated_at=T + timedelta(hours=1)))
    assert ids(index, "alpha") == []
    assert ids(index, "alpha", at=T) == [1]


def test_listing_current_and_as_of_newest_first(root: Path, index: Index) -> None:
    put(root, memory(1, superseded_by=2, invalidated_at=T + timedelta(hours=1)))
    put(root, memory(2, created=T + timedelta(hours=1)))
    put(root, memory(3, kind="note", created=T + timedelta(hours=2)))
    index.reconcile()
    assert [m.id for m in index.memories()] == [3, 2]
    assert [m.id for m in index.memories(at=T)] == [1]
    assert [m.id for m in index.memories(kind="note")] == [3]


def test_get_returns_a_memory_whatever_its_state(root: Path, index: Index) -> None:
    m = memory(1, superseded_by=2, invalidated_at=T + timedelta(hours=1), body="kept")
    put(root, m)
    index.reconcile()
    assert index.get(1) == m
    assert index.get(99) is None


def test_a_hand_edited_body_is_found_after_the_next_reconcile(root: Path, index: Index) -> None:
    path = put(root, memory(1, body="before"))
    assert ids(index, "before") == [1]
    path.write_text(path.read_text().replace("before", "afterwards"))
    assert ids(index, "afterwards") == [1]
    assert ids(index, "before") == []


def test_a_deleted_file_leaves_the_index(root: Path, index: Index) -> None:
    path = put(root, memory(1, summary="alpha"))
    assert ids(index, "alpha") == [1]
    path.unlink()
    assert ids(index, "alpha") == []
    assert index.get(1) is None


def test_a_broken_file_is_an_error_row_skipped_by_search(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha"))
    broken = root / "memories" / "learning" / "2-broken.md"
    broken.write_text("---\nid: 2\nsummary: alpha\n")
    assert ids(index, "alpha") == [1]
    [error] = index.errors()
    assert error.path == broken
    assert "closing" in error.error


def test_a_broken_file_fixed_by_hand_is_indexed(root: Path, index: Index) -> None:
    broken = root / "memories" / "learning" / "2-broken.md"
    broken.parent.mkdir(parents=True)
    broken.write_text("---\nid: 2\n")
    index.reconcile()
    broken.write_text(render(memory(2, summary="alpha")))
    assert ids(index, "alpha") == [2]
    assert index.errors() == []


@pytest.mark.parametrize(
    ("old", "new"),
    [("id: 2\n", "id: 9223372036854775808\n"), ("2026-03-10T12:00:00Z", "0001-01-01T00:00:00+01:00")],
    ids=["id past SQLite's integers", "created out of range"],
)
def test_a_value_out_of_range_is_an_error_row(root: Path, index: Index, old: str, new: str) -> None:
    put(root, memory(1, summary="alpha"))
    bad = put(root, memory(2, summary="alpha"))
    bad.write_text(bad.read_text().replace(old, new, 1))
    assert ids(index, "alpha") == [1]
    assert [e.path for e in index.errors()] == [bad]


def test_a_file_that_is_not_utf8_is_an_error_row(root: Path, index: Index) -> None:
    bad = root / "memories" / "note" / "3.md"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"---\nid: 3\n\xff\xfe\n---\n")
    index.reconcile()
    assert [e.path for e in index.errors()] == [bad]


def test_a_duplicate_id_is_reported_and_indexed_once(root: Path, index: Index) -> None:
    first = put(root, memory(7, summary="alpha"), name="7-a.md")
    second = put(root, memory(7, summary="alpha"), name="7-b.md")
    assert ids(index, "alpha") == [7]
    [error] = index.errors()
    assert error.path == second
    assert "duplicate id 7" in error.error
    first.unlink()
    assert ids(index, "alpha") == [7], "the other file takes the id once the first is gone"
    assert index.get(7) is not None
    assert index.errors() == []


def test_temp_files_are_not_indexed(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha"), name=".1-alpha.md.tmp")
    put(root, memory(2, summary="alpha"), name=".2-alpha.md")
    assert ids(index, "alpha") == []
    assert index.errors() == []


def test_a_deleted_index_is_rebuilt_with_the_same_results(root: Path) -> None:
    root.mkdir()
    for i in range(1, 6):
        put(root, memory(i, summary=f"alpha number{i}"))
    with Index(root) as first:
        before = ids(first, "alpha")
    for name in ("index.sqlite", "index.sqlite-wal", "index.sqlite-shm"):
        (root / name).unlink(missing_ok=True)
    with Index(root) as second:
        assert ids(second, "alpha") == before
        assert len(before) == 5


def test_two_indexes_on_one_store_see_each_others_rows(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha"))
    index.reconcile()
    with Index(root) as other:
        assert [h.memory.id for h in other.search("alpha")] == [1], "no reconcile needed: the rows are shared"


def test_a_write_landing_during_a_readers_reconcile_stays_indexed(
    root: Path, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(root, memory(1, summary="alpha"))
    index.reconcile()
    real_scan = index._scan  # pyright: ignore[reportPrivateUsage]

    def scan_then_write() -> dict[str, tuple[int, int]]:
        found = real_scan()
        with Index(root) as writer:
            writer.update(put(root, memory(2, summary="alpha")))
        return found

    monkeypatch.setattr(index, "_scan", scan_then_write)
    index.reconcile()
    # No second reconcile: it would index the file again and hide a drop.
    assert sorted(hit.memory.id for hit in index.search("alpha")) == [1, 2]


def test_a_memory_listed_in_another_memorys_supersedes_is_superseded(root: Path, index: Index) -> None:
    """An interrupted supersession: the new memory landed, its head was never marked."""
    put(root, memory(1, summary="alpha"))
    later = T + timedelta(hours=1)
    successor = put(root, memory(2, summary="alpha", created=later, supersedes=(1,)))
    assert ids(index, "alpha") == [2]
    assert [m.id for m in index.memories()] == [2]
    assert ids(index, "alpha", at=T) == [1]
    assert [m.id for m in index.memories(at=later)] == [2]
    assert index.counts() == (2, 1)
    assert (index.superseder(1), index.superseder(2)) == (2, None)
    successor.unlink()
    assert ids(index, "alpha") == [1], "the supersession leaves with the file that made it"
    assert index.superseder(1) is None


def test_reindex_drops_a_supersession_whose_file_is_gone(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha"))
    successor = put(root, memory(2, summary="alpha", created=T + timedelta(hours=1), supersedes=(1,)))
    assert ids(index, "alpha") == [2]
    successor.unlink()
    index.rebuild()
    assert index.superseder(1) is None
    assert ids(index, "alpha") == [1]


def test_an_index_of_another_version_is_rebuilt_on_open(root: Path, index: Index) -> None:
    put(root, memory(1, summary="alpha"))
    index.reconcile()
    index.db.execute("DELETE FROM memories")
    index.db.execute("PRAGMA user_version = 0")
    with Index(root) as reopened:
        reopened.reconcile()
        assert [h.memory.id for h in reopened.search("alpha")] == [1]


# The schema of version 1, whose memories had keys.
VERSION_1_SCHEMA = """
CREATE TABLE files (path TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL,
    sha256 TEXT NOT NULL, id INTEGER, error TEXT);
CREATE TABLE memories (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
    key TEXT NOT NULL, created TEXT NOT NULL, invalidated_at TEXT, superseded_by INTEGER, text TEXT NOT NULL);
CREATE INDEX memories_key ON memories (key) WHERE key != '';
CREATE TABLE key_spaces (id INTEGER NOT NULL, key_space TEXT NOT NULL);
CREATE INDEX key_spaces_id ON key_spaces (id);
CREATE TABLE supersessions (id INTEGER NOT NULL, superseded INTEGER NOT NULL);
CREATE INDEX supersessions_superseded ON supersessions (superseded);
CREATE VIRTUAL TABLE fts USING fts5 (title, summary, tags, body, tokenize = 'unicode61 remove_diacritics 2',
    prefix = '2 3');
INSERT INTO key_spaces (id, key_space) VALUES (1, '');
PRAGMA user_version = 1;
"""


def test_a_version_1_index_is_rebuilt_without_its_key_tables(root: Path) -> None:
    root.mkdir()
    db = sqlite3.connect(root / "index.sqlite")
    db.executescript(VERSION_1_SCHEMA)
    db.close()
    put(root, memory(1, summary="alpha"))
    with Index(root) as opened:
        opened.reconcile()
        assert [h.memory.id for h in opened.search("alpha")] == [1]
        names = {name for (name,) in opened.db.execute("SELECT name FROM sqlite_master")}
        assert not names & {"key_spaces", "key_spaces_id", "memories_key"}


def test_max_id_counts_every_indexed_memory(root: Path, index: Index) -> None:
    assert index.max_id() == 0
    put(root, memory(41, superseded_by=42, invalidated_at=T))
    put(root, memory(5))
    index.reconcile()
    assert index.max_id() == 41


def test_reconcile_skips_unchanged_files_without_reading_them(root: Path, index: Index) -> None:
    path = put(root, memory(1, summary="alpha"))
    index.reconcile()
    path.chmod(0)
    try:
        index.reconcile()
        assert ids(index, "alpha") == [1]
        assert index.errors() == []
    finally:
        path.chmod(0o600)


def test_a_touched_file_with_the_same_content_keeps_its_row(root: Path, index: Index) -> None:
    path = put(root, memory(1, summary="alpha"))
    index.reconcile()
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert ids(index, "alpha") == [1]


def test_opening_does_not_wait_for_a_write_transaction_once_the_schema_exists(
    root: Path, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(root, memory(1, summary="alpha"))
    index.reconcile()
    # Short, so that a wait fails the test instead of stalling it.
    monkeypatch.setattr(index_module, "BUSY_TIMEOUT_S", 1.0)
    writer = sqlite3.connect(root / "index.sqlite", isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        start = time.monotonic()
        with Index(root) as reader:
            assert [h.memory.id for h in reader.search("alpha")] == [1]
        assert time.monotonic() - start < 0.5
    finally:
        writer.execute("ROLLBACK")
        writer.close()


# --- batch, session and version reads ----------------------------------------


def from_session(id: int, session: str, **changes: object) -> Memory:
    source = {"type": "extracted", "session": session, "span_end": "u-1", "generation": "1"}
    return memory(id, source=source, **changes)


def test_many_reads_the_ids_it_has_with_whether_each_is_current(index: Index, root: Path) -> None:
    put(root, memory(1, superseded_by=2, invalidated_at=T))
    put(root, memory(2, supersedes=(1,)))
    put(root, memory(3))
    put(root, memory(4, supersedes=(3,)))  # 3 is unmarked but listed
    index.reconcile()
    found = index.many([1, 2, 3, 4, 99])
    assert {i: (m.id, current) for i, (m, current) in found.items()} == {
        1: (1, False),
        2: (2, True),
        3: (3, False),
        4: (4, True),
    }
    assert index.many([]) == {}


def test_captured_matches_the_source_session_in_either_frontmatter_style(index: Index, root: Path) -> None:
    session = "5f0c1a2e-0000-4000-8000-000000000001"
    block = put(root, from_session(1, session))
    flow = from_session(2, session, kind="summary")
    flow_path = put(root, flow)
    flow_text = flow_path.read_text()
    assert f"source: {{type: extracted, session: {session}" in flow_text, "rendered in flow style"
    block.write_text(
        block.read_text().replace(
            "source: {type: extracted, session: " + session + ", span_end: u-1, generation: '1'}",
            f"source:\n  type: extracted\n  session: {session}\n  span_end: u-1\n  generation: '1'",
        )
    )
    assert "  session: " + session in block.read_text(), "rewritten in block style"
    put(root, from_session(3, "another-session"))
    put(root, memory(4, body=f"Mentions session: {session} in its body."))
    put(root, from_session(5, "another-session", title=f"session: {session}"))
    index.reconcile()
    assert sorted((m.id, current) for m, current in index.captured(session)) == [(1, True), (2, True)]
    assert index.captured("no-such-session") == []
    assert index.captured_counts() == {session: 2, "another-session": 2}


def test_captured_counts_count_superseded_memories_and_read_quoted_sessions(index: Index, root: Path) -> None:
    put(root, from_session(1, "s-1", superseded_by=2, invalidated_at=T))
    put(root, from_session(2, "s-1", supersedes=(1,)))
    quoted = put(root, from_session(3, "0123"))
    assert "session: '0123'" in quoted.read_text(), "a session YAML would read as a number is quoted"
    put(root, memory(4))
    index.reconcile()
    assert index.captured_counts() == {"s-1": 2, "0123": 1}


def test_the_version_changes_with_any_file(index: Index, root: Path) -> None:
    index.reconcile()
    empty = index.version()
    path = put(root, memory(1))
    index.reconcile()
    one = index.version()
    assert one != empty
    st = path.stat()
    path.write_text(render(memory(1, invalidated_at=T)))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    index.reconcile()
    assert index.version() != one
    assert index.version() == index.version()
