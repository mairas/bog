from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from bog.cli import main
from bog.mask import REDACTED, WITHHELD
from bog.sources.engram import EngramError, Result, import_engram, kind_of
from bog.sources.projects import ProjectMap
from bog.store.files import Memory
from bog.store.store import Draft, Store

# engram's own tables, as its schema creates them; the import reads these three.
SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, ownership_mode TEXT, directory TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now')), ended_at TEXT, summary TEXT,
    runtime_lease_expires_at TEXT, local_creation_project TEXT
);
CREATE TABLE observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sync_id TEXT, session_id TEXT NOT NULL, type TEXT NOT NULL,
    title TEXT NOT NULL, content TEXT NOT NULL, tool_name TEXT, project TEXT,
    scope TEXT NOT NULL DEFAULT 'project', topic_key TEXT, normalized_hash TEXT,
    revision_count INTEGER NOT NULL DEFAULT 1, duplicate_count INTEGER NOT NULL DEFAULT 1, last_seen_at TEXT,
    pinned BOOLEAN NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')), deleted_at TEXT, review_after TEXT, expires_at TEXT,
    embedding BLOB, embedding_model TEXT, embedding_created_at TEXT, superseded_by_sync_id TEXT, org TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);
CREATE TABLE observation_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_id INTEGER NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    title TEXT, content TEXT NOT NULL, version INTEGER NOT NULL, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(observation_id, version)
);
"""
BASE = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
SESSION = "0b7c4a52-3f1e-4d6a-9c2b-5e8f7a1d3c90"
OTHER_SESSION = "7d2e9f14-6a3b-4c8d-b1e5-2f9a0c7d4e63"
# Joined from parts, so that secret scanning does not take it for a leaked token.
TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6"
WIDGET = "repo:example-org/widget"
GADGET = "repo:example-org/gadget"


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def engram_time(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


class Engram:
    """A fresh database in engram's shape, written the way engram writes it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def save(
        self,
        title: str,
        content: str,
        minute: int,
        *,
        type: str = "learning",
        project: str = "widget",
        scope: str = "project",
        topic_key: str | None = None,
        session: str = SESSION,
        obs_id: int | None = None,
    ) -> int:
        self.db.execute(
            "INSERT OR IGNORE INTO sessions (id, project, directory) VALUES (?, ?, ?)", (session, project, "/w")
        )
        key = topic_key if topic_key is not None else f"{type}/{title.lower().replace(' ', '-')}"
        t = engram_time(at(minute))
        cursor = self.db.execute(
            "INSERT INTO observations (id, session_id, type, title, content, project, scope, topic_key,"
            " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (obs_id, session, type, title, content, project, scope, key, t, t),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def revise(self, obs_id: int, title: str, content: str, minute: int, *, keep_history: bool = True) -> None:
        """A save by topic key: the replaced title and content archived, stamped with this write's time."""
        t = engram_time(at(minute))
        if keep_history:
            self.db.execute(
                "INSERT INTO observation_versions (observation_id, title, content, version, created_at)"
                " SELECT id, title, content, revision_count, ? FROM observations WHERE id = ?",
                (t, obs_id),
            )
        self.db.execute(
            "UPDATE observations SET title = ?, content = ?, revision_count = revision_count + 1, updated_at = ?"
            " WHERE id = ?",
            (title, content, t, obs_id),
        )

    def delete(self, obs_id: int, minute: int) -> None:
        t = engram_time(at(minute))
        self.db.execute("UPDATE observations SET deleted_at = ?, updated_at = ? WHERE id = ?", (t, t, obs_id))

    def set_updated(self, obs_id: int, minute: int) -> None:
        self.db.execute("UPDATE observations SET updated_at = ? WHERE id = ?", (engram_time(at(minute)), obs_id))


@pytest.fixture
def engram(work: Path) -> Iterator[Engram]:
    e = Engram(work / "engram.db")
    try:
        yield e
    finally:
        e.close()


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "bog") as s:
        yield s


PROJECTS = ProjectMap.build({"widget": WIDGET, "gadget": GADGET}, ())


def run(
    store: Store,
    engram: Engram,
    now: datetime,
    projects: ProjectMap = PROJECTS,
    since: datetime | None = None,
    dry_run: bool = False,
) -> Result:
    return import_engram(store, engram.path, projects, now, since=since, dry_run=dry_run)


def imported(store: Store) -> dict[tuple[str, str], Memory]:
    found = {(str(m.source["engram_id"]), str(m.source["version"])): m for m in store.history()}
    assert all(m.layer == "engram" for m in found.values())
    return found


def files(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted((root / "memories").rglob("*.md"))}


def test_two_versions_become_a_chain_with_the_topic_key_in_the_repo_scope(
    store: Store, engram: Engram, now: datetime
) -> None:
    obs = engram.save("Exporter port", "Scrape on port 9100.", 0, topic_key="learning/exporter-port")
    engram.revise(obs, "Exporter port", "Scrape on port 9101.", 60)
    result = run(store, engram, now)
    assert result.written == 2 and not result.unmapped
    first, second = imported(store)[(str(obs), "1")], imported(store)[(str(obs), "2")]
    assert (first.created, first.invalidated_at, first.superseded_by) == (at(0), at(60), second.id)
    assert (second.created, second.supersedes, second.invalidated_at) == (at(60), (first.id,), None)
    assert (second.key, second.scope, second.kind) == ("learning/exporter-port", (WIDGET,), "learning")
    assert (second.title, second.body) == ("Exporter port", "Scrape on port 9101.")
    assert second.summary == "Scrape on port 9101.", "the first line of the content"
    assert second.source == {
        "type": "engram",
        "engram_id": str(obs),
        "version": "2",
        "engram_type": "learning",
        "project": "widget",
    }
    assert [m.id for m in store.memories()] == [second.id]


def test_the_same_topic_key_in_two_projects_stays_two_current_memories(
    store: Store, engram: Engram, now: datetime
) -> None:
    engram.save("Release", "Widget releases on Fridays.", 0, project="widget", topic_key="decision/release")
    engram.save("Release", "Gadget releases on Mondays.", 5, project="gadget", topic_key="decision/release")
    run(store, engram, now)
    assert sorted(m.scope for m in store.memories()) == [(GADGET,), (WIDGET,)]


def test_a_deleted_observation_is_invalidated_at_its_deletion(store: Store, engram: Engram, now: datetime) -> None:
    obs = engram.save("Old router", "The uplink is on port four.", 0)
    engram.revise(obs, "Old router", "The uplink is on port five.", 30)
    engram.delete(obs, 90)
    result = run(store, engram, now)
    assert (result.written, result.invalidated) == (2, 1)
    assert store.search("uplink") == []
    assert [h.memory.body for h in store.search("uplink", at=at(89))] == ["The uplink is on port five."]
    assert [h.memory.body for h in store.search("uplink", at=at(29))] == ["The uplink is on port four."]
    assert store.search("uplink", at=at(90)) == []
    assert run(store, engram, now).invalidated == 0


def test_a_session_summary_over_several_rows_is_dated_by_its_latest_row(
    store: Store, engram: Engram, now: datetime
) -> None:
    native = engram.save(
        "Session summary", "Goal: widget.", 0, type="session_summary", topic_key=f"session-summary/{SESSION}"
    )
    engram.revise(native, "Session summary", "Goal: widget. Then the tests.", 40)
    engram.revise(native, "Session summary", "Goal: widget. Then the tests. Then docs.", 70)
    # Imported into engram from an archive: one row, created at the session's start.
    archived = engram.save(
        "Archived summary",
        "Request: tidy the gadget.",
        10,
        type="session_summary",
        topic_key=f"session-summary/{OTHER_SESSION}",
        session="manual-save-widget",
    )
    engram.set_updated(archived, 300)
    run(store, engram, now)
    memories = imported(store)
    head = memories[(str(native), "3")]
    assert (head.kind, head.key, head.created) == ("summary", f"session/{SESSION}", at(70))
    assert [memories[(str(native), v)].created for v in ("1", "2")] == [at(0), at(40)]
    single = memories[(str(archived), "1")]
    assert (single.key, single.created) == (f"session/{OTHER_SESSION}", at(300))
    assert {m.id for m in store.memories(kind="summary")} == {head.id, single.id}


def test_a_deleted_session_summary_is_dated_by_its_last_write_before_the_deletion(
    store: Store, engram: Engram, now: datetime
) -> None:
    revised = engram.save(
        "Session summary", "Goal: widget.", 0, type="session_summary", topic_key=f"session-summary/{SESSION}"
    )
    engram.revise(revised, "Session summary", "Goal: widget. Then the tests.", 40)
    engram.delete(revised, 90)
    single = engram.save(
        "Session summary", "Goal: gadget.", 10, type="session_summary", topic_key=f"session-summary/{OTHER_SESSION}"
    )
    engram.delete(single, 80)
    run(store, engram, now)
    memories = imported(store)
    head, lone = memories[(str(revised), "2")], memories[(str(single), "1")]
    assert (head.created, head.invalidated_at) == (at(40), at(90))
    assert (lone.created, lone.invalidated_at) == (at(10), at(80))
    assert {h.memory.id for h in store.search("goal", at=at(60))} == {head.id, lone.id}


def test_a_summary_with_no_known_session_has_no_key(store: Store, engram: Engram, now: datetime) -> None:
    engram.save(
        *("Session summary", "Goal: gadget.", 0),
        type="session_summary",
        topic_key="session-summary/",
        session="manual-save-x",
    )
    run(store, engram, now)
    [memory] = store.memories()
    assert (memory.kind, memory.key) == ("summary", "")


def test_global_scope_becomes_everywhere_without_a_project_mapping(store: Store, engram: Engram, now: datetime) -> None:
    engram.save("Terse replies", "Lead with the answer.", 0, type="preference", project="unlisted", scope="global")
    result = run(store, engram, now)
    assert not result.unmapped
    [memory] = store.memories()
    assert (memory.scope, memory.kind) == (("everywhere",), "preference")


def test_personal_scope_maps_like_project_scope(store: Store, engram: Engram, now: datetime) -> None:
    engram.save("Editor", "Uses a wide terminal.", 0, type="preference", scope="personal")
    run(store, engram, now)
    assert [m.scope for m in store.memories()] == [(WIDGET,)]


def test_an_unmapped_project_stops_the_run_and_map_resolves_it(
    store: Store, engram: Engram, work: Path, now: datetime
) -> None:
    engram.save("Pinout", "GPIO 4 drives the relay.", 0, project="client-a-board")
    engram.save("Pinout two", "GPIO 5 reads the switch.", 1, project="client-a-board")
    engram.save("Port", "Scrape on port 9100.", 2)
    result = run(store, engram, now)
    assert result.unmapped == {"client-a-board": 2}
    assert (result.written, files(work / "bog")) == (0, {})
    mapped = ProjectMap.build({"widget": WIDGET}, [("client-a-board", "umbrella:client-a")])
    result = run(store, engram, now, mapped)
    assert (result.unmapped, result.written) == ({}, 3)
    assert sorted(m.scope for m in store.memories()) == [(WIDGET,), ("umbrella:client-a",), ("umbrella:client-a",)]


def test_a_project_mapped_to_a_dir_scope_shares_that_key_space_with_later_saves(
    store: Store, engram: Engram, now: datetime
) -> None:
    engram.save("Pinout", "GPIO 4 drives the relay.", 0, project="bench", topic_key="learning/pinout")
    run(store, engram, now, ProjectMap.build({"bench": "dir:~/w/bench"}, ()))
    [imported] = store.memories()
    later = store.save(
        Draft("learning", "Pinout", key="learning/pinout", scope=("repo:example-org/bench", "dir:~/w/bench")), now
    )
    assert (imported.scope, later.supersedes) == (("dir:~/w/bench",), (imported.id,))


def test_a_dry_run_counts_by_kind_project_and_scope_and_writes_nothing(
    store: Store, engram: Engram, work: Path, now: datetime
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0)
    engram.revise(obs, "Port", "Scrape on port 9101.", 5)
    engram.save("Release", "On Fridays.", 1, type="decision", project="gadget")
    engram.save("Terse", "Lead with the answer.", 2, type="preference", scope="global")
    engram.save("Pinout", "GPIO 4.", 3, project="client-a-board")
    result = run(store, engram, now, dry_run=True)
    assert result.unmapped == {"client-a-board": 1}
    assert result.written == 4
    assert result.by_kind == {"learning": 2, "decision": 1, "preference": 1}
    assert result.by_project == {"widget": 3, "gadget": 1}, "a global memory counts under its project too"
    assert result.by_scope == {WIDGET: 2, GADGET: 1, "everywhere": 1}
    assert files(work / "bog") == {}
    assert not (work / "bog" / "state" / "counter").exists()


def test_a_dry_run_counts_a_deletion_until_it_is_imported(store: Store, engram: Engram, now: datetime) -> None:
    gone = engram.save("Old router", "The uplink is on port four.", 0)
    engram.delete(gone, 30)
    engram.save("Port", "Scrape on port 9100.", 10)
    assert run(store, engram, now, dry_run=True).invalidated == 1
    assert run(store, engram, now).invalidated == 1
    assert run(store, engram, now, dry_run=True).invalidated == 0


def test_a_second_run_writes_nothing_and_since_imports_only_later_saves(
    store: Store, engram: Engram, work: Path, now: datetime
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0)
    engram.save("Release", "On Fridays.", 1, type="decision")
    assert run(store, engram, now).written == 2
    before = files(work / "bog")
    again = run(store, engram, now)
    assert (again.written, again.already) == (0, 2)
    assert files(work / "bog") == before

    engram.revise(obs, "Port", "Scrape on port 9101.", 100)
    engram.save("Backup", "Nightly at two.", 110)
    later = run(store, engram, now, since=at(100))
    assert (later.selected, later.written, later.already) == (2, 2, 1)
    assert {m.body for m in store.memories()} == {"Scrape on port 9101.", "On Fridays.", "Nightly at two."}


def test_since_selects_an_observation_by_its_deletion_alone(store: Store, engram: Engram, now: datetime) -> None:
    gone = engram.save("Old router", "The uplink is on port four.", 0)
    run(store, engram, now)
    engram.delete(gone, 100)
    engram.set_updated(gone, 0)
    result = run(store, engram, now, since=at(50))
    assert (result.selected, result.invalidated) == (1, 1)
    assert store.memories() == []


def test_a_mapping_that_moves_imported_revisions_stops_the_run_before_it_writes(
    store: Store, engram: Engram, work: Path, now: datetime
) -> None:
    obs = engram.save("Port", "v1", 0)
    engram.revise(obs, "Port", "v2", 20)
    engram.save("Terse", "Lead with the answer.", 5, type="preference", scope="global")
    run(store, engram, now)
    same = run(store, engram, now, ProjectMap.build({"Widget": "repo:Example-Org/Widget"}, ()))
    assert same.rescoped == [], "letter case alone moves nothing"
    first, second = imported(store)[(str(obs), "1")], imported(store)[(str(obs), "2")]
    engram.revise(obs, "Port", "v3", 40)
    engram.save("Release", "On Fridays.", 50, type="decision", project="gadget")
    before = files(work / "bog")
    moved = ProjectMap.build({"widget": "dir:~/w/widget", "gadget": GADGET}, ())
    rescoped = [
        f"engram {obs} version 1: bog:{first.id} is in {WIDGET}, the mapping gives dir:~/w/widget",
        f"engram {obs} version 2: bog:{second.id} is in {WIDGET}, the mapping gives dir:~/w/widget",
    ]
    dry = run(store, engram, now, moved, dry_run=True)
    assert dry.rescoped == rescoped
    result = run(store, engram, now, moved)
    assert (result.rescoped, result.written) == (rescoped, 0)
    assert files(work / "bog") == before, "neither the next revision nor another project's memory is written"


def test_a_since_inside_a_chain_imports_the_whole_chain(store: Store, engram: Engram, now: datetime) -> None:
    obs = engram.save("Port", "v1", 0)
    engram.revise(obs, "Port", "v2", 20)
    engram.revise(obs, "Port", "v3", 40)
    engram.save("Untouched", "Before since.", 5)
    result = run(store, engram, now, since=at(30))
    assert (result.selected, result.written) == (1, 3)
    chain = imported(store)
    assert [chain[(str(obs), v)].created for v in ("1", "2", "3")] == [at(0), at(20), at(40)]
    assert chain[(str(obs), "1")].superseded_by == chain[(str(obs), "2")].id


def test_history_counted_but_not_recorded_becomes_one_memory(store: Store, engram: Engram, now: datetime) -> None:
    obs = engram.save("Port", "v1", 0)
    engram.revise(obs, "Port", "v2", 20, keep_history=False)
    engram.revise(obs, "Port", "v3", 40, keep_history=False)
    run(store, engram, now)
    [memory] = store.history()
    assert (memory.body, memory.created, memory.source["version"]) == ("v3", at(0), "3")


def test_history_recorded_from_some_revision_on_starts_at_the_observation(
    store: Store, engram: Engram, now: datetime
) -> None:
    obs = engram.save("Port", "v1", 0)
    engram.revise(obs, "Port", "v2", 20, keep_history=False)
    engram.revise(obs, "Port", "v3", 40)
    run(store, engram, now)
    chain = imported(store)
    assert sorted(chain) == [(str(obs), "2"), (str(obs), "3")]
    assert (chain[(str(obs), "2")].body, chain[(str(obs), "2")].created) == ("v2", at(0))
    assert chain[(str(obs), "3")].created == at(40)


@pytest.mark.parametrize(
    ("engram_type", "kind"),
    [
        ("learning", "learning"),
        ("decision", "decision"),
        ("preference", "preference"),
        ("session_summary", "summary"),
        ("discovery", "learning"),
        ("pattern", "learning"),
        ("bugfix", "learning"),
        ("architecture", "decision"),
        ("config", "note"),
        ("manual", "note"),
        ("withdrawn", "note"),
        ("something-new", "note"),
    ],
)
def test_engram_types_map_to_kinds(engram_type: str, kind: str) -> None:
    assert kind_of(engram_type) == kind


def test_an_unknown_type_is_imported_as_a_note(store: Store, engram: Engram, now: datetime) -> None:
    engram.save("Odd", "A type engram added later.", 0, type="something-new")
    run(store, engram, now)
    [memory] = store.memories()
    assert (memory.kind, memory.source["engram_type"]) == ("note", "something-new")


def test_a_withdrawn_memory_is_a_note_invalidated_at_its_last_write(
    store: Store, engram: Engram, now: datetime
) -> None:
    obs = engram.save("Old port", "Scrape on port 9100.", 0, type="withdrawn", topic_key="withdrawn/old-port")
    engram.revise(obs, "Old port", "Withdrawn: the exporter moved.", 30)
    assert run(store, engram, now, dry_run=True).invalidated == 1
    result = run(store, engram, now)
    assert (result.written, result.invalidated) == (2, 1)
    head = imported(store)[(str(obs), "2")]
    assert (head.kind, head.created, head.invalidated_at) == ("note", at(30), at(30))
    assert store.memories() == []
    assert [h.memory.body for h in store.search("port", at=at(10))] == ["Scrape on port 9100."]
    assert store.search("withdrawn", at=at(30)) == []
    again = run(store, engram, now)
    assert (again.written, again.invalidated) == (0, 0)


def test_wip_keys_become_checkpoints_with_their_status(store: Store, engram: Engram, now: datetime) -> None:
    engram.save("Release", "Steps left: tag.", 0, type="wip", topic_key="wip/release")
    engram.save("Docs", "Rewrite the README.\n\n**Status:** done", 1, type="wip", topic_key="wip/docs")
    engram.save("Odd", "No slug.", 2, type="wip", topic_key="wip/")
    run(store, engram, now)
    found = {m.key: m for m in store.memories()}
    assert (found["wip/release"].kind, found["wip/release"].status) == ("checkpoint", "open")
    assert (found["wip/docs"].kind, found["wip/docs"].status) == ("checkpoint", "done")
    assert (found["wip/"].kind, found["wip/"].status) == ("note", "")


def test_a_token_in_an_engram_memory_is_masked(store: Store, engram: Engram, work: Path, now: datetime) -> None:
    engram.save("Deploy token", f"Use {TOKEN} for the deploy.", 0)
    run(store, engram, now)
    [memory] = store.memories()
    assert TOKEN not in memory.body and REDACTED in memory.body
    assert all(TOKEN not in text for text in files(work / "bog").values())


def test_the_first_run_puts_ids_above_engram_s(store: Store, engram: Engram, now: datetime) -> None:
    engram.save("Port", "Scrape on port 9100.", 0, obs_id=2663)
    run(store, engram, now)
    assert [m.id for m in store.history()] == [10000]
    engram.save("Backup", "Nightly.", 5, obs_id=12000)
    run(store, engram, now)
    assert [m.id for m in store.history()] == [10000, 10001], "only the first run sets the counter"


def test_a_revision_earlier_than_a_later_save_to_its_key_is_reported(
    store: Store, engram: Engram, now: datetime
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0, topic_key="learning/port")
    run(store, engram, now)
    moved = Draft("learning", "Port", body="Moved to 9200.", key="learning/port", scope=(WIDGET,))
    explicit = store.save(moved, at(50))
    engram.revise(obs, "Port", "Scrape on port 9101.", 30)
    engram.save("Backup", "Nightly.", 40)
    result = run(store, engram, now)
    assert result.written == 1
    assert len(result.out_of_order) == 1 and f"bog:{explicit.id}" in result.out_of_order[0]
    assert {m.body for m in store.memories()} == {"Moved to 9200.", "Nightly."}
    assert len(store.search("port", at=at(40))) == 1


def test_a_run_interrupted_midway_and_rerun_matches_an_uninterrupted_one(
    engram: Engram, work: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    obs = engram.save("Port", "v1", 0)
    engram.revise(obs, "Port", "v2", 20)
    gone = engram.save("Router", "Old uplink.", 5)
    engram.delete(gone, 60)
    engram.save("Release", "On Fridays.", 10, type="decision", project="gadget")
    engram.save("Terse", "Lead with the answer.", 15, type="preference", scope="global")

    with Store(work / "clean") as clean:
        import_engram(clean, engram.path, PROJECTS, now)

    calls = 0
    real_save = Store.save

    def crash_on_third(self: Store, draft: Draft, now: datetime, *, in_order: bool = False) -> Memory:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return real_save(self, draft, now, in_order=in_order)

    with Store(work / "resumed") as resumed:
        monkeypatch.setattr(Store, "save", crash_on_third)
        with pytest.raises(KeyboardInterrupt):
            import_engram(resumed, engram.path, PROJECTS, now)
        monkeypatch.setattr(Store, "save", real_save)
        import_engram(resumed, engram.path, PROJECTS, now)
    assert files(work / "resumed") == files(work / "clean")


def engram_at(engram: Engram, t: datetime) -> set[tuple[str, str, str]]:
    """snapshot.py's as-of: existing at T, with the earliest version archived after T."""
    rows = engram.db.execute(
        "SELECT o.id, COALESCE(v.title, o.title), COALESCE(v.content, o.content) FROM observations o"
        " LEFT JOIN observation_versions v ON v.id = (SELECT x.id FROM observation_versions x"
        " WHERE x.observation_id = o.id AND x.created_at > :t ORDER BY x.version LIMIT 1)"
        " WHERE o.created_at <= :t AND (o.deleted_at IS NULL OR o.deleted_at > :t)",
        {"t": engram_time(t)},
    )
    return {(str(i), title, content) for i, title, content in rows}


def bog_at(store: Store, t: datetime) -> set[tuple[str, str, str]]:
    return {(str(m.source["engram_id"]), m.title, m.body) for m in store.memories(at=t)}


def test_as_of_over_the_import_matches_engram_at_those_times(store: Store, engram: Engram, now: datetime) -> None:
    a = engram.save("Port", "a1", 0)
    engram.revise(a, "Port", "a2", 30)
    engram.revise(a, "Port renamed", "a3", 60)
    b = engram.save("Router", "b1", 10, project="gadget")
    engram.revise(b, "Router", "b2", 45)
    engram.delete(b, 80)
    engram.save("Terse", "c1", 20, type="preference", scope="global")
    s = engram.save("Session summary", "s1", 5, type="session_summary", topic_key=f"session-summary/{SESSION}")
    engram.revise(s, "Session summary", "s2", 50)
    run(store, engram, now)
    for minute in (-1, 0, 4, 5, 10, 29, 30, 44, 45, 50, 59, 60, 79, 80, 200):
        assert bog_at(store, at(minute)) == engram_at(engram, at(minute)), f"minute {minute}"


def test_the_engram_database_is_only_read_and_its_wal_is_seen(store: Store, work: Path, now: datetime) -> None:
    path = work / "live.db"
    writer = Engram(path)
    try:
        writer.db.execute("PRAGMA journal_mode = WAL")
        writer.db.execute("PRAGMA wal_autocheckpoint = 0")
        writer.save("Port", "Scrape on port 9100.", 0)
        wal = path.with_name(path.name + "-wal")
        assert wal.stat().st_size > 0, "the row is in the WAL, not yet in the database file"

        def digest() -> list[str]:
            return [hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, wal)]

        before = digest()
        result = import_engram(store, path, PROJECTS, now)
        assert result.written == 1
        assert digest() == before
    finally:
        writer.close()


def test_a_file_that_is_not_engram_s_database_is_refused(store: Store, work: Path, now: datetime) -> None:
    other = work / "other.db"
    sqlite3.connect(other).close()
    with pytest.raises(EngramError, match="no observations, observation_versions, sessions table"):
        import_engram(store, other, PROJECTS, now)
    with pytest.raises(EngramError, match="no engram database at"):
        import_engram(store, work / "absent.db", PROJECTS, now)


def test_live_memories_sharing_a_key_space_are_listed_and_stay_current(
    store: Store, engram: Engram, now: datetime
) -> None:
    first = engram.save(
        "Terse", "Lead with the answer.", 0, type="preference", scope="global", topic_key="preference/terse"
    )
    second = engram.save(
        "Terse", "Answer first.", 5, type="preference", project="gadget", scope="global", topic_key="preference/terse"
    )
    umbrella = engram.save("Port", "Umbrella.", 4, project="portal", topic_key="preference/terse")
    gone = engram.save("Port", "Old.", 1, topic_key="learning/port")
    engram.delete(gone, 2)
    engram.save("Port", "New.", 3, topic_key="learning/port")
    projects = ProjectMap.build({"widget": WIDGET, "gadget": GADGET, "portal": "umbrella:client-a"}, ())
    shared = {("preference/terse", ""): (first, second, umbrella)}
    dry = run(store, engram, now, projects, dry_run=True)
    assert dry.shared_keys == shared, "a deleted memory and its live successor are not listed"
    result = run(store, engram, now, projects)
    assert result.shared_keys == shared
    assert sorted(m.body for m in store.memories()) == ["Answer first.", "Lead with the answer.", "New.", "Umbrella."]


def test_a_shared_key_is_listed_as_the_store_writes_it(engram: Engram, work: Path, now: datetime) -> None:
    key = f"preference/{TOKEN}-client-a"
    first = engram.save("Terse", "Lead.", 0, type="preference", scope="global", topic_key=key)
    second = engram.save("Terse", "First.", 5, type="preference", scope="global", topic_key=key)
    with Store(work / "bog", (re.compile("(?i)client-a"),)) as store:
        shown = f"preference/{REDACTED}-{WITHHELD}"
        assert run(store, engram, now, dry_run=True).shared_keys == {(shown, ""): (first, second)}
        assert run(store, engram, now).shared_keys == {(shown, ""): (first, second)}
        assert sorted(m.key for m in store.memories()) == [shown, f"{shown}-engram-{second}"]


def test_distinct_keys_that_mask_to_one_take_keys_of_their_own(engram: Engram, work: Path, now: datetime) -> None:
    # The pattern runs to the end of the key, so it would also swallow a suffix added after masking.
    first = engram.save("Alerts", "Raise, not delta.", 0, topic_key="learning/acme-alerts-plugin")
    second = engram.save("Charts", "Provider conflict.", 5, topic_key="learning/acme-charts-provider")
    third = engram.save("Charts", "Resources.", 9, topic_key="learning/acme-charts-resources")
    with Store(work / "bog", (re.compile(r"(?i)acme-[\w-]+"),)) as store:
        dry = run(store, engram, now, dry_run=True)
        result = run(store, engram, now)
        assert (dry.written, dry.refused, result.written, result.refused) == (3, [], 3, [])
        shown = f"learning/{WITHHELD}"
        assert dry.shared_keys == result.shared_keys == {(shown, WIDGET): (first, second, third)}
        keys = {m.key: m.source["engram_id"] for m in store.memories()}
        assert keys == {
            shown: str(first),
            f"{shown}-engram-{second}": str(second),
            f"{shown}-engram-{third}": str(third),
        }
        again = run(store, engram, now)
        assert (again.written, again.already, again.refused) == (0, 3, [])


def test_two_live_observations_sharing_a_key_are_both_current_under_distinct_keys(
    store: Store, engram: Engram, work: Path, now: datetime
) -> None:
    kept = engram.save("Release", "On Fridays.", 0, type="decision", topic_key="decision/release")
    later = engram.save("Release", "On Mondays.", 5, type="decision", topic_key="decision/release")
    engram.revise(later, "Release", "On Tuesdays.", 10)
    wip = engram.save("Release", "Steps: tag.", 1, type="wip", topic_key="wip/release")
    other = engram.save("Release", "Steps: build.", 2, type="wip", topic_key="wip/release")
    assert run(store, engram, now).written == 5
    current = {m.key: (m.source["engram_id"], m.body, m.kind) for m in store.memories()}
    assert current == {
        "decision/release": (str(kept), "On Fridays.", "decision"),
        f"decision/release-engram-{later}": (str(later), "On Tuesdays.", "decision"),
        "wip/release": (str(wip), "Steps: tag.", "checkpoint"),
        f"wip/release-engram-{other}": (str(other), "Steps: build.", "checkpoint"),
    }
    chain = imported(store)
    assert chain[(str(later), "1")].superseded_by == chain[(str(later), "2")].id, "one observation still chains"
    before = files(work / "bog")
    engram.revise(later, "Release", "On Wednesdays.", 20)
    again = run(store, engram, now)
    assert (again.written, again.already) == (1, 5)
    assert imported(store)[(str(later), "3")].key == f"decision/release-engram-{later}"
    assert run(store, engram, now).written == 0
    assert set(before) < set(files(work / "bog"))


# Writes and deletions on one key: s saves an observation, r revises it, d deletes it.
TAKES: dict[str, tuple[tuple[str, str, int], ...]] = {
    "a taker deleted, then the original revised": (("s", "A", 0), ("s", "T", 5), ("d", "T", 20), ("r", "A", 30)),
    "the later of two takers deleted first": (
        ("s", "A", 0),
        ("s", "B", 5),
        ("s", "C", 10),
        ("d", "C", 20),
        ("d", "B", 30),
    ),
    "the earlier of two takers deleted first": (
        ("s", "A", 0),
        ("s", "B", 5),
        ("s", "C", 10),
        ("d", "B", 20),
        ("d", "C", 30),
    ),
    "the holder deleted, then a new save": (("s", "A", 0), ("s", "B", 5), ("d", "A", 20), ("s", "C", 30)),
}


@pytest.mark.parametrize("scenario", list(TAKES))
def test_as_of_matches_engram_at_every_boundary_when_observations_share_a_key(
    store: Store, engram: Engram, now: datetime, scenario: str
) -> None:
    ids: dict[str, int] = {}
    for action, name, minute in TAKES[scenario]:
        if action == "s":
            ids[name] = engram.save("Terse", f"{name}1", minute, type="preference", topic_key="preference/terse")
        elif action == "r":
            engram.revise(ids[name], "Terse", f"{name}2", minute)
        else:
            engram.delete(ids[name], minute)
    dry = run(store, engram, now, dry_run=True)
    result = run(store, engram, now)
    assert (dry.written, dry.invalidated) == (result.written, result.invalidated)
    for minute in [*sorted({m + d for _, _, m in TAKES[scenario] for d in (-1, 0, 1)}), 200]:
        assert bog_at(store, at(minute)) == engram_at(engram, at(minute)), f"minute {minute}"
    assert run(store, engram, now).written == 0


def test_an_import_does_not_supersede_a_bog_native_memory_holding_its_key(
    store: Store, engram: Engram, now: datetime
) -> None:
    native = store.save(Draft("learning", "Port", body="Moved to 9200.", key="learning/port", scope=(WIDGET,)), at(50))
    obs = engram.save("Port", "Scrape on port 9100.", 0, topic_key="learning/port")
    engram.revise(obs, "Port", "Scrape on port 9101.", 60)
    dry = run(store, engram, now, dry_run=True)
    result = run(store, engram, now)
    assert (dry.written, result.written, result.out_of_order, result.refused) == (2, 2, [], [])
    current = {m.key: m.body for m in store.memories()}
    assert current == {"learning/port": "Moved to 9200.", f"learning/port-engram-{obs}": "Scrape on port 9101."}
    assert store.get(native.id) == native


def test_a_revision_after_a_bog_native_save_took_its_key_is_refused(
    store: Store, engram: Engram, now: datetime
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0, topic_key="learning/port")
    run(store, engram, now)
    native = store.save(Draft("learning", "Port", body="Moved to 9200.", key="learning/port", scope=(WIDGET,)), at(50))
    engram.revise(obs, "Port", "Scrape on port 9101.", 60)
    result = run(store, engram, now)
    assert result.written == 0
    assert result.refused == [f"engram {obs} version 2: bog:{native.id}, not imported from it, holds learning/port"]
    assert [m.body for m in store.memories()] == ["Moved to 9200."]


def test_a_dry_run_counts_what_the_real_run_writes(store: Store, engram: Engram, now: datetime) -> None:
    store.save(Draft("learning", "Port", body="Native.", key="learning/port", scope=(WIDGET,)), at(1))
    engram.save("Port", "Engram.", 0, topic_key="learning/port")
    a = engram.save("Terse", "a1", 0, type="preference", scope="global", topic_key="preference/terse")
    b = engram.save("Terse", "b1", 5, type="preference", project="gadget", scope="global", topic_key="preference/terse")
    engram.revise(b, "Terse", "b2", 8)
    engram.delete(a, 10)
    engram.save("Terse", "c1", 20, type="preference", scope="global", topic_key="preference/terse")
    engram.save("Release", "On Fridays.", 3, type="decision", project="gadget")

    def counts(r: Result) -> tuple[object, ...]:
        return (r.written, r.invalidated, r.by_kind, r.by_project, r.by_scope, r.shared_keys, r.refused)

    dry = run(store, engram, now, dry_run=True)
    assert counts(dry) == counts(run(store, engram, now))
    assert dry.written == 6


def bog(work: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = main(["--root", str(work / "bog"), *args])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def configured(work: Path) -> None:
    (work / "bog").mkdir()
    (work / "bog" / "config.toml").write_text('[engram.projects]\nwidget = "repo:example-org/widget"\n')


@pytest.mark.usefixtures("configured")
def test_the_cli_dry_run_lists_counts_and_unmapped_projects(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engram.save("Port", "Scrape on port 9100.", 0)
    engram.save("Release", "On Fridays.", 1, type="decision", project="gadget")
    engram.save("Terse", "Lead with the answer.", 2, type="preference", scope="global")
    code, out, err = bog(work, capsys, "import-engram", "--db", str(engram.path), "--dry-run")
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert "observations\t3\tselected\t3" in lines
    assert "would write\t2\talready\t0\twould invalidate\t0\tshared keys\t0" in lines
    assert "kind\tlearning\t1" in lines and "kind\tpreference\t1" in lines
    assert f"project\twidget\t{WIDGET}\t2" in lines
    assert f"scope\t{WIDGET}\t1" in lines and "scope\teverywhere\t1" in lines
    assert "unmapped\tgadget\t1" in lines
    assert files(work / "bog") == {}


@pytest.mark.usefixtures("configured")
def test_the_cli_stops_on_unmapped_projects_until_mapped(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engram.save("Port", "Scrape on port 9100.", 0)
    engram.save("Release", "On Fridays.", 1, type="decision", project="gadget")
    code, out, err = bog(work, capsys, "import-engram", "--db", str(engram.path))
    assert code == 1 and "unmapped\tgadget\t1" in out
    assert "unmapped engram projects" in err and "--map" in err
    assert files(work / "bog") == {}
    code, out, err = bog(work, capsys, "import-engram", "--db", str(engram.path), "--map", f"gadget={GADGET}")
    assert (code, err) == (0, "")
    assert "wrote\t2\talready\t0\tinvalidated\t0\tshared keys\t0" in out.splitlines()
    code, out, _ = bog(work, capsys, "import-engram", "--db", str(engram.path), "--map", f"gadget={GADGET}")
    assert "wrote\t0\talready\t2\tinvalidated\t0\tshared keys\t0" in out.splitlines()


@pytest.mark.usefixtures("configured")
def test_the_cli_lists_each_shared_key_with_its_engram_ids(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = engram.save("Terse", "Lead.", 0, type="preference", scope="global", topic_key="preference/terse")
    second = engram.save("Terse", "First.", 5, type="preference", scope="global", topic_key="preference/terse")
    engram.save("Port", "Scrape.", 1, topic_key="learning/port")
    port = engram.save("Port", "Scrape two.", 2, project="gadget", topic_key="learning/port")
    code, out, _ = bog(work, capsys, "import-engram", "--db", str(engram.path), "--map", f"gadget={WIDGET}")
    lines = out.splitlines()
    assert code == 0 and "wrote\t4\talready\t0\tinvalidated\t0\tshared keys\t2" in lines
    assert f"shared key\tpreference/terse\t-\t{first},{second}" in lines
    assert f"shared key\tlearning/port\trepo:example-org/widget\t{port - 1},{port}" in lines


@pytest.mark.usefixtures("configured")
def test_the_cli_imports_since_a_time(engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    engram.save("Port", "Scrape on port 9100.", 0)
    engram.save("Backup", "Nightly.", 60)
    code, out, _ = bog(work, capsys, "import-engram", "--db", str(engram.path), "--since", at(30).isoformat())
    assert code == 0 and "observations\t2\tselected\t1" in out.splitlines()
    with Store(work / "bog") as store:
        assert [m.body for m in store.memories()] == ["Nightly."]


@pytest.mark.usefixtures("configured")
def test_the_cli_reports_out_of_order_revisions_and_fails(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0, topic_key="learning/port")
    bog(work, capsys, "import-engram", "--db", str(engram.path))
    with Store(work / "bog") as store:
        store.save(Draft("learning", "Port", key="learning/port", scope=(WIDGET,)), at(50))
    engram.revise(obs, "Port", "Scrape on port 9101.", 30)
    code, _, err = bog(work, capsys, "import-engram", "--db", str(engram.path))
    assert code == 1 and f"out of order: engram {obs} version 2" in err


@pytest.mark.usefixtures("configured")
def test_the_cli_refuses_a_changed_mapping_before_it_writes(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    obs = engram.save("Port", "Scrape on port 9100.", 0)
    bog(work, capsys, "import-engram", "--db", str(engram.path))
    engram.revise(obs, "Port", "Scrape on port 9101.", 30)
    before = files(work / "bog")
    code, out, err = bog(work, capsys, "import-engram", "--db", str(engram.path), "--map", f"widget={GADGET}")
    assert code == 1 and "wrote\t0\talready\t0\tinvalidated\t0\tshared keys\t0" in out.splitlines()
    assert f"bog: scope changed: engram {obs} version 1:" in err and f"the mapping gives {GADGET}" in err
    assert "nothing imported: fix or revert the mapping" in err
    assert files(work / "bog") == before


def test_the_cli_masks_a_shared_key(engram: Engram, work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (work / "bog").mkdir()
    (work / "bog" / "config.toml").write_text("never_store = ['(?i)client-a']\n")
    key = f"preference/{TOKEN}-client-a"
    engram.save("Terse", "Lead.", 0, type="preference", scope="global", topic_key=key)
    engram.save("Terse", "First.", 5, type="preference", scope="global", topic_key=key)
    code, out, _ = bog(work, capsys, "import-engram", "--db", str(engram.path), "--dry-run")
    assert code == 0 and f"shared key\tpreference/{REDACTED}-{WITHHELD}\t-\t1,2" in out.splitlines()
    assert TOKEN not in out and "client-a" not in out


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_the_cli_refuses_a_map_to_a_dir_holding_never_store_text(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str], dry_run: tuple[str, ...]
) -> None:
    (work / "bog").mkdir()
    (work / "bog" / "config.toml").write_text("never_store = ['(?i)client-a']\n")
    engram.save("Pinout", "GPIO 4 drives the relay.", 0, project="board")
    args = ("import-engram", "--db", str(engram.path), "--map", "board=dir:~/w/Client-A/board", *dry_run)
    code, out, err = bog(work, capsys, *args)
    assert (code, out) == (1, "")
    assert err == "bog: 'dir:~/w/[withheld]/board' holds never_store text\n"
    assert files(work / "bog") == {}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--map", "gadget"), "name=scope"),
        (("--map", "gadget=example-org/gadget"), "is not a scope"),
        (("--since", "2026-01-05 10:00"), "not an ISO 8601 time with a timezone"),
    ],
)
def test_the_cli_refuses_bad_arguments(
    engram: Engram, work: Path, capsys: pytest.CaptureFixture[str], args: tuple[str, ...], message: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        bog(work, capsys, "import-engram", "--db", str(engram.path), *args)
    assert exited.value.code == 2 and message in capsys.readouterr().err


def test_the_cli_names_a_missing_database(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = bog(work, capsys, "import-engram", "--db", str(work / "absent.db"))
    assert code == 1 and "no engram database at" in err
