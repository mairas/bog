from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog.context import Context
from bog.eval.store_adapter import DEFAULT_LAG, Adapter
from bog.importer import import_file
from bog.recall import Held
from bog.store.files import Memory, SourceValue
from bog.store.store import Draft, Store
from tests.conftest import NOW

REPO = "repo:example-org/widget"
SESSION = Context((REPO, "lang:python"))
TURN = NOW - timedelta(days=1)


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def save(
    store: Store, title: str, created: datetime, *scope: str, source: dict[str, SourceValue] | None = None
) -> Memory:
    draft = Draft(
        "learning", title, title, "", scope or (REPO,), created=created, source=source or {"type": "explicit"}
    )
    return store.save(draft, NOW)


def ids(memories: list[Memory]) -> list[int]:
    return [m.id for m in memories]


def test_a_memory_from_another_session_waits_for_the_lag(store: Store) -> None:
    recent = save(
        store, "Made a minute before", TURN - timedelta(minutes=1), source={"type": "explicit", "session": "x"}
    )
    old = save(store, "Made a day before", TURN - timedelta(days=1), source={"type": "explicit", "session": "x"})
    own = save(store, "The session's own", TURN - timedelta(minutes=1), source={"type": "explicit", "session": "s1"})
    available = Adapter(store).available("s1", TURN)
    assert (available(recent), available(old), available(own)) == (False, True, True)
    assert timedelta(minutes=1) < DEFAULT_LAG
    assert Adapter(store, lag=timedelta(0)).available("s1", TURN)(recent)


def test_supersession_before_the_turn_hides_the_memory_and_after_keeps_it_as_it_read(store: Store) -> None:
    gone = save(store, "Superseded before the turn", TURN - timedelta(days=3))
    store.supersede(gone.id, Draft("learning", "Its successor, before the turn", created=TURN - timedelta(days=2)), NOW)
    kept = save(store, "Superseded after the turn", TURN - timedelta(days=3))
    store.supersede(kept.id, Draft("learning", "Its successor, after the turn", created=TURN + timedelta(hours=1)), NOW)
    adapter = Adapter(store)
    titles = [m.title for m in adapter.pool(SESSION, "s1", TURN, Held())]
    assert "Superseded before the turn" not in titles
    assert "Superseded after the turn" in titles and "Its successor, after the turn" not in titles
    as_then = adapter.memory(kept.id, TURN)
    assert as_then is not None and as_then.title == "Superseded after the turn"
    assert adapter.memory(gone.id, TURN) is None


def test_the_pool_is_scope_matched_or_everywhere(store: Store) -> None:
    mine = save(store, "In the repo", TURN - timedelta(days=2))
    everywhere = save(store, "Everywhere", TURN - timedelta(days=2), "everywhere")
    python = save(store, "Python", TURN - timedelta(days=2), "lang:python")
    save(store, "Another repo", TURN - timedelta(days=2), "repo:example-org/gadget")
    assert ids(Adapter(store).pool(SESSION, "s1", TURN, Held())) == sorted([mine.id, everywhere.id, python.id])


def test_the_pool_leaves_out_what_the_session_holds_of_its_own(store: Store) -> None:
    own = save(store, "Own save", TURN - timedelta(hours=1), source={"type": "explicit", "session": "s1"})
    held = save(store, "Held by id", TURN - timedelta(days=2))
    other = save(store, "Other", TURN - timedelta(days=2))
    pool = Adapter(store).pool(SESSION, "s1", TURN, Held(frozenset({held.id}), "s1", TURN - timedelta(days=1)))
    assert ids(pool) == [other.id]
    after_compaction = Held(frozenset(), "s1", TURN - timedelta(minutes=1))
    assert own.id in ids(Adapter(store).pool(SESSION, "s1", TURN, after_compaction))


def test_layers_restrict_every_read(store: Store) -> None:
    explicit = save(store, "Explicit", TURN - timedelta(days=2))
    summary = save(store, "Summary", TURN - timedelta(days=2), source={"type": "summary", "session": "x"})
    adapter = Adapter(store, layers=("summary",))
    assert ids(adapter.pool(SESSION, "s1", TURN, Held())) == [summary.id]
    assert adapter.memory(explicit.id, TURN) is None
    assert not adapter.available("s1", TURN)(explicit)
    with pytest.raises(ValueError, match="unknown layers: engraved"):
        Adapter(store, layers=("engraved",))


def test_external_ids_name_every_version_that_holds_them(store: Store) -> None:
    first = save(store, "v1", TURN - timedelta(days=3), source={"type": "imported", "legacy_id": "1412"})
    second = store.supersede(
        first.id,
        Draft("learning", "v2", created=TURN - timedelta(days=2), source={"type": "imported", "legacy_id": "1412"}),
        NOW,
    )
    listed = save(store, "listed", TURN - timedelta(days=2), source={"type": "imported", "legacy_id": ("7", "8")})
    found = Adapter(store).by_external_id("legacy_id")
    assert sorted(ids(found["1412"])) == [first.id, second.id]
    assert ids(found["7"]) == ids(found["8"]) == [listed.id]
    assert Adapter(store).by_external_id("other_key") == {}


def test_a_store_loaded_through_bog_import_answers_as_of(store: Store, work: Path) -> None:
    def record(title: str, minutes: int, **extra: object) -> dict[str, object]:
        created = (TURN + timedelta(minutes=minutes)).isoformat()
        return {"kind": "learning", "title": title, "scope": [REPO], "created": created, **extra}

    lines = [
        record("first take", -3000, ref="a", source={"legacy_id": "1412"}),
        record("second take", -2000, ref="b", supersedes="a", source={"legacy_id": "1412"}),
        record("ended", -3000, ended=(TURN - timedelta(days=1)).isoformat()),
        record("other first", -3000, ref="c"),
        record("other second", -10, ref="d", supersedes="c"),
    ]
    path = work / "import.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    import_file(store, path, NOW)
    adapter = Adapter(store)
    titles = [m.title for m in adapter.pool(SESSION, "s1", TURN, Held())]
    # A successor still inside the lag hides its predecessor too: one as-of
    # time serves the judge's pool and recall alike, so both miss it.
    assert titles == ["second take"]
    assert [m.layer for m in adapter.everything()] == ["imported"] * 5
