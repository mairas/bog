from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog.context import REPO_BOOST, Context
from bog.context import search as context_search
from bog.store.files import Memory
from bog.store.store import Draft, Store, StoreError

OLD = "dir:~/w/widget"
NEW = "repo:example-org/widget"


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "bog") as s:
        yield s


def draft(title: str = "Widget lesson", scope: tuple[str, ...] = (OLD,), **fields: object) -> Draft:
    return replace(Draft("learning", title, "Widget summary", body="Widget body.", scope=scope), **fields)


def head(store: Store, memory: Memory) -> Memory:
    return store.head(memory.id)


def files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.md"))


def test_a_current_memory_is_superseded_by_a_copy_in_the_new_scope(store: Store, now: datetime) -> None:
    source = {"type": "extracted", "session": "s-1", "span_end": "e-9", "generation": "2"}
    original = store.save(
        draft(
            scope=("lang:python", OLD, "tool:uv"),
            tags=("widgets",),
            created=now - timedelta(days=30),
            source=source,
        ),
        now - timedelta(days=29),
    )
    later = now + timedelta(hours=1)
    assert [m.id for m in store.rescope(OLD, NEW, later)] == [original.id]

    copy = head(store, original)
    assert copy.id != original.id
    assert copy.scope == ("lang:python", NEW, "tool:uv")
    assert copy.supersedes == (original.id,)
    assert copy.written_at == later
    assert replace(copy, id=original.id, scope=original.scope, supersedes=(), written_at=original.written_at) == (
        original
    )
    old = store.get(original.id)
    assert old is not None
    assert (old.superseded_by, old.invalidated_at) == (copy.id, original.created)


def test_a_search_as_of_a_time_before_the_rescope_finds_the_copy(store: Store, now: datetime) -> None:
    original = store.save(draft(created=now - timedelta(days=30)), now - timedelta(days=29))
    store.rescope(OLD, NEW, now)
    copy = head(store, original)
    for at in (now - timedelta(days=20), now - timedelta(days=1), None):
        assert [h.memory.id for h in store.search("widget", at=at)] == [copy.id], at


def test_a_session_in_the_new_scope_gives_the_copy_the_repo_boost(store: Store, now: datetime) -> None:
    store.save(draft(), now)
    store.rescope(OLD, NEW, now)
    context = Context((NEW,))
    [hit] = context_search(store, "widget", context)
    assert context.boost(hit.memory.scope) == REPO_BOOST


def test_superseded_invalidated_and_retired_memories_are_left_alone(store: Store, work: Path, now: datetime) -> None:
    earlier = now - timedelta(hours=3)
    superseded = store.save(draft("First take"), earlier)
    store.supersede(superseded.id, draft("Second take", scope=("repo:example-org/other",)), earlier)
    invalidated = store.save(draft("Gone"), earlier)
    store.invalidate(invalidated.id, earlier, earlier)
    retired = store.save(draft("Retired", source={"type": "extracted"}), earlier)
    store.retire([retired.id])
    before = files(work / "bog")

    assert store.rescope(OLD, NEW, now) == []
    assert files(work / "bog") == before


def test_the_new_scope_already_held_is_not_repeated(store: Store, now: datetime) -> None:
    original = store.save(draft(scope=(NEW, OLD)), now)
    store.rescope(OLD, NEW, now)
    assert head(store, original).scope == (NEW,)


def test_the_old_scope_matches_in_any_letter_case_and_composition(store: Store, now: datetime) -> None:
    original = store.save(draft(scope=("dir:~/W/Sääntö", "repo:Example-Org/Widget")), now)
    store.rescope("dir:~/w/sääntö", "repo:example-org/sääntö", now)
    assert head(store, original).scope == ("repo:example-org/sääntö", "repo:Example-Org/Widget")


def test_a_rerun_rewrites_nothing(store: Store, now: datetime) -> None:
    store.save(draft(), now)
    store.rescope(OLD, NEW, now)
    assert store.rescope(OLD, NEW, now + timedelta(minutes=1)) == []


def test_a_dry_run_counts_and_writes_nothing(store: Store, work: Path, now: datetime) -> None:
    store.save(draft("One"), now)
    store.save(draft("Two", kind="decision"), now)
    store.save(draft("Elsewhere", scope=("repo:example-org/other",)), now)
    before = files(work / "bog")
    found = store.rescope(OLD, NEW, now, dry_run=True)
    assert sorted(m.title for m in found) == ["One", "Two"]
    assert files(work / "bog") == before
    assert len(store.rescope(OLD, NEW, now)) == 2


def test_a_checkpoint_keeps_its_status_and_a_memory_its_contradictions(store: Store, now: datetime) -> None:
    other = store.save(draft("Other view", scope=()), now)
    checkpoint = store.save(draft("Open work", kind="checkpoint", status="open"), now)
    disagreeing = store.save(draft("Disagrees", contradicts=(other.id,)), now)
    store.rescope(OLD, NEW, now)
    assert head(store, checkpoint).status == "open"
    assert head(store, disagreeing).contradicts == (other.id,)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("umbrella:widgets", NEW, "the old scope must be repo:"),
        ("widget", NEW, "the old scope must be a full scope: write it as repo:widget"),
        (OLD, "dir:/srv/widget", "the new scope must be dir:~/<path>"),
        (OLD, "example-org/widget", "the new scope must be a full scope"),
        (OLD, "Dir:~/W/Widget", "the new scope must be repo:"),
        (OLD, "dir:~/W/Widget", "the old and new scopes are the same scope"),
    ],
)
def test_an_invalid_scope_is_refused_before_anything_is_written(
    store: Store, work: Path, now: datetime, old: str, new: str, message: str
) -> None:
    store.save(draft(), now)
    before = files(work / "bog")
    with pytest.raises(StoreError, match="^" + re.escape(message)):
        store.rescope(old, new, now)
    assert files(work / "bog") == before


def test_a_new_dir_scope_holding_never_store_text_is_refused(work: Path, now: datetime) -> None:
    with Store(work / "bog", [re.compile("(?i)acme")]) as store:
        store.save(draft(), now)
        with pytest.raises(StoreError) as raised:
            store.rescope(OLD, "dir:~/w/acme-widget", now)
    assert "never_store" in str(raised.value) and "acme" not in str(raised.value)


def test_other_scopes_are_kept_as_they_are(store: Store, now: datetime) -> None:
    original = store.save(draft(scope=("lang:Python", "lang:python", OLD)), now)
    store.rescope(OLD, NEW, now)
    assert head(store, original).scope == ("lang:Python", "lang:python", NEW)


def test_a_contradiction_of_a_retired_memory_is_dropped_from_the_copy(store: Store, now: datetime) -> None:
    gone = store.save(draft("Retired view", scope=(), source={"type": "extracted"}), now)
    disagreeing = store.save(draft("Disagrees", contradicts=(gone.id,)), now)
    newer = store.save(draft("Newer"), now + timedelta(minutes=1))
    store.retire([gone.id])
    later = now + timedelta(hours=1)
    assert len(store.rescope(OLD, NEW, later, dry_run=True)) == 2
    assert sorted(m.id for m in store.rescope(OLD, NEW, later)) == [disagreeing.id, newer.id]
    assert head(store, disagreeing).contradicts == ()
    assert head(store, newer).scope == (NEW,)
