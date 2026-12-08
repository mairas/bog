from __future__ import annotations

import os
import re
import stat
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog.mask import REDACTED, WITHHELD
from bog.store import store as store_module
from bog.store.files import Memory, filename, parse, render
from bog.store.index import MAX_QUERY_PHRASES, Index, Listed, fts_query
from bog.store.store import Changes, Draft, Store, Stored, StoreError, StoreWarning


@pytest.fixture
def root(work: Path) -> Path:
    return work / "bog"


@pytest.fixture
def store(root: Path) -> Iterator[Store]:
    with Store(root) as s:
        yield s


def learning(
    summary: str = "An ordinary summary",
    *,
    title: str = "A learning",
    body: str = "",
    scope: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    created: datetime | None = None,
) -> Draft:
    return Draft("learning", title, summary, body=body, scope=scope, tags=tags, created=created)


def current_ids(store: Store, query: str) -> list[int]:
    return sorted(hit.memory.id for hit in store.search(query))


def ids_at(store: Store, query: str, at: datetime) -> list[int]:
    return sorted(hit.memory.id for hit in store.search(query, at=at))


def reread(store: Store, memory: Memory) -> Memory:
    found = store.get(memory.id)
    assert found is not None
    return found


def test_save_get_and_search(store: Store, now: datetime) -> None:
    saved = store.save(learning("Scrape node_exporter on port nine", body="Details."), now)
    assert saved.id == 1
    assert saved.created == now and saved.written_at == now
    assert saved.source == {"type": "explicit"}
    assert reread(store, saved) == saved
    for query in ("scrape", '"node_exporter"', "exporter"):
        assert current_ids(store, query) == [saved.id], query


def test_a_save_writes_a_file_under_its_kind(store: Store, root: Path, now: datetime) -> None:
    saved = store.save(learning(title="Port nine"), now)
    assert [p.name for p in (root / "memories" / "learning").iterdir()] == [f"{saved.id}-port-nine.md"]


def test_ids_count_up(store: Store, now: datetime) -> None:
    assert [store.save(learning(), now).id for _ in range(3)] == [1, 2, 3]


def test_supersede_and_restore_follow_valid_time(store: Store, now: datetime) -> None:
    t1, t2, t3 = now, now + timedelta(hours=1), now + timedelta(hours=2)
    a = store.save(learning("alpha first", body="version A"), t1)
    b = store.supersede(a.id, learning("alpha second", body="version B"), t2)
    assert current_ids(store, "alpha") == [b.id]
    assert ids_at(store, "alpha", t1 + timedelta(minutes=30)) == [a.id]
    old = reread(store, a)
    assert (old.superseded_by, old.invalidated_at) == (b.id, t2)
    assert b.supersedes == (a.id,)

    c = store.restore(a.id, t3)
    assert (c.title, c.summary, c.body) == (a.title, a.summary, a.body)
    assert c.supersedes == (b.id,), "restore supersedes the chain's head"
    assert c.source == {"type": "explicit", "restored_from": str(a.id)}
    assert current_ids(store, "alpha") == [c.id]
    assert ids_at(store, "alpha", t3 - timedelta(seconds=1)) == [b.id]
    assert reread(store, a).superseded_by == b.id, "as-of history is not rewritten"


def test_as_of_over_a_fixture_history(store: Store, now: datetime) -> None:
    """A hand-computed expectation, minute by minute."""

    def at(minute: int) -> datetime:
        return now + timedelta(minutes=minute)

    a = store.save(learning("history", title="A"), at(0))
    b = store.supersede(a.id, learning("history", title="B"), at(10))
    c = store.save(learning("history", title="C"), at(20))
    d = store.supersede(c.id, learning("history", title="D"), at(30))
    e = store.restore(a.id, at(40))
    late = store.supersede(c.id, learning("history", title="late", created=at(25)), at(50))
    expected = {
        -1: [],
        0: [a.id],
        9: [a.id],
        10: [b.id],
        20: [b.id, c.id],
        25: [b.id, c.id, late.id],
        30: [b.id, d.id],
        40: [d.id, e.id],
        60: [d.id, e.id],
    }
    for minute, want in expected.items():
        assert ids_at(store, "history", at(minute)) == sorted(want), f"minute {minute}"
    assert current_ids(store, "history") == sorted([d.id, e.id])


def test_the_later_of_two_writers_superseding_one_memory_supersedes_the_head(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    c = store.supersede(a.id, learning("alpha"), now + timedelta(hours=2))
    assert c.supersedes == (b.id,)
    assert reread(store, b).superseded_by == c.id
    assert reread(store, a).superseded_by == b.id
    assert current_ids(store, "alpha") == [c.id]


def test_an_earlier_writer_losing_the_race_is_written_already_superseded(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=2))
    c = store.supersede(a.id, learning("alpha", created=now + timedelta(hours=1)), now + timedelta(hours=3))
    assert (c.superseded_by, c.invalidated_at, c.supersedes) == (b.id, b.created, ())
    assert reread(store, c) == c
    assert reread(store, b).superseded_by is None
    assert current_ids(store, "alpha") == [b.id]
    assert ids_at(store, "alpha", now + timedelta(minutes=90)) == [a.id, c.id]


def test_a_tie_on_created_goes_to_the_new_write(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now)
    assert (b.supersedes, b.superseded_by) == ((a.id,), None)
    assert current_ids(store, "alpha") == [b.id]
    assert ids_at(store, "alpha", now) == [b.id]


def test_an_update_backdated_before_its_target_is_written_already_superseded(store: Store, now: datetime) -> None:
    target = store.save(learning("alpha"), now)
    backdated = store.supersede(target.id, learning("alpha", created=now - timedelta(days=1)), now)
    assert (backdated.superseded_by, backdated.invalidated_at, backdated.supersedes) == (target.id, target.created, ())
    assert reread(store, target).superseded_by is None
    assert current_ids(store, "alpha") == [target.id]


def test_history_lists_superseded_memories_and_head_follows_the_chain(store: Store, now: datetime) -> None:
    first = store.save(learning("The first word"), now)
    other = store.save(Draft("decision", "Another kind"), now)
    second = store.revise(first.id, Changes(summary="The second word"), now + timedelta(minutes=1))
    assert [m.id for m in store.history("learning")] == [second.id, first.id]
    assert store.head(first.id).id == second.id and store.head(other.id).id == other.id
    with pytest.raises(StoreError, match="no memory"):
        store.head(999)


def test_a_save_without_a_target_supersedes_nothing(store: Store, now: datetime) -> None:
    def checkpoint(minute: int) -> Memory:
        draft = Draft(kind="checkpoint", title="Release", status="open", scope=("repo:a/x",))
        return store.save(draft, now + timedelta(minutes=minute))

    first, second = checkpoint(0), checkpoint(1)
    assert (first.supersedes, second.supersedes) == ((), ())
    assert {m.id for m in store.memories(kind="checkpoint")} == {first.id, second.id}


def test_a_draft_that_contradicts_a_memory_records_it_and_leaves_it_current(store: Store, now: datetime) -> None:
    old = store.save(learning("alpha first"), now)
    new = store.save(replace(learning("alpha second"), contradicts=(old.id,)), now + timedelta(hours=1))
    assert new.contradicts == (old.id,) and new.supersedes == ()
    assert reread(store, new).contradicts == (old.id,)
    assert reread(store, old).superseded_by is None and current_ids(store, "alpha") == [old.id, new.id]


def test_a_draft_that_contradicts_an_unknown_memory_is_refused(store: Store, root: Path, now: datetime) -> None:
    with pytest.raises(StoreError, match="no memory bog:42"):
        store.save(replace(learning(), contradicts=(42,)), now)
    assert list((root / "memories").rglob("*.md")) == []


def test_a_memory_may_have_several_repo_and_dir_scopes(store: Store, now: datetime) -> None:
    scope = ("repo:a/x", "repo:a/y", "dir:~/w/x", "dir:~/w/y")
    assert store.save(Draft(kind="note", title="t", scope=scope), now).scope == scope


def test_an_invalidation_time_already_set_is_kept(store: Store, root: Path, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    [path] = (root / "memories" / "learning").iterdir()
    path.write_text(
        path.read_text().replace("invalidated_at: ''", f"invalidated_at: '{(now + timedelta(hours=1)).isoformat()}'")
    )
    store.supersede(a.id, learning("alpha"), now + timedelta(hours=2))
    assert reread(store, a).invalidated_at == now + timedelta(hours=1)


# Joined from parts, so that secret scanning does not take it for a leaked token.
TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

INVALID = {
    "unknown kind": Draft(kind="rumour", title="t"),
    "empty title": Draft(kind="note", title="  "),
    "bad scope": Draft(kind="note", title="t", scope=("planet:mars",)),
    "checkpoint without status": Draft(kind="checkpoint", title="t"),
    "checkpoint bad status": Draft(kind="checkpoint", title="t", status="closed"),
    "status on a learning": Draft(kind="learning", title="t", status="open"),
    "naive created": Draft(kind="note", title="t", created=datetime(2026, 1, 1)),
    "unknown layer": Draft(kind="note", title="t", source={"type": "rumour"}),
    "url scope": Draft(kind="note", title="t", scope=("repo:https://git.example/a/x",)),
    "url scope with a password": Draft(
        kind="note", title="t", scope=("repo:https://bot:" + "hunter" + "2pass@git.example/a/x",)
    ),
    "credential in a scope": Draft(kind="note", title="t", scope=("tool:uv?token=" + "abc" + "def123",)),
    "token as a scope name": Draft(kind="note", title="t", scope=("tool:" + TOKEN,)),
    "space in a non-ASCII name": Draft(kind="note", title="t", scope=("umbrella:sääntö toimikunta",)),
    "user and host in a non-ASCII name": Draft(kind="note", title="t", scope=("repo:käyttäjä@palvelin.example/x",)),
    "name starting with an underscore": Draft(kind="note", title="t", scope=("umbrella:_a",)),
    "repo owner starting with an underscore": Draft(kind="note", title="t", scope=("repo:_a/x",)),
    "query in a non-ASCII name": Draft(kind="note", title="t", scope=("tool:työkalu?avain=arvo",)),
    "colon in a non-ASCII name": Draft(kind="note", title="t", scope=("lang:kieli:ä",)),
    "name starting with a mark": Draft(kind="note", title="t", scope=("umbrella:\u0308a",)),
    **{
        f"dir {name}": Draft(kind="note", title="t", scope=(scope,))
        for name, scope in {
            "with a .. segment": "dir:~/w/../x",
            "starting with ..": "dir:~/../x",
            "ending in ..": "dir:~/w/..",
            "with a . segment": "dir:~/w/./x",
            "with a newline": "dir:~/w/a\nb",
            "with a tab": "dir:~/w/a\tb",
            "with a NUL": "dir:~/w/a\x00b",
            "with DEL": "dir:~/w/a\x7fb",
            "with a C1 control": "dir:~/w/a\x85b",
            "with an undecodable byte": "dir:~/w/a\udcffb",
            "absolute": "dir:/home/someone/x",
            "relative": "dir:w/x",
            "of another user's home": "dir:~someone/x",
            "of home itself": "dir:~",
            "with a trailing slash": "dir:~/w/x/",
            "with an empty segment": "dir:~/w//x",
            "empty": "dir:",
            "holding a credential": "dir:~/w/password=" + "hunter" + "22",
            "holding a token": "dir:~/w/" + TOKEN,
        }.items()
    },
}


@pytest.mark.parametrize("draft", INVALID.values(), ids=INVALID.keys())
def test_an_invalid_draft_is_refused_and_writes_nothing(store: Store, root: Path, now: datetime, draft: Draft) -> None:
    with pytest.raises(StoreError):
        store.save(draft, now)
    assert list((root / "memories").rglob("*.md")) == []


@pytest.mark.parametrize(
    "scope",
    [
        "repo:a/x",
        "repo:My-Org/some.repo_name",
        "repo:local-dir",
        "umbrella:client-a",
        "lang:python",
        "tool:uv",
        "everywhere",
        "repo:yhdistys/sääntötoimikunta",
        "repo:Örebro-Föreningen/stadgar",
        "umbrella:sääntötoimikunta",
        "tool:työkalu_2",
        "dir:~/w/widget",
        "dir:~/My Projects/sääntö toimikunta",
        "dir:~/.config/tool",
        "dir:~/w/...",
        "dir:~/w/a..b",
        "dir:~/w/~",
        "dir:~/w/C:x",
    ],
)
def test_plain_scopes_are_accepted(store: Store, now: datetime, scope: str) -> None:
    assert store.save(Draft(kind="note", title="t", scope=(scope,)), now).scope == (scope,)


def test_a_decomposed_scope_is_saved_composed(store: Store, now: datetime) -> None:
    decomposed = "umbrella:sa\u0308a\u0308nto\u0308"
    assert store.save(Draft(kind="note", title="t", scope=(decomposed,)), now).scope == ("umbrella:sääntö",)


def test_a_refused_scope_is_not_echoed_with_its_credential(store: Store, now: datetime) -> None:
    password = "hunter" + "2pass"
    with pytest.raises(StoreError) as refused:
        store.save(Draft(kind="note", title="t", scope=(f"repo:https://bot:{password}@git.example/a/x",)), now)
    assert password not in str(refused.value)


@pytest.mark.parametrize("scope", ["dir:~/w/x/", "dir:~/w/../x", "dir:~/w/a\tb", "dir:/srv/x"])
def test_a_refused_dir_scope_states_the_dir_rules(store: Store, now: datetime, scope: str) -> None:
    with pytest.raises(
        StoreError, match=re.escape("no trailing slash, no empty, '.' or '..' segment and no control characters")
    ):
        store.save(Draft(kind="note", title="t", scope=(scope,)), now)


def test_a_dir_scope_holding_never_store_text_is_refused_without_echoing_it(root: Path, now: datetime) -> None:
    with Store(root, [re.compile("(?i)acme corp")]) as store:
        with pytest.raises(StoreError) as refused:
            store.save(Draft(kind="note", title="t", scope=("dir:~/w/Acme Corp/site",)), now)
        assert "Acme Corp" not in str(refused.value)
        assert store.save(Draft(kind="note", title="t", scope=("dir:~/w/widget",)), now).scope == ("dir:~/w/widget",)
    assert [p.name for p in (root / "memories").rglob("*.md")] == ["1-t.md"]


def test_a_created_later_than_now_is_refused(store: Store, root: Path, now: datetime) -> None:
    with pytest.raises(StoreError, match="later than now"):
        store.save(learning(created=now + timedelta(seconds=1)), now)
    a = store.save(learning(created=now), now)
    with pytest.raises(StoreError, match="later than now"):
        store.supersede(a.id, learning(created=now + timedelta(days=365)), now)
    assert len(list((root / "memories").rglob("*.md"))) == 1


def test_a_checkpoint_done(store: Store, now: datetime) -> None:
    draft = Draft(kind="checkpoint", title="Release", status="open", scope=("repo:a/x",))
    opened = store.save(draft, now)
    done = store.revise(opened.id, Changes(status="done"), now + timedelta(minutes=1))
    assert (done.status, done.scope, done.supersedes) == ("done", ("repo:a/x",), (opened.id,))
    assert store.memories(kind="checkpoint") == [done]


def test_errors_for_unknown_ids(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    with pytest.raises(StoreError, match="no memory bog:99"):
        store.supersede(99, learning(), now)
    with pytest.raises(StoreError, match="no memory bog:99"):
        store.restore(99, now)
    with pytest.raises(StoreError, match="already current"):
        store.restore(a.id, now)
    assert store.get(99) is None


def test_a_chain_pointing_at_a_missing_memory_is_refused(store: Store, root: Path, now: datetime) -> None:
    a = store.save(learning(), now)
    b = store.supersede(a.id, learning(), now + timedelta(hours=1))
    next((root / "memories" / "learning").glob(f"{b.id}-*.md")).unlink()
    with pytest.raises(StoreError, match=f"bog:{b.id}, which does not exist"):
        store.supersede(a.id, learning(), now + timedelta(hours=2))


def test_a_save_is_masked_and_withheld(root: Path, now: datetime) -> None:
    token = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    with Store(root, never_store=(re.compile(r"(?i)acme corp"),)) as store:
        saved = store.save(
            learning(
                f"Use {token} for Acme Corp",
                title="Token for ACME CORP",
                body=f"export GITHUB_TOKEN={token}\nmail ops@my-boat.local",
                tags=("acme corp",),
            ),
            now,
        )
        text = next((root / "memories").rglob("*.md")).read_text()
        assert token not in text and "acme" not in text.lower()
        assert REDACTED in saved.summary and WITHHELD in saved.summary and WITHHELD in saved.title
        assert saved.tags == (WITHHELD,)
        assert "ops@my-boat.local" in saved.body, "email addresses are not masked"
        assert store.search("acme") == []


def test_source_values_are_masked_and_withheld(root: Path, now: datetime) -> None:
    token = TOKEN
    source = {"type": "explicit", "session": f"auth {token} for Acme Corp", "cites": ("acme corp", "u-1")}
    with Store(root, never_store=(re.compile(r"(?i)acme corp"),)) as store:
        saved = store.save(Draft(kind="note", title="t", source=source), now)
        text = next((root / "memories").rglob("*.md")).read_text()
    assert token not in text and "acme" not in text.lower()
    assert REDACTED in saved.source["session"] and WITHHELD in saved.source["session"]
    assert saved.source["cites"] == (WITHHELD, "u-1")


def test_a_hand_edit_before_a_supersede_is_kept(store: Store, root: Path, now: datetime) -> None:
    a = store.save(learning(body="original"), now)
    [path] = (root / "memories" / "learning").iterdir()
    path.write_text(path.read_text().replace("original", "edited by hand"))
    store.supersede(a.id, learning(), now + timedelta(hours=1))
    old = reread(store, a)
    assert old.body == "edited by hand"
    assert old.superseded_by is not None


def test_a_hand_edit_racing_the_supersession_write_is_kept(
    store: Store, root: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = store.save(learning(body="original"), now)
    [path] = (root / "memories" / "learning").iterdir()
    write_temp = store_module.write_temp
    edits: list[Path] = []

    def edit_once_then_write(target: Path, text: str) -> Path:
        if target == path and not edits:
            edits.append(target)
            target.write_text(target.read_text().replace("original", "edited by hand"))
        return write_temp(target, text)

    monkeypatch.setattr(store_module, "write_temp", edit_once_then_write)
    store.supersede(a.id, learning(), now + timedelta(hours=1))
    old = reread(store, a)
    assert edits and (old.body, old.superseded_by) == ("edited by hand", a.id + 1)
    assert [p.name for p in path.parent.iterdir() if p.name.startswith(".")] == [], "no temp file left"


def test_a_head_left_unmarked_is_superseded_and_the_chain_goes_on(
    store: Store, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = store.save(learning("alpha"), now)

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Store, "_mark_superseded", fail)
    with pytest.warns(StoreWarning, match=f"bog:{a.id + 1} is saved, but bog:{a.id} is not marked .*disk full"):
        b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    monkeypatch.undo()
    assert b.supersedes == (a.id,)
    assert reread(store, a).superseded_by is None, "the file was not marked"

    def one_current() -> None:
        assert current_ids(store, "alpha") == [b.id]
        assert [m.id for m in store.memories()] == [b.id]
        assert ids_at(store, "alpha", now + timedelta(minutes=30)) == [a.id]
        assert ids_at(store, "alpha", now + timedelta(hours=1)) == [b.id]
        assert (store.status().memories, store.status().current) == (2, 1)

    one_current()
    assert store.reindex() == 2
    one_current()
    c = store.supersede(b.id, learning("alpha"), now + timedelta(hours=2))
    assert c.supersedes == (b.id,)
    d = store.supersede(a.id, learning("alpha"), now + timedelta(hours=3))
    assert d.supersedes == (c.id,), "the chain runs on from the unmarked head"
    assert store.restore(a.id, now + timedelta(hours=4)).supersedes == (d.id,)
    assert len(current_ids(store, "alpha")) == 1


def head_unparsable(head: Path, _: pytest.MonkeyPatch) -> None:
    head.write_text("no frontmatter\n")


def head_holds_another_id(head: Path, _: pytest.MonkeyPatch) -> None:
    head.write_text(head.read_text().replace("id: 1\n", "id: 77\n"))


def head_keeps_changing(head: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_temp = store_module.write_temp

    def edit_then_write(target: Path, text: str) -> Path:
        if target == head:
            target.write_text(target.read_text() + "edited again\n")
        return write_temp(target, text)

    monkeypatch.setattr(store_module, "write_temp", edit_then_write)


@pytest.mark.parametrize(
    ("break_head", "reason"),
    [
        (head_unparsable, "no frontmatter"),
        (head_holds_another_id, "now holds bog:77"),
        (head_keeps_changing, "keeps changing"),
    ],
)
def test_a_head_that_cannot_be_marked_leaves_the_new_memory_current_with_a_warning(
    store: Store,
    root: Path,
    now: datetime,
    monkeypatch: pytest.MonkeyPatch,
    break_head: Callable[[Path, pytest.MonkeyPatch], None],
    reason: str,
) -> None:
    a = store.save(learning("alpha"), now)
    [head] = (root / "memories" / "learning").iterdir()
    update = store.index.update

    def break_head_then_update(path: Path) -> None:
        if path != head:
            break_head(head, monkeypatch)
        update(path)

    monkeypatch.setattr(store.index, "update", break_head_then_update)
    with pytest.warns(StoreWarning, match=reason):
        b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    monkeypatch.undo()
    assert reread(store, b) == b
    current = current_ids(store, "alpha")
    assert b.id in current and a.id not in current


def test_ids_are_not_reused_after_the_highest_file_is_deleted(store: Store, root: Path, now: datetime) -> None:
    store.save(learning(), now)
    top = store.save(learning(), now)
    next((root / "memories" / "learning").glob(f"{top.id}-*.md")).unlink()
    assert store.save(learning(), now).id == top.id + 1


def test_ids_stay_above_the_index_when_the_counter_is_behind(store: Store, root: Path, now: datetime) -> None:
    store.save(learning(), now)
    store.save(learning(), now)
    (root / "state" / "counter").write_text("1\n")
    assert store.save(learning(), now).id == 3


def test_a_save_past_the_last_id_is_refused(store: Store, root: Path, now: datetime) -> None:
    (root / "state" / "counter").write_text(f"{2**63}\n")
    with pytest.raises(StoreError, match="no ids left"):
        store.save(learning(), now)
    assert list((root / "memories").rglob("*.md")) == []


def test_get_and_search_see_files_added_by_hand(store: Store, root: Path, now: datetime) -> None:
    saved = store.save(learning("alpha"), now)
    [path] = (root / "memories" / "learning").iterdir()
    copy = path.with_name("500-copy.md")
    copy.write_text(path.read_text().replace(f"id: {saved.id}\n", "id: 500\n"))
    assert reread(store, saved).id == saved.id
    assert current_ids(store, "alpha") == [saved.id, 500]


def test_status_counts_and_lists_broken_files(store: Store, root: Path, now: datetime) -> None:
    a = store.save(learning(), now)
    store.supersede(a.id, learning(), now + timedelta(hours=1))
    broken = root / "memories" / "note" / "9-broken.md"
    broken.parent.mkdir()
    broken.write_text("no frontmatter\n")
    status = store.status()
    assert (status.memories, status.current) == (2, 1)
    assert [e.path for e in status.errors] == [broken]


def edit_supersedes(store: Store, memory_id: int, supersedes: tuple[int, ...]) -> None:
    """A hand edit of a memory file's `supersedes` list."""
    path = store.index.path(memory_id)
    assert path is not None
    path.write_text(render(replace(parse(path.read_text()), supersedes=supersedes)))


def test_status_names_a_memory_hidden_by_a_wrong_id_in_supersedes(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    b = store.save(learning(), now + timedelta(minutes=1))
    edit_supersedes(store, b.id, (a.id,))
    status = store.status()
    assert (status.memories, status.current) == (2, 1)
    assert (status.listed_only, status.cycles) == ([Listed(a.id, (b.id,))], [])


def test_status_names_every_memory_listing_a_hidden_one(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    b = store.save(learning(), now + timedelta(minutes=1))
    c = store.save(learning(), now + timedelta(minutes=2))
    edit_supersedes(store, b.id, (a.id,))
    edit_supersedes(store, c.id, (a.id,))
    assert store.status().listed_only == [Listed(a.id, (b.id, c.id))]


def test_status_does_not_list_a_completed_supersession(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    store.supersede(a.id, learning(), now + timedelta(hours=1))
    status = store.status()
    assert (status.listed_only, status.cycles) == ([], [])


def test_status_lists_an_interrupted_supersession(store: Store, now: datetime, monkeypatch: pytest.MonkeyPatch) -> None:
    a = store.save(learning(), now)

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Store, "_mark_superseded", fail)
    with pytest.warns(StoreWarning):
        b = store.supersede(a.id, learning(), now + timedelta(hours=1))
    monkeypatch.undo()
    assert store.status().listed_only == [Listed(a.id, (b.id,))]


def test_status_reports_supersession_cycles(store: Store, now: datetime) -> None:
    a, b, c, d = (store.save(learning(), now + timedelta(minutes=i)) for i in range(4))
    edit_supersedes(store, a.id, (a.id,))
    edit_supersedes(store, b.id, (c.id,))
    edit_supersedes(store, c.id, (b.id,))
    edit_supersedes(store, d.id, (b.id,))
    status = store.status()
    assert (status.memories, status.current) == (4, 1)
    assert status.cycles == [(a.id,), (b.id, c.id)]
    assert status.listed_only == [], "a memory in a cycle is reported as a cycle only"


def test_two_loops_sharing_a_memory_are_one_cycle(store: Store, now: datetime) -> None:
    a, b, c = (store.save(learning(), now + timedelta(minutes=i)) for i in range(3))
    edit_supersedes(store, a.id, (b.id,))
    edit_supersedes(store, b.id, (a.id, c.id))
    edit_supersedes(store, c.id, (b.id,))
    assert store.status().cycles == [(a.id, b.id, c.id)]


def test_a_memory_a_cycle_lists_is_reported_apart_from_the_cycle(store: Store, now: datetime) -> None:
    a, b, c = (store.save(learning(), now + timedelta(minutes=i)) for i in range(3))
    edit_supersedes(store, a.id, (b.id, c.id))
    edit_supersedes(store, b.id, (a.id,))
    status = store.status()
    assert (status.cycles, status.listed_only) == ([(a.id, b.id)], [Listed(c.id, (a.id,))])


def test_an_invalidated_memory_that_is_also_listed_is_not_reported(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    b = store.save(learning(), now + timedelta(minutes=1))
    store.invalidate(a.id, now + timedelta(minutes=2), now + timedelta(minutes=2))
    edit_supersedes(store, b.id, (a.id,))
    assert store.status().listed_only == []


def test_a_long_chain_is_no_cycle(store: Store) -> None:
    # Cycle detection is linear: a closure over a chain this long took seconds.
    links = 5_000
    store.index.db.executemany(
        "INSERT INTO supersessions (id, superseded) VALUES (?, ?)", ((i + 1, i) for i in range(links))
    )
    started = time.monotonic()
    assert store.index.cycles() == []
    assert time.monotonic() - started < 1


def test_reindex_rebuilds_with_the_same_results(store: Store, root: Path, now: datetime) -> None:
    for i in range(5):
        store.save(learning(f"alpha {i}"), now + timedelta(minutes=i))
    before = [h.memory.id for h in store.search("alpha")]
    assert store.reindex() == 5
    assert [h.memory.id for h in store.search("alpha")] == before


def test_a_deleted_index_is_rebuilt_by_the_next_store(root: Path, now: datetime) -> None:
    with Store(root) as store:
        saved = store.save(learning("alpha"), now)
    (root / "index.sqlite").unlink()
    for name in ("index.sqlite-wal", "index.sqlite-shm"):
        (root / name).unlink(missing_ok=True)
    with Store(root) as store:
        assert current_ids(store, "alpha") == [saved.id]


@pytest.fixture
def permissive_umask() -> Iterator[None]:
    old = os.umask(0)
    try:
        yield
    finally:
        os.umask(old)


def test_directories_are_0700_and_files_0600_under_a_permissive_umask(
    root: Path, now: datetime, permissive_umask: None
) -> None:
    with Store(root) as store:
        a = store.save(learning(), now)
        store.supersede(a.id, learning(), now + timedelta(hours=1))
        store.search("ordinary")
        paths = [root, *root.rglob("*")]
        modes = {p.relative_to(root).as_posix(): stat.S_IMODE(p.stat().st_mode) for p in paths}
    expected = {".", "memories", "memories/learning", "state", "state/counter", "state/store.lock", "index.sqlite"}
    assert set(modes) >= expected | {"index.sqlite-wal", "index.sqlite-shm"}
    wrong = {name: oct(mode) for name, mode in modes.items() if mode != (0o700 if (root / name).is_dir() else 0o600)}
    assert wrong == {}


def test_invalidate_ends_a_current_memory_without_a_successor(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    gone = store.invalidate(a.id, now + timedelta(hours=1), now + timedelta(hours=2))
    assert gone is not None and (gone.invalidated_at, gone.superseded_by) == (now + timedelta(hours=1), None)
    assert reread(store, a) == gone
    assert current_ids(store, "alpha") == []
    assert ids_at(store, "alpha", now + timedelta(minutes=59)) == [a.id]
    assert ids_at(store, "alpha", now + timedelta(hours=1)) == []


def test_invalidate_leaves_a_memory_that_is_not_current(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    assert store.invalidate(a.id, now + timedelta(hours=2), now + timedelta(hours=2)) is None
    assert reread(store, a).invalidated_at == b.created
    assert store.invalidate(b.id, now + timedelta(hours=2), now + timedelta(hours=2)) is not None
    assert store.invalidate(b.id, now + timedelta(hours=3), now + timedelta(hours=3)) is None
    assert reread(store, b).invalidated_at == now + timedelta(hours=2)


@pytest.mark.parametrize(
    ("offset", "message"), [(timedelta(seconds=-1), "earlier than its created"), (timedelta(days=2), "later than now")]
)
def test_invalidate_refuses_a_time_outside_the_memory_s_life(
    store: Store, now: datetime, offset: timedelta, message: str
) -> None:
    a = store.save(learning("alpha"), now)
    with pytest.raises(StoreError, match=message):
        store.invalidate(a.id, now + offset, now + timedelta(days=1))
    assert reread(store, a) == a


def test_invalidate_an_unknown_memory_is_refused(store: Store, now: datetime) -> None:
    with pytest.raises(StoreError, match="no memory bog:7"):
        store.invalidate(7, now, now)


def test_reserve_keeps_ids_below_a_floor_unused(store: Store, now: datetime) -> None:
    store.save(learning(), now)
    store.reserve(1000)
    assert store.save(learning(), now).id == 1000
    store.reserve(10)
    assert store.save(learning(), now).id == 1001, "the counter never falls"


def test_ranks_are_the_search_hits_ids_and_ranks(store: Store, now: datetime) -> None:
    old = store.save(learning("Gasket torque"), now)
    store.supersede(old.id, learning("Gasket torque values"), now)
    store.save(learning("Gasket"), now)
    store.save(learning("Unrelated"), now)
    hits = store.search("gasket torque")
    assert len(hits) == 2
    assert store.ranks("gasket torque") == {h.memory.id: h.rank for h in hits}
    assert store.ranks("gasket torque", limit=1) == {hits[0].memory.id: hits[0].rank}
    assert store.ranks("") == {}


def test_a_query_word_repeated_becomes_one_phrase() -> None:
    assert fts_query("gasket\0Gasket gasket torque") == '"gasket" OR "torque"'


def test_a_query_is_cut_to_a_bounded_number_of_phrases() -> None:
    packed = "".join(f'"!gasket{i}#"' for i in range(MAX_QUERY_PHRASES * 3))
    assert fts_query(packed).count(" OR ") == MAX_QUERY_PHRASES - 1


def test_a_nul_in_a_query_separates_words(store: Store, now: datetime) -> None:
    memory = store.save(learning("Gasket torque"), now)
    assert current_ids(store, "gasket\0torque") == [memory.id]
    assert current_ids(store, '"gasket\0torque"') == [memory.id]
    assert list(store.ranks("valve\0gasket")) == [memory.id]


# --- retiring and hiding ------------------------------------------------------


def extracted(summary: str, session: str = "s-1", created: datetime | None = None) -> Draft:
    source = {"type": "extracted", "session": session, "span_end": "u-1", "generation": "1"}
    return Draft("learning", "An extracted lesson", summary, created=created, source=source)


def test_a_retired_memory_moves_unchanged_and_leaves_every_read(store: Store, root: Path, now: datetime) -> None:
    old = store.save(extracted("Windlass slips"), now)
    head = store.supersede(old.id, extracted("Windlass slips when wet"), now + timedelta(hours=1))
    kept = store.save(learning("Windlass manual"), now)
    files = {m.id: root / "memories" / "learning" / filename(m) for m in (old, head)}
    raw = {i: p.read_bytes() for i, p in files.items()}
    assert store.retire([old.id, head.id]) == 2
    for memory_id, path in files.items():
        assert not path.exists()
        assert (root / "retired" / "learning" / path.name).read_bytes() == raw[memory_id]
        assert store.get(memory_id) is None
    assert current_ids(store, "windlass") == [kept.id]
    assert ids_at(store, "windlass", now + timedelta(minutes=30)) == [kept.id]
    assert [m.id for m in store.memories()] == [kept.id]
    assert [m.id for m in store.history("learning")] == [kept.id]
    assert (store.status().memories, store.status().current) == (1, 1)
    assert store.reindex() == 1
    assert current_ids(store, "windlass") == [kept.id]


def test_retiring_again_moves_nothing(store: Store, now: datetime) -> None:
    memory = store.save(extracted("Windlass slips"), now)
    assert store.retire([memory.id]) == 1
    assert store.retire([memory.id]) == 0


def test_only_an_extracted_memory_can_be_retired(store: Store, root: Path, now: datetime) -> None:
    lesson = store.save(extracted("Windlass slips"), now)
    explicit = store.save(learning("Windlass manual"), now)
    with pytest.raises(StoreError, match=f"bog:{explicit.id} is not extracted"):
        store.retire([lesson.id, explicit.id])
    assert sorted(m.id for m in store.memories()) == [lesson.id, explicit.id]
    assert not (root / "retired").exists()


def test_a_retired_id_is_never_given_again(store: Store, now: datetime) -> None:
    memory = store.save(extracted("Windlass slips"), now)
    store.retire([memory.id])
    assert store.save(learning(), now).id == memory.id + 1


def test_retired_directories_are_0700_under_a_permissive_umask(
    root: Path, now: datetime, permissive_umask: None
) -> None:
    with Store(root) as store:
        store.retire([store.save(extracted("Windlass slips"), now).id])
    paths = [root / "retired", *(root / "retired").rglob("*")]
    assert {stat.S_IMODE(p.stat().st_mode) for p in paths if p.is_dir()} == {0o700}
    assert {stat.S_IMODE(p.stat().st_mode) for p in paths if p.is_file()} == {0o600}


def test_a_search_can_hide_memories(store: Store, now: datetime) -> None:
    hidden = store.save(extracted("Windlass slips"), now)
    shown = store.save(learning("Windlass manual"), now)
    assert current_ids(store, "windlass") == [hidden.id, shown.id]
    assert [h.memory.id for h in store.search("windlass", hide=frozenset({hidden.id}))] == [shown.id]
    at = now + timedelta(minutes=1)
    assert [h.memory.id for h in store.search("windlass", at=at, hide=frozenset({hidden.id}))] == [shown.id]


def test_a_memory_whose_successor_was_retired_is_its_own_head(store: Store, now: datetime) -> None:
    kept = store.save(extracted("Windlass slips", session="gone", created=now - timedelta(days=2)), now)
    successor = store.supersede(
        kept.id, extracted("Windlass slips when wet", session="rebuilt", created=now - timedelta(days=1)), now
    )
    store.retire([successor.id])
    assert store.head(kept.id) == reread(store, kept)
    assert store.memories() == []
    restored = store.restore(kept.id, now)
    assert restored.supersedes == (kept.id,)
    assert store.head(kept.id).id == restored.id
    assert reread(store, kept).superseded_by == restored.id


def test_a_successor_neither_indexed_nor_retired_is_still_an_error(store: Store, root: Path, now: datetime) -> None:
    kept = store.save(extracted("Windlass slips", created=now - timedelta(days=2)), now)
    successor = store.supersede(kept.id, extracted("Windlass slips when wet", created=now - timedelta(days=1)), now)
    (root / "memories" / "learning" / filename(successor)).unlink()
    with pytest.raises(StoreError, match=f"superseded by bog:{successor.id}, which does not exist"):
        store.head(kept.id)


# --- reads for the web view -----------------------------------------------------


@pytest.fixture
def reconciles(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []
    reconcile = Index.reconcile

    def counted(self: Index) -> None:
        calls.append(None)
        reconcile(self)

    monkeypatch.setattr(Index, "reconcile", counted)
    return calls


def statuses(found: Iterable[Stored]) -> list[tuple[int, str]]:
    return [(s.memory.id, s.status) for s in found]


def test_a_retired_memory_is_read_by_id(store: Store, now: datetime) -> None:
    memory = store.save(extracted("Windlass slips"), now)
    store.retire([memory.id])
    assert store.retired_memory(memory.id) == memory
    assert store.many([memory.id]) == {memory.id: Stored(memory, "retired")}
    assert store.retired_memories() == [memory]


def test_an_id_neither_indexed_nor_retired_is_none(store: Store, now: datetime) -> None:
    memory = store.save(extracted("Windlass slips"), now)
    store.retire([memory.id])
    other = store.save(learning(), now)
    for missing in (other.id + 1, memory.id * 10, memory.id * 10 + memory.id):
        assert store.retired_memory(missing) is None
        assert store.many([missing]) == {}
        assert store.chain(missing) == []
    assert store.retired_memory(other.id) is None, "an indexed memory is not retired"


def test_a_store_with_no_retired_directory_has_no_retired_memories(store: Store, root: Path) -> None:
    assert not (root / "retired").exists()
    assert store.retired_memories() == []
    assert store.retired_memory(1) is None


def test_many_marks_each_memory_current_superseded_or_retired(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    gone = store.save(extracted("Windlass slips"), now)
    store.retire([gone.id])
    found = store.many([a.id, b.id, gone.id, b.id + 100])
    assert {i: s.status for i, s in found.items()} == {a.id: "superseded", b.id: "current", gone.id: "retired"}
    assert found[b.id].memory == b


def test_reading_five_ids_reconciles_once(store: Store, now: datetime, reconciles: list[None]) -> None:
    ids = [store.save(learning(), now).id for _ in range(5)]
    reconciles.clear()
    assert sorted(store.many(ids)) == ids
    assert len(reconciles) == 1


def test_reads_after_one_reconcile_reconcile_no_more(store: Store, now: datetime, reconciles: list[None]) -> None:
    memory = store.save(extracted("Windlass slips"), now)
    reconciles.clear()
    store.reconcile()
    store.many([memory.id], reconcile=False)
    store.chain(memory.id, reconcile=False)
    store.captured("s-1", reconcile=False)
    store.version(reconcile=False)
    store.search("windlass", reconcile=False)
    assert len(reconciles) == 1


def test_the_middle_of_a_three_memory_chain_gives_all_three_in_order(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    c = store.supersede(b.id, learning("alpha"), now + timedelta(hours=2))
    expected = [(a.id, "superseded"), (b.id, "superseded"), (c.id, "current")]
    for memory in (a, b, c):
        assert statuses(store.chain(memory.id)) == expected


def test_a_memory_listed_only_in_another_s_supersedes_finds_its_successor(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    b = store.save(learning(), now + timedelta(minutes=1))
    edit_supersedes(store, b.id, (a.id,))
    assert statuses(store.chain(a.id)) == [(a.id, "superseded"), (b.id, "current")]
    assert statuses(store.chain(b.id)) == [(a.id, "superseded"), (b.id, "current")]


def test_a_write_that_lost_the_race_is_in_its_head_s_chain(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    late = store.supersede(a.id, learning("alpha"), now + timedelta(hours=2))
    lost = store.supersede(a.id, learning("alpha", created=now + timedelta(hours=1)), now + timedelta(hours=3))
    assert lost.superseded_by == late.id
    expected = [(a.id, "superseded"), (lost.id, "superseded"), (late.id, "current")]
    for memory in (a, lost, late):
        assert statuses(store.chain(memory.id)) == expected


def test_a_chain_holds_its_retired_memories_marked(store: Store, now: datetime) -> None:
    kept = store.save(extracted("Windlass slips", session="gone", created=now - timedelta(days=2)), now)
    successor = store.supersede(
        kept.id, extracted("Windlass slips when wet", session="rebuilt", created=now - timedelta(days=1)), now
    )
    store.retire([successor.id])
    assert statuses(store.chain(kept.id)) == [(kept.id, "superseded"), (successor.id, "retired")]
    assert statuses(store.chain(successor.id)) == [(kept.id, "superseded"), (successor.id, "retired")]


def test_a_chain_loop_is_an_error(store: Store, now: datetime) -> None:
    a, b = (store.save(learning(), now + timedelta(minutes=i)) for i in range(2))
    edit_supersedes(store, a.id, (b.id,))
    edit_supersedes(store, b.id, (a.id,))
    for memory in (a, b):
        with pytest.raises(StoreError, match="loops"):
            store.chain(memory.id)


def test_a_loop_behind_a_memory_is_an_error(store: Store, now: datetime) -> None:
    a, b, c = (store.save(learning(), now + timedelta(minutes=i)) for i in range(3))
    edit_supersedes(store, a.id, (b.id,))
    edit_supersedes(store, b.id, (c.id,))
    edit_supersedes(store, c.id, (a.id,))
    with pytest.raises(StoreError, match="loops"):
        store.chain(c.id)


def test_a_chain_stops_at_a_successor_that_does_not_exist(store: Store, root: Path, now: datetime) -> None:
    kept = store.save(learning(), now - timedelta(days=2))
    successor = store.supersede(kept.id, learning(), now)
    (root / "memories" / "learning" / filename(successor)).unlink()
    assert statuses(store.chain(kept.id)) == [(kept.id, "superseded")]


def test_a_session_s_captured_memories_are_its_extracted_and_summary(store: Store, now: datetime) -> None:
    session = "5f0c1a2e-0000-4000-8000-000000000001"
    lesson = store.save(extracted("Windlass slips", session=session, created=now - timedelta(hours=1)), now)
    summary = store.save(
        Draft("summary", "A session", "What the session did", source={"type": "summary", "session": session}), now
    )
    store.save(extracted("Anchor drags", session="another-session"), now)
    store.save(learning(body=f"Seen in session: {session} earlier."), now)
    assert statuses(store.captured(session)) == [(lesson.id, "current"), (summary.id, "current")]


def test_a_session_s_retired_captures_are_returned_marked(store: Store, now: datetime) -> None:
    session = "5f0c1a2e-0000-4000-8000-000000000001"
    gone = store.save(extracted("Windlass slips", session=session, created=now - timedelta(hours=2)), now)
    kept = store.save(extracted("Anchor drags", session=session, created=now - timedelta(hours=1)), now)
    other = store.save(extracted("Chain jumps", session="another-session"), now)
    store.retire([gone.id, other.id])
    assert statuses(store.captured(session)) == [(gone.id, "retired"), (kept.id, "current")]


def test_captured_reads_retired_memories_given_by_the_caller(
    store: Store, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = store.save(extracted("Windlass slips", session="s-1", created=now - timedelta(hours=2)), now)
    kept = store.save(extracted("Anchor drags", session="s-1", created=now - timedelta(hours=1)), now)
    store.retire([gone.id])
    retired = store.retired_memories()

    def no_scan(_: Store) -> list[Memory]:
        raise AssertionError("retired/ was scanned again")

    monkeypatch.setattr(Store, "retired_memories", no_scan)
    assert statuses(store.captured("s-1", retired=retired)) == [(gone.id, "retired"), (kept.id, "current")]
    assert store.captured_counts(retired=retired) == {"s-1": 2}


def test_captured_counts_cover_every_session_retired_and_superseded_included(store: Store, now: datetime) -> None:
    a = store.save(extracted("Windlass slips", session="s-1", created=now - timedelta(hours=2)), now)
    store.supersede(a.id, extracted("Windlass slips when wet", session="s-1"), now)
    gone = store.save(extracted("Anchor drags", session="s-2"), now)
    store.save(extracted("Chain jumps", session="s-2"), now)
    store.save(learning(), now)
    store.retire([gone.id])
    assert store.captured_counts() == {"s-1": 2, "s-2": 2}


def test_a_superseded_memory_changes_the_version(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    before = store.version()
    assert store.version() == before
    store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    assert store.version() != before


def test_retiring_changes_the_version(store: Store, now: datetime) -> None:
    store.save(learning(), now)
    first, second = (store.save(extracted("Windlass slips"), now) for _ in range(2))
    before = store.version()
    store.retire([first.id])
    after = store.version()
    assert after != before
    assert after.retired_ns > 0
    time.sleep(0.01)
    store.retire([second.id])
    assert store.version().retired_ns > after.retired_ns, "a move into an existing kind directory counts"


def test_the_new_reads_write_no_file_and_take_no_lock(
    store: Store, root: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = "5f0c1a2e-0000-4000-8000-000000000001"
    a = store.save(extracted("Windlass slips", session=session, created=now - timedelta(hours=1)), now)
    b = store.supersede(a.id, extracted("Windlass slips when wet", session=session), now)
    gone = store.save(extracted("Anchor drags", session=session), now)
    store.retire([gone.id])
    store.reconcile()

    def snapshot() -> dict[Path, tuple[int, bytes]]:
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*")
            if p.is_file() and not p.name.startswith("index.sqlite")
        }

    before = snapshot()

    def no_lock(_: Store) -> None:
        raise AssertionError("a read took the store lock")

    monkeypatch.setattr(Store, "_lock", no_lock)
    store.many([a.id, b.id, gone.id])
    store.chain(a.id)
    store.captured(session)
    store.captured_counts()
    store.version()
    store.retired_memory(gone.id)
    store.retired_memories()
    assert snapshot() == before
