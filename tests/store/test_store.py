from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog.mask import REDACTED, WITHHELD
from bog.store import store as store_module
from bog.store.files import Memory
from bog.store.store import Changes, Draft, OutOfOrder, Store, StoreError, StoreWarning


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
    key: str = "",
    scope: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    created: datetime | None = None,
) -> Draft:
    return Draft("learning", title, summary, body=body, key=key, scope=scope, tags=tags, created=created)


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
    c = store.save(learning("history", title="C", key="topic"), at(20))
    d = store.save(learning("history", title="D", key="topic"), at(30))
    e = store.restore(a.id, at(40))
    late = store.save(learning("history", title="late", key="topic", created=at(25)), at(50))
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
    a = store.save(learning("alpha", key="k"), now)
    b = store.save(learning("alpha", key="k"), now)
    assert (b.supersedes, b.superseded_by) == ((a.id,), None)
    assert current_ids(store, "alpha") == [b.id]
    assert ids_at(store, "alpha", now) == [b.id]


def test_a_backdated_save_to_a_held_key_is_written_already_superseded(store: Store, now: datetime) -> None:
    holder = store.save(learning("alpha", key="topic/x"), now)
    backdated = store.save(learning("alpha", key="topic/x", created=now - timedelta(days=1)), now)
    assert (backdated.superseded_by, backdated.invalidated_at) == (holder.id, holder.created)
    assert current_ids(store, "alpha") == [holder.id]


def test_a_key_is_unique_per_repo_scope(store: Store, now: datetime) -> None:
    def checkpoint(repo: str, minute: int) -> Memory:
        draft = Draft(kind="checkpoint", title="Release", key="wip/release", status="open", scope=(repo,))
        return store.save(draft, now + timedelta(minutes=minute))

    x1, y1 = checkpoint("repo:a/x", 0), checkpoint("repo:a/y", 1)
    assert {m.id for m in store.memories(kind="checkpoint")} == {x1.id, y1.id}
    x2 = checkpoint("repo:a/x", 2)
    assert x2.supersedes == (x1.id,)
    assert {m.id for m in store.memories(kind="checkpoint")} == {x2.id, y1.id}


def test_a_key_is_unique_per_dir_scope(store: Store, now: datetime) -> None:
    def checkpoint(scope: str, minute: int) -> Memory:
        draft = Draft(kind="checkpoint", title="Release", key="wip/release", status="open", scope=(scope,))
        return store.save(draft, now + timedelta(minutes=minute))

    x1, y1 = checkpoint("dir:~/w/x", 0), checkpoint("dir:~/w/y", 1)
    repo, unscoped = checkpoint("repo:x", 2), store.save(learning(key="wip/release"), now + timedelta(minutes=3))
    assert (y1.supersedes, repo.supersedes, unscoped.supersedes) == ((), (), ())
    x2 = checkpoint("dir:~/w/x", 4)
    assert x2.supersedes == (x1.id,)
    assert {m.id for m in store.memories(kind="checkpoint")} == {x2.id, y1.id, repo.id}


def test_a_decomposed_dir_scope_shares_the_composed_ones_key_space(store: Store, now: datetime) -> None:
    first = store.save(learning(key="k", scope=("dir:~/w/sääntö",)), now)
    second = store.save(learning(key="k", scope=("dir:~/w/sa\u0308a\u0308nto\u0308",)), now + timedelta(minutes=1))
    assert second.supersedes == (first.id,)


@pytest.mark.parametrize(
    "first, second", [("dir:~/Proj", "dir:~/PROJ"), ("repo:Example-Org/Widget", "repo:example-org/widget")]
)
def test_key_spaces_match_in_any_letter_case(store: Store, now: datetime, first: str, second: str) -> None:
    a = store.save(learning(key="k", scope=(first,)), now)
    b = store.save(learning(key="k", scope=(second,)), now + timedelta(minutes=1))
    assert b.supersedes == (a.id,)
    assert b.scope == (second,)


def test_memories_without_a_repo_scope_share_one_key_space(store: Store, now: datetime) -> None:
    first = store.save(learning(key="k", scope=("lang:python",)), now)
    second = store.save(learning(key="k", scope=("everywhere",)), now + timedelta(minutes=1))
    assert second.supersedes == (first.id,)


def test_a_keyed_memory_with_a_repo_and_a_dir_scope_belongs_to_both_key_spaces(store: Store, now: datetime) -> None:
    both = store.save(learning(key="k", scope=("repo:a/x", "dir:~/w/x")), now)
    by_repo = store.save(learning(key="k", scope=("repo:a/x",)), now + timedelta(minutes=1))
    assert by_repo.supersedes == (both.id,)
    again = store.save(learning(key="k", scope=("repo:a/x", "dir:~/w/x")), now + timedelta(minutes=2))
    by_dir = store.save(learning(key="k", scope=("dir:~/W/X",)), now + timedelta(minutes=3))
    assert by_dir.supersedes == (again.id,)


def test_a_save_supersedes_the_keys_holder_in_each_of_its_key_spaces(store: Store, now: datetime) -> None:
    def checkpoint(minute: int, *scope: str) -> Memory:
        draft = Draft(kind="checkpoint", title="Release", key="wip/release", status="open", scope=scope)
        return store.save(draft, now + timedelta(minutes=minute))

    before_remote = checkpoint(0, "dir:~/w/widget")
    by_remote = checkpoint(1, "repo:a/widget", "lang:python")
    elsewhere = checkpoint(2, "dir:~/w/other")
    after_remote = checkpoint(3, "repo:a/widget", "dir:~/w/widget")
    assert after_remote.supersedes == (before_remote.id, by_remote.id)
    assert reread(store, before_remote).superseded_by == after_remote.id
    assert reread(store, by_remote).superseded_by == after_remote.id
    assert {m.id for m in store.memories(kind="checkpoint")} == {after_remote.id, elsewhere.id}


def test_a_tie_with_holders_in_two_key_spaces_goes_to_the_new_write(store: Store, now: datetime) -> None:
    in_dir = store.save(learning(key="k", scope=("dir:~/w/x",)), now)
    in_repo = store.save(learning(key="k", scope=("repo:a/x",)), now)
    both = store.save(learning(key="k", scope=("repo:a/x", "dir:~/w/x")), now)
    assert (both.supersedes, both.superseded_by) == ((in_dir.id, in_repo.id), None)


def test_a_save_between_two_holders_supersedes_the_older_and_is_superseded_by_the_newer(
    store: Store, now: datetime
) -> None:
    older = store.save(learning("alpha", key="k", scope=("dir:~/w/x",)), now)
    newer = store.save(learning("alpha", key="k", scope=("repo:a/x",)), now + timedelta(hours=2))
    between = store.save(
        learning("alpha", key="k", scope=("repo:a/x", "dir:~/w/x"), created=now + timedelta(hours=1)),
        now + timedelta(hours=3),
    )
    assert (between.supersedes, between.superseded_by, between.invalidated_at) == ((older.id,), newer.id, newer.created)
    assert current_ids(store, "alpha") == [newer.id]
    assert ids_at(store, "alpha", now + timedelta(minutes=90)) == [between.id]


def test_a_save_backdated_before_holders_in_both_key_spaces_ends_at_the_earliest(store: Store, now: datetime) -> None:
    in_dir = store.save(learning("alpha", key="k", scope=("dir:~/w/x",)), now + timedelta(hours=1))
    in_repo = store.save(learning("alpha", key="k", scope=("repo:a/x",)), now + timedelta(hours=2))
    backdated = store.save(
        learning("alpha", key="k", scope=("repo:a/x", "dir:~/w/x"), created=now), now + timedelta(hours=3)
    )
    assert (backdated.superseded_by, backdated.invalidated_at) == (in_repo.id, in_dir.created)
    assert ids_at(store, "alpha", now + timedelta(minutes=30)) == [backdated.id]
    assert ids_at(store, "alpha", now + timedelta(minutes=90)) == [in_dir.id]
    assert current_ids(store, "alpha") == [in_dir.id, in_repo.id]


def test_supersede_with_a_key_held_in_another_of_its_key_spaces_is_refused(store: Store, now: datetime) -> None:
    a = store.save(learning(key="k", scope=("repo:a/x",)), now)
    b = store.save(learning(key="k", scope=("dir:~/w/x",)), now)
    with pytest.raises(StoreError, match=f"key k is held by bog:{b.id}"):
        store.supersede(a.id, learning(key="k", scope=("repo:a/x", "dir:~/w/x")), now + timedelta(hours=1))
    with pytest.raises(StoreError, match=f"key k is held by bog:{b.id}"):
        store.revise(a.id, Changes(scope=("repo:a/x", "dir:~/w/x")), now + timedelta(hours=1))


def test_revise_keeps_both_key_spaces_of_its_head(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha", key="k", scope=("repo:a/x", "dir:~/w/x")), now)
    b = store.revise(a.id, Changes(summary="alpha revised"), now + timedelta(hours=1))
    assert (b.supersedes, b.scope) == ((a.id,), ("repo:a/x", "dir:~/w/x"))
    later = store.save(learning("alpha", key="k", scope=("dir:~/w/x",)), now + timedelta(hours=2))
    assert later.supersedes == (b.id,)


def test_supersede_with_a_key_held_in_another_chain_is_refused(store: Store, now: datetime) -> None:
    a = store.save(learning(), now)
    store.save(learning(key="k"), now)
    with pytest.raises(StoreError, match="key k is held by bog:2"):
        store.supersede(a.id, learning(key="k"), now + timedelta(hours=1))


def test_supersede_keeping_the_key_of_its_own_chain(store: Store, now: datetime) -> None:
    a = store.save(learning(key="k"), now)
    b = store.supersede(a.id, learning(key="k"), now + timedelta(hours=1))
    assert b.supersedes == (a.id,)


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
    "checkpoint without wip key": Draft(kind="checkpoint", title="t", key="release", status="open"),
    "checkpoint without status": Draft(kind="checkpoint", title="t", key="wip/release"),
    "checkpoint bad status": Draft(kind="checkpoint", title="t", key="wip/release", status="closed"),
    "status on a learning": Draft(kind="learning", title="t", status="open"),
    "keyed with two repos": Draft(kind="note", title="t", key="k", scope=("repo:a/x", "repo:a/y")),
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
    "keyed with two dirs": Draft(kind="note", title="t", key="k", scope=("dir:~/w/x", "dir:~/w/y")),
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
    draft = Draft(kind="checkpoint", title="Release", key="wip/release", status="open", scope=("repo:a/x",))
    opened = store.save(draft, now)
    done = store.save(replace(draft, status="done"), now + timedelta(minutes=1))
    assert (done.status, done.supersedes) == ("done", (opened.id,))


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
    a = store.save(learning("alpha", key="k"), now)

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Store, "_mark_superseded", fail)
    with pytest.warns(StoreWarning, match=f"bog:{a.id + 1} is saved, but bog:{a.id} is not marked .*disk full"):
        b = store.save(learning("alpha", key="k"), now + timedelta(hours=1))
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
    c = store.save(learning("alpha", key="k"), now + timedelta(hours=2))
    assert c.supersedes == (b.id,)
    d = store.supersede(a.id, learning("alpha", key="k"), now + timedelta(hours=3))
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
    a = store.save(learning("alpha", key="k"), now)
    [head] = (root / "memories" / "learning").iterdir()
    update = store.index.update

    def break_head_then_update(path: Path) -> None:
        if path != head:
            break_head(head, monkeypatch)
        update(path)

    monkeypatch.setattr(store.index, "update", break_head_then_update)
    with pytest.warns(StoreWarning, match=reason):
        b = store.save(learning("alpha", key="k"), now + timedelta(hours=1))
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
    a = store.save(learning("alpha", key="topic/x"), now)
    gone = store.invalidate(a.id, now + timedelta(hours=1), now + timedelta(hours=2))
    assert gone is not None and (gone.invalidated_at, gone.superseded_by) == (now + timedelta(hours=1), None)
    assert reread(store, a) == gone
    assert current_ids(store, "alpha") == []
    assert ids_at(store, "alpha", now + timedelta(minutes=59)) == [a.id]
    assert ids_at(store, "alpha", now + timedelta(hours=1)) == []
    b = store.save(learning("alpha", key="topic/x"), now + timedelta(hours=3))
    assert b.supersedes == (), "an invalidated memory no longer holds its key"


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


def test_an_in_order_write_behind_the_head_is_refused_and_writes_nothing(
    store: Store, root: Path, now: datetime
) -> None:
    holder = store.save(learning("alpha", key="topic/x"), now)
    with pytest.raises(OutOfOrder, match=f"bog:{holder.id}") as refused:
        store.save(learning("alpha", key="topic/x", created=now - timedelta(days=1)), now, in_order=True)
    assert refused.value.head == holder
    a = store.save(learning("beta"), now)
    with pytest.raises(OutOfOrder):
        store.supersede(a.id, learning("beta", created=now - timedelta(seconds=1)), now, in_order=True)
    assert len(list((root / "memories").rglob("*.md"))) == 2
    tie = store.save(learning("alpha", key="topic/x", created=now), now, in_order=True)
    assert tie.supersedes == (holder.id,)


def test_an_in_order_write_behind_a_holder_in_either_key_space_is_refused(
    store: Store, root: Path, now: datetime
) -> None:
    in_dir = store.save(learning("alpha", key="k", scope=("dir:~/w/x",)), now + timedelta(hours=1))
    in_repo = store.save(learning("alpha", key="k", scope=("repo:a/x",)), now - timedelta(hours=1))
    both = ("repo:a/x", "dir:~/w/x")
    with pytest.raises(OutOfOrder, match=f"bog:{in_dir.id}") as refused:
        store.save(learning("alpha", key="k", scope=both, created=now), now + timedelta(hours=2), in_order=True)
    assert refused.value.head == in_dir
    assert len(list((root / "memories").rglob("*.md"))) == 2
    later = store.save(
        learning("alpha", key="k", scope=both, created=now + timedelta(hours=1)),
        now + timedelta(hours=2),
        in_order=True,
    )
    assert later.supersedes == (in_dir.id, in_repo.id)


def test_reserve_keeps_ids_below_a_floor_unused(store: Store, now: datetime) -> None:
    store.save(learning(), now)
    store.reserve(1000)
    assert store.save(learning(), now).id == 1000
    store.reserve(10)
    assert store.save(learning(), now).id == 1001, "the counter never falls"


def test_history_lists_every_memory_current_or_not(store: Store, now: datetime) -> None:
    a = store.save(learning("alpha"), now)
    b = store.supersede(a.id, learning("alpha"), now + timedelta(hours=1))
    c = store.save(learning("gamma"), now)
    store.invalidate(c.id, now, now)
    assert sorted(m.id for m in store.history()) == [a.id, b.id, c.id]
