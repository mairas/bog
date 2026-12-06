from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from bog.eval import exposure as x
from bog.eval import replay as r
from bog.eval.store_adapter import Adapter
from bog.store.files import Memory
from bog.store.store import Draft, Store
from bog.transcripts import parse_time
from tests.conftest import NOW
from tests.eval.builder import START, T, stamp

KEY = "legacy_id"


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store") as s:
        yield s


def imported(store: Store, title: str, external: str, days_before: int = 3) -> Memory:
    source = {"type": "imported", KEY: external}
    return store.save(Draft("learning", title, created=START - timedelta(days=days_before), source=source), NOW)


def load(work: Path, builder: T, name: str = "s1") -> r.Session:
    return r.load_session(builder.write(work / "sessions" / f"{name}.jsonl"))


def test_a_bog_id_anywhere_in_an_entry_is_in_context_from_there(work: Path) -> None:
    s = T()
    s.prompt("pump?")
    s.tool("mcp__plugin_bog_bog__search", "## Recalled from bog\n- bog:12 learning, 3d: pump gasket", query="pump")
    s.tool("Agent", "Found bog:40.", prompt="pump")
    s.text("done")
    session = load(work, s)
    log = x.build(session)
    search, agent = session.turns[0].steps
    assert search.result_position is not None and agent.result_position is not None
    assert log.in_context(search.result_position) == {12}
    assert log.in_context(search.result_position - 1) == set()
    assert log.in_context(len(session.entries) - 1) == {12, 40}
    assert log.saves_in_context(len(session.entries) - 1) == set()


def test_another_systems_id_in_the_transcript_is_not_bogs(work: Path, store: Store) -> None:
    s = T()
    s.prompt("what was #1412 about? see id 1412")
    s.tool("mcp__notes__search", "#1412 [decision] Use uv", query="uv")
    session = load(work, s)
    target = imported(store, "Use uv", "1412")
    assert x.build(session).exposures == []
    when = r.text_of(session.entries[session.turns[0].steps[0].result_position or 0].get("timestamp"))
    priors = [x.Prior(parse_time(when), "1412")]
    log = x.build(session, priors=priors, adapter=Adapter(store), key=KEY)
    assert [(e.memory_id, e.route) for e in log.exposures] == [(target.id, x.ROUTE_PRIOR)]
    assert log.in_context(len(session.entries) - 1) == {target.id}


def test_a_prior_exposure_takes_effect_at_the_first_entry_at_or_after_its_time(work: Path, store: Store) -> None:
    s = T()
    s.prompt("one")
    s.text("two")
    s.text("three")
    session = load(work, s)
    target = imported(store, "noted", "9")
    between = START + timedelta(seconds=15)  # after the prompt's entry, before the reply's
    log = x.build(session, priors=[x.Prior(between, "9")], adapter=Adapter(store), key=KEY)
    assert [e.position for e in log.exposures] == [1]
    assert log.seen(target.id, 0) is None and log.seen(target.id, 1) is not None


def test_unresolved_prior_exposures_are_kept_with_their_reason(work: Path, store: Store) -> None:
    s = T()
    s.prompt("one")
    session = load(work, s)
    imported(store, "made later", "5", days_before=-1)
    priors = [
        x.Prior(START + timedelta(seconds=5), "404"),
        x.Prior(START, "5"),
        x.Prior(START + timedelta(days=9), "5"),
    ]
    log = x.build(session, priors=priors, adapter=Adapter(store), key=KEY)
    assert log.exposures == []
    assert [u.reason for u in log.unresolved] == [x.REASON_UNKNOWN, x.REASON_NOT_VALID, x.REASON_AFTER]


def test_a_prior_exposure_names_the_version_valid_at_its_time(work: Path, store: Store) -> None:
    first = imported(store, "v1", "77", days_before=5)
    second = store.supersede(
        first.id,
        Draft("learning", "v2", created=START + timedelta(seconds=25), source={"type": "imported", KEY: "77"}),
        NOW,
    )
    s = T()
    s.prompt("one")
    s.text("two")
    s.text("three")
    session = load(work, s)
    priors = [x.Prior(START + timedelta(seconds=10), "77"), x.Prior(START + timedelta(seconds=30), "77")]
    log = x.build(session, priors=priors, adapter=Adapter(store), key=KEY)
    assert [(e.position, e.memory_id) for e in log.exposures] == [(0, first.id), (2, second.id)]


def test_priors_need_the_store_and_the_key(work: Path) -> None:
    s = T()
    s.prompt("one")
    with pytest.raises(ValueError, match="source key"):
        x.build(load(work, s), priors=[x.Prior(START, "1")])


def test_own_saves_are_marked(work: Path) -> None:
    s = T()
    s.prompt("save that")
    s.tool("mcp__plugin_bog_bog__save", "bog:99", kind="learning", title="x")
    s.tool("Bash", "mentions bog:98", command="echo")
    session = load(work, s)
    log = x.build(session)
    end = len(session.entries) - 1
    assert log.saves_in_context(end) == {99}
    assert log.in_context(end) == {98, 99}


def test_a_compaction_drops_what_came_before_but_its_preserved_segment(work: Path, store: Store) -> None:
    s = T()
    s.prompt("one")
    kept = s.user("kept: bog:5")
    s.user("dropped: bog:6")
    imported(store, "prior", "p1")
    prior_at = START + timedelta(seconds=30)
    uuid = r.text_of(kept.get("uuid"))
    boundary = s.compact("Summary naming bog:7", preserved=(uuid, uuid))
    s.prompt("two")
    session = load(work, s)
    log = x.build(session, priors=[x.Prior(prior_at, "p1")], adapter=Adapter(store), key=KEY)
    after = len(session.entries) - 1
    dropped = {e.memory_id for e in log.exposures if e.expires is not None}
    assert 6 in dropped and 5 not in dropped
    prior_ids = {e.memory_id for e in log.exposures if e.route == x.ROUTE_PRIOR}
    assert prior_ids <= dropped, "a prior exposure before the boundary ends with it"
    assert log.in_context(after) == {5, 7}
    assert r.text_of(boundary.get("subtype")) == "compact_boundary"


def test_exposure_at_a_step_counts_a_memory_calls_own_result(work: Path) -> None:
    s = T()
    s.prompt("go")
    s.tool("mcp__plugin_bog_bog__get", "bog:3 in full", id=3)
    s.tool("Bash", "ok", command="ls")
    session = load(work, s)
    log = x.build(session)
    get, bash = session.turns[0].steps
    assert log.step_seen(3, get, r.Hidden()) is not None
    assert log.seen(3, get.position) is None
    assert log.step_seen(3, bash, r.Hidden()) is not None


def write_priors(path: Path, *lines: object) -> Path:
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    return path


def test_the_prior_exposures_file_is_read_by_session(work: Path) -> None:
    path = write_priors(
        work / "priors.jsonl",
        {"session": "s1", "time": stamp(START).replace("Z", "+00:00"), "id": 1412},
        "",
        {"session": "s1", "time": "2026-03-02T09:00:05+00:00", "id": "a-7"},
        {"session": "s2", "time": "2026-03-02T09:00:05Z", "id": "3"},
    )
    found = x.load_priors(path)
    assert [p.external_id for p in found["s1"]] == ["1412", "a-7"]
    assert list(found) == ["s1", "s2"]


@pytest.mark.parametrize(
    ("line", "detail"),
    [
        ("not json", "line 1"),
        ([1], "not a JSON object"),
        ({"time": "2026-03-02T09:00:00Z", "id": 1}, "session"),
        ({"session": "s", "time": "2026-03-02T09:00:00", "id": 1}, "no timezone"),
        ({"session": "s", "time": 5, "id": 1}, "time"),
        ({"session": "s", "time": "2026-03-02T09:00:00Z", "id": True}, "id must be"),
        ({"session": "s", "time": "2026-03-02T09:00:00Z"}, "id must be"),
    ],
)
def test_a_bad_prior_exposures_line_is_refused_by_number(work: Path, line: object, detail: str) -> None:
    path = write_priors(work / "priors.jsonl", line)
    with pytest.raises(ValueError, match=detail):
        x.load_priors(path)
