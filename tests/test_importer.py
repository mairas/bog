from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from bog.cli import main
from bog.importer import ImportFileError, Result, import_file
from bog.mask import REDACTED, WITHHELD
from bog.store.files import Memory, parse
from bog.store.store import Draft, Store, StoreError

BASE = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
# Joined from parts, so that secret scanning does not take it for a leaked token.
TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6"
WIDGET = "repo:example-org/widget"
GADGET = "repo:example-org/gadget"

Record = dict[str, object]


def at(minutes: int) -> datetime:
    return BASE + timedelta(minutes=minutes)


def stamp(minutes: int) -> str:
    return at(minutes).isoformat()


def record(name: str, body: str, minute: int, **fields: object) -> Record:
    """A record whose source names it, so a test can find its memory."""
    r: Record = {
        "kind": "learning",
        "title": name,
        "body": body,
        "scope": [WIDGET],
        "created": stamp(minute),
        "source": {"name": name, "body": body},
        "ref": f"{name}:{body}",
    }
    r.update(fields)
    return r


def write(path: Path, records: Sequence[Record | str]) -> Path:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "bog") as s:
        yield s


def run(
    store: Store,
    work: Path,
    records: Sequence[Record | str],
    now: datetime,
    *,
    id_floor: int | None = None,
    dry_run: bool = False,
) -> Result:
    return import_file(store, write(work / "import.jsonl", records), now, id_floor=id_floor, dry_run=dry_run)


def files(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted((root / "memories").rglob("*.md"))}


def imported(store: Store) -> dict[tuple[str, str], Memory]:
    memories = [parse(p.read_text()) for p in (store.root / "memories").rglob("*.md")]
    assert all(m.layer == "imported" for m in memories)
    return {(str(m.source["name"]), str(m.source["body"])): m for m in memories}


def test_a_record_that_supersedes_another_extends_its_chain(store: Store, work: Path, now: datetime) -> None:
    result = run(
        store,
        work,
        [
            record("Port", "Scrape on port 9100.", 0, tags=["exporter"], source={"name": "Port", "body": "1"}),
            record(
                "Port",
                "Scrape on port 9101.\n\nMoved in the spring.",
                60,
                source={"name": "Port", "body": "2"},
                supersedes="Port:Scrape on port 9100.",
            ),
        ],
        now,
    )
    assert (result.written, result.invalidated) == (2, 0)
    first, second = imported(store)[("Port", "1")], imported(store)[("Port", "2")]
    assert (first.created, first.invalidated_at, first.superseded_by) == (at(0), at(60), second.id)
    assert (second.created, second.supersedes, second.invalidated_at) == (at(60), (first.id,), None)
    assert (second.scope, second.kind, first.tags, second.tags) == ((WIDGET,), "learning", ("exporter",), ())
    assert second.summary == "Scrape on port 9101.", "the first line of the body"
    assert second.source == {"type": "imported", "name": "Port", "body": "2"}
    assert [m.id for m in store.memories()] == [second.id]


def test_records_that_supersede_nothing_stay_current_side_by_side(store: Store, work: Path, now: datetime) -> None:
    run(
        store,
        work,
        [
            record("Release", "On Fridays.", 0, kind="decision"),
            record("Release", "On Mondays.", 5, kind="decision", scope=[GADGET]),
        ],
        now,
    )
    current = sorted((m.body, m.scope) for m in store.memories())
    assert current == [("On Fridays.", (WIDGET,)), ("On Mondays.", (GADGET,))]


def test_an_ended_record_is_invalidated_at_its_end(store: Store, work: Path, now: datetime) -> None:
    result = run(
        store,
        work,
        [
            record("Router", "The uplink is on port four.", 0),
            record(
                "Router",
                "The uplink is on port five.",
                30,
                ended=stamp(90),
                supersedes="Router:The uplink is on port four.",
            ),
        ],
        now,
    )
    assert (result.written, result.invalidated) == (2, 1)
    assert store.search("uplink") == []
    assert [h.memory.body for h in store.search("uplink", at=at(89))] == ["The uplink is on port five."]
    assert [h.memory.body for h in store.search("uplink", at=at(29))] == ["The uplink is on port four."]
    assert store.search("uplink", at=at(90)) == []


def test_a_record_ended_when_it_is_created_is_never_current(store: Store, work: Path, now: datetime) -> None:
    run(
        store,
        work,
        [
            record("Old port", "Scrape on port 9100.", 0, kind="note"),
            record(
                "Old port", "Withdrawn.", 30, kind="note", ended=stamp(30), supersedes="Old port:Scrape on port 9100."
            ),
        ],
        now,
    )
    head = imported(store)[("Old port", "Withdrawn.")]
    assert (head.created, head.invalidated_at, head.superseded_by) == (at(30), at(30), None)
    assert store.memories() == []
    assert [h.memory.body for h in store.search("port", at=at(10))] == ["Scrape on port 9100."]
    assert store.search("withdrawn", at=at(30)) == []


def test_a_checkpoint_keeps_its_status_and_a_summary_its_kind(store: Store, work: Path, now: datetime) -> None:
    run(
        store,
        work,
        [
            record("Release", "Steps left: tag.", 0, kind="checkpoint", status="done"),
            record("Session", "## Goal\n\n**Widget** tests.", 1, kind="summary", scope=["everywhere"]),
        ],
        now,
    )
    found = {m.kind: m for m in store.memories()}
    assert found["checkpoint"].status == "done"
    assert (found["summary"].scope, found["summary"].summary) == (("everywhere",), "Goal")


def test_a_long_first_line_is_cut_into_the_summary(store: Store, work: Path, now: datetime) -> None:
    run(store, work, [record("Long", "word " * 100, 0)], now)
    [memory] = store.memories()
    assert len(memory.summary) == 300 and memory.summary.endswith("…")


def test_a_token_across_the_summary_s_cut_is_masked_before_the_cut(store: Store, work: Path, now: datetime) -> None:
    run(store, work, [record("Long", "x " * 140 + TOKEN, 0)], now)
    [memory] = store.memories()
    assert TOKEN[:12] not in memory.summary and REDACTED in memory.summary


Event = tuple[str, str, int]  # s saves a new chain, r revises the named chain, e ends it; name, minute

SCENARIOS: dict[str, tuple[Event, ...]] = {
    "a later save ended, then the first revised": (("s", "A", 0), ("s", "T", 5), ("e", "T", 20), ("r", "A", 30)),
    "the last of three ended first": (("s", "A", 0), ("s", "B", 5), ("s", "C", 10), ("e", "C", 20), ("e", "B", 30)),
    "the first ended, then a new save": (("s", "A", 0), ("s", "B", 5), ("e", "A", 20), ("s", "C", 30)),
    "an end and a write at one time": (("s", "A", 0), ("s", "B", 10), ("r", "B", 20), ("e", "A", 20), ("s", "C", 20)),
    "revisions at one time": (("s", "A", 0), ("r", "A", 0), ("r", "A", 15), ("r", "A", 15), ("e", "A", 40)),
    "interleaved chains": (
        ("s", "A", 0),
        ("s", "B", 10),
        ("r", "A", 30),
        ("r", "B", 45),
        ("s", "C", 50),
        ("r", "A", 60),
        ("e", "B", 80),
    ),
}


def scenario_records(events: Sequence[Event]) -> list[Record]:
    """Each chain's records grouped together in the file, as a converter writes them."""
    chains: dict[str, list[Record]] = {}
    for action, name, minute in events:
        chain = chains.setdefault(name, [])
        if action == "e":
            chain[-1]["ended"] = stamp(minute)
            continue
        r = record(name, f"{name}{len(chain) + 1}", minute)
        if chain:
            r["supersedes"] = chain[-1]["ref"]
        chain.append(r)
    return [r for chain in chains.values() for r in chain]


def expected_at(records: Sequence[Record], t: datetime) -> set[tuple[str, str]]:
    """Valid time as the records state it: from created until the successor's created or the end."""
    successors = {str(r["supersedes"]): r for r in records if "supersedes" in r}
    valid: set[tuple[str, str]] = set()
    for r in records:
        ends = [datetime.fromisoformat(str(r["ended"]))] if "ended" in r else []
        if (successor := successors.get(str(r["ref"]))) is not None:
            ends.append(datetime.fromisoformat(str(successor["created"])))
        if datetime.fromisoformat(str(r["created"])) <= t and all(t < end for end in ends):
            valid.add((str(r["title"]), str(r["body"])))
    return valid


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_as_of_matches_the_records_at_every_boundary(store: Store, work: Path, now: datetime, scenario: str) -> None:
    records = scenario_records(SCENARIOS[scenario])
    dry = run(store, work, records, now, dry_run=True)
    result = run(store, work, records, now)
    assert (dry.written, dry.invalidated) == (result.written, result.invalidated)
    for minute in [*sorted({m + d for _, _, m in SCENARIOS[scenario] for d in (-1, 0, 1)}), 200]:
        current = {(m.title, m.body) for m in store.memories(at=at(minute))}
        assert current == expected_at(records, at(minute)), f"minute {minute}"


def test_every_field_is_masked(store: Store, work: Path, now: datetime) -> None:
    run(
        store,
        work,
        [
            record(
                f"Token {TOKEN}",
                f"Use {TOKEN} for the deploy.",
                0,
                tags=[f"t-{TOKEN}"],
                source={"name": "Deploy", "body": "1", "key": f"learning/{TOKEN}", "keys": [TOKEN, "plain"]},
            )
        ],
        now,
    )
    [memory] = store.memories()
    assert REDACTED in memory.body and REDACTED in memory.title and REDACTED in memory.summary
    assert memory.source["key"] == f"learning/{REDACTED}"
    assert memory.source["keys"] == (REDACTED, "plain")
    assert all(TOKEN not in text for text in files(work / "bog").values())


def test_never_store_text_is_withheld(work: Path, now: datetime) -> None:
    with Store(work / "bog", (re.compile("(?i)acme"),)) as store:
        source = {"name": "Alerts", "key": "acme-alerts"}
        run(store, work, [record("Alerts", "Acme alerts rise.", 0, source=source)], now)
        [memory] = store.memories()
        assert (memory.body, memory.source["key"]) == (f"{WITHHELD} alerts rise.", f"{WITHHELD}-alerts")


def test_a_dir_scope_holding_never_store_text_is_refused_before_anything_is_written(work: Path, now: datetime) -> None:
    with Store(work / "bog", (re.compile("(?i)client-a"),)) as store:
        records = [record("Port", "9100", 0), record("Pinout", "GPIO 4.", 1, scope=["dir:~/w/Client-A/board"])]
        for dry_run in (True, False):
            with pytest.raises(ImportFileError, match=re.escape("line 2: scope 'dir:~/w/[withheld]/board' holds")):
                run(store, work, records, now, dry_run=dry_run)
        assert files(work / "bog") == {}


def test_the_id_floor_sets_the_first_id(store: Store, work: Path, now: datetime) -> None:
    run(store, work, [record("Port", "9100", 0), record("Backup", "Nightly.", 5)], now, id_floor=10000)
    assert sorted(m.id for m in imported(store).values()) == [10000, 10001]


def test_a_dry_run_counts_what_the_real_run_writes_and_writes_nothing(store: Store, work: Path, now: datetime) -> None:
    records = [
        record("Port", "9100", 0),
        record("Port", "9101", 5, supersedes="Port:9100", ended=stamp(9)),
        record("Release", "On Fridays.", 1, kind="decision", scope=[GADGET, "lang:python"]),
        record("Terse", "Lead with the answer.", 2, kind="preference", scope=["everywhere"]),
        record("Loose", "No scope.", 3, kind="note", scope=[]),
    ]

    def counts(r: Result) -> tuple[object, ...]:
        return (r.written, r.invalidated, r.by_kind, r.by_scope)

    dry = run(store, work, records, now, id_floor=1000, dry_run=True)
    assert files(work / "bog") == {}
    assert not (work / "bog" / "state" / "counter").exists()
    assert counts(dry) == counts(run(store, work, records, now, id_floor=1000))
    assert (dry.written, dry.invalidated) == (5, 1)
    assert dry.by_kind == {"learning": 2, "decision": 1, "preference": 1, "note": 1}
    assert dry.by_scope == {WIDGET: 2, GADGET: 1, "lang:python": 1, "everywhere": 1}


def test_a_store_holding_any_memory_is_refused_before_anything_is_written(
    store: Store, work: Path, now: datetime
) -> None:
    store.save(Draft("learning", "Saved in bog"), now)
    before = files(work / "bog")
    for dry_run in (True, False):
        with pytest.raises(StoreError, match="the store is not empty: the import runs once"):
            run(store, work, [record("Port", "9100", 0)], now, id_floor=1000, dry_run=dry_run)
    assert files(work / "bog") == before
    assert (work / "bog" / "state" / "counter").read_text() == "2\n"


def test_a_store_holding_an_unreadable_memory_file_is_refused(store: Store, work: Path, now: datetime) -> None:
    broken = work / "bog" / "memories" / "learning" / "broken.md"
    broken.parent.mkdir(parents=True)
    broken.write_text("not a memory\n")
    assert store.status().errors and store.status().memories == 0
    for dry_run in (True, False):
        with pytest.raises(StoreError, match="the store is not empty"):
            run(store, work, [record("Port", "9100", 0)], now, dry_run=dry_run)
    assert files(work / "bog") == {"memories/learning/broken.md": "not a memory\n"}


def test_an_interrupted_import_rerun_into_an_emptied_store_matches_an_uninterrupted_one(
    work: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        record("Port", "v1", 0),
        record("Port", "v2", 20, supersedes="Port:v1"),
        record("Router", "Old uplink.", 5, ended=stamp(60)),
        record("Release", "On Fridays.", 10, kind="decision", scope=[GADGET]),
    ]

    def state(store: Store) -> tuple[set[tuple[str, str, datetime, datetime | None]], set[tuple[str, str]]]:
        every = {(name, body, m.created, m.invalidated_at) for (name, body), m in imported(store).items()}
        current = {(str(m.source["name"]), str(m.source["body"])) for m in store.memories()}
        return every, current

    with Store(work / "clean") as clean:
        run(clean, work, records, now, id_floor=100)
        expected = state(clean)

    real_save = Store.save
    saves = 0

    def interrupt_the_second(self: Store, draft: Draft, now: datetime) -> Memory:
        nonlocal saves
        saves += 1
        if saves == 2:
            raise KeyboardInterrupt
        return real_save(self, draft, now)

    with Store(work / "resumed") as resumed:
        monkeypatch.setattr(Store, "save", interrupt_the_second)
        with pytest.raises(KeyboardInterrupt):
            run(resumed, work, records, now, id_floor=100)
        monkeypatch.setattr(Store, "save", real_save)
        assert len(imported(resumed)) == 1, "interrupted after its first save"
        with pytest.raises(StoreError, match="not empty"):
            run(resumed, work, records, now, id_floor=100)
        for path in (work / "resumed" / "memories").rglob("*.md"):
            path.unlink()
        run(resumed, work, records, now, id_floor=100)
        assert state(resumed) == expected


def test_blank_lines_are_skipped_and_lines_are_counted_as_in_the_file(store: Store, work: Path, now: datetime) -> None:
    with pytest.raises(ImportFileError, match=r"^line 3: "):
        run(store, work, [record("Port", "9100", 0), "", "[]"], now)
    assert run(store, work, ["", record("Port", "9100", 0), "  "], now).written == 1


GOOD = record("Port", "9100", 0)
LATER = stamp(10)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{", "line 2: not JSON: "),
        ("[1]", "line 2: not a JSON object"),
        (json.dumps({**GOOD, "kind": None}), "line 2: kind must be a string"),
        (json.dumps({k: v for k, v in GOOD.items() if k != "title"}), "line 2: no title"),
        (json.dumps({k: v for k, v in GOOD.items() if k != "created"}), "line 2: no created"),
        (json.dumps({**GOOD, "colour": "red"}), "line 2: unknown field 'colour'"),
        (json.dumps({**GOOD, "created": "2026-01-05T10:00:00"}), "line 2: created must be an ISO 8601 time with a"),
        (json.dumps({**GOOD, "created": "yesterday"}), "line 2: created must be an ISO 8601 time with a"),
        (json.dumps({**GOOD, "created": "0001-01-01T00:00:00+01:00"}), "line 2: created must be an ISO 8601 time"),
        (json.dumps({**GOOD, "scope": WIDGET}), "line 2: scope must be a list of strings"),
        (json.dumps({**GOOD, "tags": ["a", 1]}), "line 2: tags must be a list of strings"),
        (json.dumps({**GOOD, "source": []}), "line 2: source must be an object"),
        (json.dumps({**GOOD, "source": {"n": 1}}), "line 2: source 'n' must be a string or a list of strings"),
        (json.dumps({**GOOD, "source": {"type": "explicit"}}), "line 2: source.type is set by the import"),
        (json.dumps({**GOOD, "ref": ""}), "line 2: ref must be a non-empty string"),
        (json.dumps({**GOOD, "created": LATER}), "line 2: ref 'Port:9100' is already on line 1"),
        (json.dumps({**GOOD, "ref": "b", "supersedes": "x"}), "line 2: supersedes 'x', which no earlier line has"),
        (json.dumps({**GOOD, "ref": "b", "supersedes": "b"}), "line 2: supersedes 'b', which no earlier line has"),
        (json.dumps({**GOOD, "kind": "rumour", "ref": "b"}), "line 2: kind must be one of"),
        (json.dumps({**GOOD, "title": " ", "ref": "b"}), "line 2: a memory needs a title"),
        (json.dumps({**GOOD, "kind": "checkpoint", "ref": "b"}), "line 2: a checkpoint's status is open or done"),
        (json.dumps({**GOOD, "status": "open", "ref": "b"}), "line 2: only a checkpoint has a status"),
        (json.dumps({**GOOD, "scope": ["example-org/x"], "ref": "b"}), "line 2: scope 'example-org/x' is not"),
        (json.dumps({**GOOD, "ref": "b", "created": "2027-01-01T00:00:00Z"}), "line 2: created is later than now"),
        (json.dumps({**GOOD, "ref": "b", "ended": "2025-12-31T00:00:00Z"}), "line 2: ended is earlier than created"),
        (json.dumps({**GOOD, "ref": "b", "ended": "2027-01-01T00:00:00Z"}), "line 2: ended is later than now"),
    ],
)
def test_a_malformed_line_is_refused_naming_it_before_anything_is_written(
    store: Store, work: Path, now: datetime, line: str, message: str
) -> None:
    for dry_run in (True, False):
        with pytest.raises(ImportFileError, match="^" + re.escape(message)):
            run(store, work, [GOOD, line], now, id_floor=1000, dry_run=dry_run)
    assert files(work / "bog") == {}
    assert not (work / "bog" / "state" / "counter").exists()


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [GOOD, record("Port", "a", 5, supersedes="Port:9100"), record("Port", "b", 6, supersedes="Port:9100")],
            "line 3: supersedes 'Port:9100', which line 2 already supersedes",
        ),
        (
            [record("Port", "9100", 0, ended=stamp(5)), record("Port", "a", 6, supersedes="Port:9100")],
            "line 2: supersedes 'Port:9100', which has an end time",
        ),
        (
            [record("Port", "9100", 10), record("Port", "a", 5, supersedes="Port:9100")],
            "line 2: created is earlier than that of 'Port:9100', which it supersedes",
        ),
    ],
)
def test_a_chain_that_would_not_come_out_as_written_is_refused(
    store: Store, work: Path, now: datetime, records: list[Record], message: str
) -> None:
    with pytest.raises(ImportFileError, match="^" + re.escape(message) + "$"):
        run(store, work, records, now)
    assert files(work / "bog") == {}


ACME = re.compile("(?i)acme")


def test_a_source_key_the_scrub_would_change_is_refused_without_printing_it(work: Path, now: datetime) -> None:
    with Store(work / "bog", (ACME,)) as store:
        for key in (f"key-{TOKEN}", "acme-key"):
            records = [GOOD, record("Port", "a", 5, source={"name": "Port", key: "x"})]
            for dry_run in (True, False):
                with pytest.raises(ImportFileError, match=r"^line 2: a source key ") as raised:
                    run(store, work, records, now, dry_run=dry_run)
                assert key not in str(raised.value)
        assert files(work / "bog") == {}


def test_a_source_entry_the_scrub_would_mask_as_a_pair_is_refused_without_printing_it(
    store: Store, work: Path, now: datetime
) -> None:
    for item in ("hunter22x", ["hunter22x"]):
        records = [GOOD, record("Port", "a", 5, source={"name": "Port", "password": item})]
        for dry_run in (True, False):
            with pytest.raises(ImportFileError, match=r"^line 2: a source entry ") as raised:
                run(store, work, records, now, dry_run=dry_run)
            assert "hunter22x" not in str(raised.value)
    assert files(work / "bog") == {}


def test_lines_end_only_at_a_newline(store: Store, work: Path, now: datetime) -> None:
    body = "one\u2028two\u2029three\x85four\x0cfive"
    line = json.dumps(record("Port", body, 0), ensure_ascii=False)
    with pytest.raises(ImportFileError, match=r"^line 3: not a JSON object"):
        run(store, work, [line, "", "[]"], now)
    spaced = json.dumps(record("Pinout", "GPIO 4.", 1)).replace(", ", ",\r", 1)
    path = work / "crlf.jsonl"
    path.write_bytes(f"{line}\r\n\r\n{spaced}\r\n".encode())
    assert import_file(store, path, now).written == 2
    assert sorted(m.body for m in store.memories()) == ["GPIO 4.", body]


@pytest.mark.parametrize(
    "fields",
    [
        {"title": "\ud800"},
        {"body": "a\udc80b"},
        {"scope": [WIDGET, "\ud800"]},
        {"tags": ["\udfff"]},
        {"source": {"name": "Port", "keys": ["a", "\ud800"]}},
        {"source": {"name": "Port", "\ud800": "x"}},
        {"\ud800": "x"},
    ],
)
def test_a_line_with_text_that_is_not_utf_8_is_refused_before_anything_is_written(
    store: Store, work: Path, now: datetime, fields: Record
) -> None:
    line = json.dumps({**record("Port", "a", 5), **fields})
    for dry_run in (True, False):
        with pytest.raises(ImportFileError, match=r"^line 2: holds a string that is not valid UTF-8"):
            run(store, work, [GOOD, line], now, id_floor=1000, dry_run=dry_run)
    assert files(work / "bog") == {}
    assert not (work / "bog" / "state" / "counter").exists()


SECRET = f"acme\n{TOKEN}"


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([GOOD, {**GOOD, SECRET: "x"}], "line 2: unknown field "),
        ([record("Port", "a", 0, ref=SECRET), record("Port", "b", 5, ref=SECRET)], "line 2: ref "),
        ([GOOD, record("Port", "a", 5, supersedes=SECRET)], "line 2: supersedes "),
        (
            [record("Port", "a", 0, ref=SECRET, ended=stamp(1)), record("Port", "b", 5, supersedes=SECRET)],
            "line 2: supersedes ",
        ),
        ([GOOD, record("Port", "a", 5, kind=SECRET)], "line 2: kind must be one of"),
        ([GOOD, record("Port", "a", 5, kind="checkpoint", status=SECRET)], "line 2: a checkpoint's status is"),
        ([GOOD, record("Port", "a", 5, scope=[f"repo:{SECRET}"])], "line 2: scope "),
        ([GOOD, record("Port", "a", 5, source={"name": "Port", "a\nb": 1})], "line 2: source "),
    ],
)
def test_a_refusal_prints_file_text_only_through_the_scrub_on_one_line(
    work: Path, now: datetime, records: list[Record], message: str
) -> None:
    refused = pytest.raises(ImportFileError, match="^" + re.escape(message))
    with Store(work / "bog", (ACME,)) as store, refused as raised:
        run(store, work, records, now)
    text = str(raised.value)
    assert "\n" not in text and "acme" not in text.lower() and TOKEN not in text


def test_a_missing_or_undecodable_file_is_refused(store: Store, work: Path, now: datetime) -> None:
    with pytest.raises(ImportFileError, match="cannot read"):
        import_file(store, work / "absent.jsonl", now)
    (work / "latin.jsonl").write_bytes(b'{"title": "\xe4"}\n')
    with pytest.raises(ImportFileError, match="cannot read"):
        import_file(store, work / "latin.jsonl", now)


def bog(work: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = main(["--root", str(work / "bog"), *args])
    out, err = capsys.readouterr()
    return code, out, err


def test_the_cli_dry_run_prints_the_real_run_s_counts(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(
        work / "import.jsonl",
        [
            record("Port", "9100", 0),
            record("Port", "9101", 5, supersedes="Port:9100", ended=stamp(9)),
            record("Terse", "Lead with the answer.", 2, kind="preference", scope=["everywhere"]),
        ],
    )
    code, out, err = bog(work, capsys, "import", str(path), "--dry-run", "--id-floor", "1000")
    assert (code, err, files(work / "bog")) == (0, "", {})
    assert out.splitlines() == [
        "would write\t3\twould invalidate\t1",
        "kind\tlearning\t2",
        "kind\tpreference\t1",
        "scope\teverywhere\t1",
        f"scope\t{WIDGET}\t2",
    ]
    code, real, err = bog(work, capsys, "import", str(path), "--id-floor", "1000")
    assert (code, err) == (0, "")
    assert real == out.replace("would write", "wrote").replace("would invalidate", "invalidated")
    code, out, _ = bog(work, capsys, "list")
    assert out.startswith("bog:1001  ")


def test_the_cli_refuses_a_store_that_holds_memories_in_one_line(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write(work / "import.jsonl", [record("Port", "9100", 0)])
    assert bog(work, capsys, "import", str(path))[0] == 0
    code, out, err = bog(work, capsys, "import", str(path))
    assert (code, out) == (1, "")
    assert err == (
        "bog: the store is not empty: the import runs once, into a store with no memories"
        " (to retry an interrupted import, delete its memories first)\n"
    )


def test_the_cli_names_a_malformed_line(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write(work / "import.jsonl", [record("Port", "9100", 0), "{"])
    code, out, err = bog(work, capsys, "import", str(path))
    assert (code, out) == (1, "")
    assert err.startswith("bog: line 2: not JSON: ") and err.count("\n") == 1


@pytest.mark.parametrize("floor", ["0", "-5", "ten", str(2**63)])
def test_the_cli_refuses_an_id_floor_that_is_not_a_usable_id(
    work: Path, capsys: pytest.CaptureFixture[str], floor: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        bog(work, capsys, "import", str(work / "import.jsonl"), "--id-floor", floor)
    assert exited.value.code == 2 and "not an id" in capsys.readouterr().err
