"""The older-sessions file: reading, checking each line, and cutting sessions into spans."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bog import older
from bog.provenance import SESSION, TOOL, USER, Cited
from bog.transcripts import parse_time

SID = "older-0001"


def entry(n: int, text: str, role: str = "user", **extra: object) -> dict[str, object]:
    found: dict[str, object] = {"id": f"o{n}", "at": f"2025-11-0{n}T10:00:00Z", "role": role, "text": text}
    found.update(extra)
    return found


def record(*entries: dict[str, object], session: str = SID, scope: list[str] | None = None) -> dict[str, object]:
    scopes = ["repo:example-org/boat-ops"] if scope is None else scope
    return {"session": session, "scope": scopes, "entries": list(entries)}


def write(work: Path, *lines: object) -> Path:
    path = work / "older.jsonl"
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    return path


def test_a_file_reads_as_sessions_with_their_scope_and_entries(work: Path) -> None:
    path = write(work, record(entry(1, "The windlass breaker trips"), entry(2, "Swap the breaker")), "")
    [session] = older.read(path)
    assert session.id == SID and session.scope == ("repo:example-org/boat-ops",)
    assert [e.id for e in session.entries] == ["o1", "o2"]
    assert session.entries[0].at == parse_time("2025-11-01T10:00:00Z")


def test_entries_are_put_in_time_order(work: Path) -> None:
    [session] = older.read(write(work, record(entry(2, "later"), entry(1, "earlier"))))
    assert [e.text for e in session.entries] == ["earlier", "later"]


def test_each_role_becomes_an_item_cited_as_the_extractor_cites_it(work: Path) -> None:
    [session] = older.read(
        write(
            work,
            record(
                entry(1, "Why does the bilge relay chatter?"),
                entry(2, "It has no flyback diode.", role="assistant"),
                entry(3, "relay=gpio17 diode=none", role="tool", tool="Bash"),
            ),
        )
    )
    [span] = older.spans(session, (), 200_000)
    assert [i.cited for i in span.items] == [Cited(USER), Cited(SESSION), Cited(TOOL, ("Bash",))]
    assert span.end == "o3" and span.end_at == parse_time("2025-11-03T10:00:00Z")
    assert span.first_at == parse_time("2025-11-01T10:00:00Z")


def test_an_entry_naming_a_memory_is_dropped_and_its_memory_counts_as_held(work: Path) -> None:
    [session] = older.read(write(work, record(entry(1, "see bog:42 for this"), entry(2, "The relay chatters"))))
    [span] = older.spans(session, (), 200_000)
    assert [i.uuid for i in span.items] == ["o2"] and span.known == {42}


def test_reminders_are_stripped_and_skipped_tools_dropped(work: Path) -> None:
    [session] = older.read(
        write(
            work,
            record(
                entry(1, "Fix it<system-reminder>injected</system-reminder>"),
                entry(2, "notes body", role="tool", tool="mcp__notes__read"),
                entry(3, "bog says", role="tool", tool="mcp__plugin_bog_bog__search"),
            ),
        )
    )
    [span] = older.spans(session, ("mcp__notes__*",), 200_000)
    assert [(i.uuid, i.text) for i in span.items] == [("o1", "Fix it")]


def test_long_tool_output_is_cut(work: Path) -> None:
    [session] = older.read(write(work, record(entry(1, "x" * 10_000, role="tool", tool="Bash"))))
    [span] = older.spans(session, (), 200_000)
    assert len(span.items[0].text) < 3_000


def test_a_session_is_cut_into_spans_on_entry_boundaries(work: Path) -> None:
    long = "word " * 200
    [session] = older.read(write(work, record(*(entry(n, f"{n} {long}") for n in range(1, 6)))))
    spans = older.spans(session, (), 2_000)
    assert len(spans) > 1 and spans[-1].end == "o5"
    assert all(s.chars >= 2_000 for s in spans[:-1])
    assert [i.uuid for s in spans for i in s.items] == [f"o{n}" for n in range(1, 6)]


def test_a_session_whose_entries_all_drop_is_one_span_without_items(work: Path) -> None:
    [session] = older.read(write(work, record(entry(1, "bog:7"))))
    [span] = older.spans(session, (), 200_000)
    assert span.items == [] and span.end == "o1"


def test_a_session_without_entries_has_no_span(work: Path) -> None:
    [session] = older.read(write(work, record()))
    assert older.spans(session, (), 200_000) == []


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("{not json", "not JSON"),
        ("[]", "not a JSON object"),
        (record(session="has space"), "session"),
        (record(scope=["https://db.example/x"]), "scope"),
        (record(scope="repo:example-org/boat-ops"), "scope"),  # type: ignore[arg-type]
        ({**record(), "extra": 1}, "extra"),
        ({"session": SID, "scope": []}, "entries"),
        (record(entry(1, "x", role="system")), "role"),
        (record(entry(1, "x", at="yesterday")), "at"),
        (record(entry(1, "x", at="2025-11-01T10:00:00")), "at"),
        (record(entry(1, 7)), "text"),  # type: ignore[arg-type]
        (record(entry(1, "x", role="tool")), "tool"),
        (record(entry(1, "x", tool="Bash")), "tool"),
        (record({"id": "", "at": "2025-11-01T10:00:00Z", "role": "user", "text": "x"}), "id"),
        (record(entry(1, "x"), entry(1, "y")), "o1"),
        (record(entry(1, "x", colour="red")), "colour"),
    ],
)
def test_a_malformed_line_is_refused_by_its_number(work: Path, line: object, why: str) -> None:
    path = write(work, record(session="first"), line)
    with pytest.raises(older.OlderFileError, match=rf"line 2: .*{re.escape(why)}"):
        older.read(path)


def test_a_session_given_twice_is_refused(work: Path) -> None:
    with pytest.raises(older.OlderFileError, match=r"line 2: .*given twice"):
        older.read(write(work, record(), record()))


def test_a_dir_scope_holding_never_store_text_is_refused(work: Path) -> None:
    path = write(work, record(scope=["dir:~/w/acme-corp"]))
    with pytest.raises(older.OlderFileError, match=r"line 1: .*never_store"):
        older.read(path, (re.compile("(?i)acme corp|acme-corp"),))


def test_a_missing_file_is_refused(work: Path) -> None:
    with pytest.raises(older.OlderFileError, match="cannot read"):
        older.read(work / "missing.jsonl")
