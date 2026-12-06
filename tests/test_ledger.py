from __future__ import annotations

import json
import stat
from pathlib import Path

from bog import ledger
from bog.ledger import Ledger

Entry = dict[str, object]


def prompt(uuid: str, text: str) -> Entry:
    return {"type": "user", "uuid": uuid, "message": {"role": "user", "content": text}}


def tool_result(uuid: str, text: str) -> Entry:
    block = {"type": "tool_result", "tool_use_id": f"t-{uuid}", "content": text}
    return {"type": "user", "uuid": uuid, "message": {"role": "user", "content": [block]}}


def tool_use(uuid: str, name: str, tool_input: Entry) -> Entry:
    block = {"type": "tool_use", "id": f"t-{uuid}", "name": name, "input": tool_input}
    return {"type": "assistant", "uuid": uuid, "message": {"role": "assistant", "content": [block]}}


def injected(uuid: str, event: str, text: str) -> Entry:
    attachment = {"type": "hook_additional_context", "hookEvent": event, "content": [text]}
    return {"type": "attachment", "uuid": uuid, "attachment": attachment}


def boundary(uuid: str, head: str | None = None, tail: str | None = None) -> Entry:
    metadata: Entry = {"trigger": "auto", "preTokens": 1000}
    if head and tail:
        metadata["preservedSegment"] = {"headUuid": head, "anchorUuid": head, "tailUuid": tail}
    return {"type": "system", "subtype": "compact_boundary", "uuid": uuid, "compactMetadata": metadata}


def summary(uuid: str, text: str) -> Entry:
    return {"type": "user", "uuid": uuid, "isCompactSummary": True, "message": {"role": "user", "content": text}}


def write(path: Path, *entries: Entry) -> None:
    with path.open("a", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, separators=(",", ":")) + "\n")


def test_ids_in_mcp_results_agent_reports_saves_and_injections_enter(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(
        transcript,
        prompt("u1", "what did we learn about the pump?"),
        tool_use("a1", "mcp__plugin_bog_bog__search", {"query": "pump"}),
        tool_result("u2", "## Recalled from bog\n- bog:12 learning, 3d: pump gasket"),
        tool_use("a2", "Agent", {"subagent_type": "bog-recall", "prompt": "pump"}),
        tool_result("u3", "Found bog:40 and bog:41."),
        tool_use("a3", "mcp__plugin_bog_bog__save", {"kind": "learning", "title": "x"}),
        tool_result("u4", "bog:99"),
        injected("h1", "SessionStart", "- bog:7 checkpoint, 1d: open work"),
    )
    book = Ledger()
    book.scan(transcript)
    assert book.held() == {7, 12, 40, 41, 99}


def test_an_id_is_read_whole(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:123 and bog:4\\nbog:5"))
    book = Ledger()
    book.scan(transcript)
    assert book.held() == {123, 4, 5}


def test_a_scan_reads_only_the_new_tail_and_waits_for_a_whole_line(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger()
    book.scan(transcript)
    with transcript.open("a") as f:
        f.write('{"type":"user","uuid":"u2","message":{"content":"bog:2')
    book.scan(transcript)
    assert book.held() == {1}
    with transcript.open("a") as f:
        f.write('"}}\n')
    book.scan(transcript)
    assert book.held() == {1, 2}
    assert book.offset == transcript.stat().st_size


def test_a_missing_or_empty_transcript_changes_nothing(work: Path) -> None:
    book = Ledger()
    book.scan(work / "missing.jsonl")
    book.scan(None)
    assert book.held() == frozenset() and book.offset == 0


def test_a_compaction_drops_what_came_before_it(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"), boundary("b1"), summary("s1", "The session read bog:2."))
    write(transcript, tool_result("u2", "bog:3"))
    book = Ledger()
    book.scan(transcript)
    assert book.held() == {2, 3}


def test_a_compaction_keeps_its_preserved_segment(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(
        transcript,
        tool_result("u1", "bog:1"),
        tool_result("u2", "bog:2"),
        tool_result("u3", "bog:3"),
        boundary("b1", head="u2", tail="u3"),
    )
    book = Ledger()
    book.scan(transcript)
    assert book.held() == {2, 3}


def test_a_compaction_seen_in_a_later_scan_drops_earlier_ids_and_deliveries(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger()
    book.scan(transcript)
    book.deliver([5], ledger.size(transcript))
    write(transcript, boundary("b1"))
    book.scan(transcript)
    assert book.held() == frozenset()
    book.deliver([6], ledger.size(transcript))
    write(transcript, tool_result("u2", "bog:7"))
    book.scan(transcript)
    assert book.held() == {6, 7}


def test_a_reset_drops_everything_and_skips_the_old_text(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger()
    book.deliver([2], 0)
    book.reset(ledger.size(transcript))
    book.scan(transcript)
    assert book.held() == frozenset()


def test_a_rebuild_reads_the_whole_transcript_again(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger()
    book.reset(ledger.size(transcript))
    book.rebuild(transcript)
    assert book.held() == {1}


def test_a_transcript_shorter_than_the_offset_is_read_again(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"), tool_result("u2", "bog:2"))
    book = Ledger()
    book.scan(transcript)
    transcript.write_text("")
    write(transcript, tool_result("u3", "bog:3"))
    book.scan(transcript)
    assert book.held() == {1, 2, 3}


def test_the_ledger_round_trips_through_a_private_file(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger(context_started="2026-03-10T12:00:00+00:00")
    book.scan(transcript)
    book.deliver([9], 3)
    directory = work / "session"
    ledger.save(directory, book)
    assert stat.S_IMODE((directory / ledger.LEDGER_FILE).stat().st_mode) == 0o600
    loaded = ledger.load(directory)
    assert loaded == book


def test_an_unreadable_ledger_file_loads_as_a_new_ledger(work: Path) -> None:
    directory = work / "session"
    directory.mkdir()
    (directory / ledger.LEDGER_FILE).write_text('{"offset": "x", "ids": [1]}')
    assert ledger.load(directory) == Ledger()


def test_a_scan_says_whether_it_met_a_compaction(work: Path) -> None:
    transcript = work / "s.jsonl"
    write(transcript, tool_result("u1", "bog:1"))
    book = Ledger()
    assert book.scan(transcript) is False
    write(transcript, boundary("b1"))
    assert book.scan(transcript) is True
    assert book.scan(transcript) is False
