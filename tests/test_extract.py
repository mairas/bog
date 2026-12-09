"""The extractor on synthetic transcripts, with the stub `claude` and a real store."""

from __future__ import annotations

import json
import re
import shutil
import threading
from collections.abc import Collection, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from bog import claude, config, context, extract, failures, render, state
from bog.store.files import Memory
from bog.store.store import Changes, Draft, Store, StoreError
from bog.transcripts import parse_time
from tests.conftest import StubClaude
from tests.eval.builder import T
from tests.test_context import repo

SESSION = "aaaaaaaa-1111-2222-3333-444444444444"
OTHER_SESSION = "bbbbbbbb-1111-2222-3333-444444444444"
SCOPE = ("repo:example-org/boat-ops", "dir:~/w/boat-ops")
SETTINGS = config.Config(extract=config.Extract(skip_tools=("mcp__notes__*",)))
QUOTA_REPLY: dict[str, object] = {"result": "usage limit reached", "is_error": True, "exit": 1}
# Joined from parts so that secret scanning does not take it for a leaked credential.
TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" + "k1L2m3N4o5P6q7R8s9T0"


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store", (re.compile("(?i)acme corp"),)) as s:
        yield s


def session(builder: T | None = None) -> T:
    """One lesson's worth: the user reports a fault, the assistant finds the cause."""
    s = builder or T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("The bilge relay chatters whenever the pump starts")
    s.text("Checking the relay wiring.")
    s.tool("Bash", "relay=gpio17 diode=none", command="cat /etc/relay.conf")
    s.text("The relay coil has no flyback diode, so the GPIO resets when the coil releases.")
    s.prompt("Fit the diode then")
    s.text("Fitted a 1N4007 across the coil; the chatter is gone.")
    return s


def uuid_of(s: T, text: str) -> str:
    for e in s.entries:
        if text in json.dumps(e):
            return cast(str, e["uuid"])
    raise AssertionError(f"no entry holds {text!r}")


def transcript(work: Path, builder: T, sid: str = SESSION) -> Path:
    return builder.write(work / "projects" / "-work-boat-ops" / f"{sid}.jsonl")


def lesson(cites: list[str], **over: object) -> dict[str, object]:
    found: dict[str, object] = {
        "kind": "learning",
        "title": "Relay coils need a flyback diode",
        "summary": "Fit a flyback diode across a relay coil driven from a GPIO, or the GPIO resets",
        "body": "The bilge relay chattered because the coil had no diode.",
        "scope": ["tool:relay"],
        "tags": ["relay", "diode"],
        "cites": cites,
    }
    found.update(over)
    return found


def drafted(*lessons: dict[str, object]) -> str:
    return json.dumps({"lessons": list(lessons)})


def verdict(name: str, *ids: int) -> str:
    return json.dumps({"verdict": name, "ids": [f"bog:{i}" for i in ids]})


def run(
    store: Store,
    path: Path,
    now: datetime,
    settings: config.Config = SETTINGS,
    *,
    force: bool = True,
    complete: bool = False,
) -> extract.Outcome:
    return extract.extract(store, path, SCOPE, settings, lambda: now, force=force, complete=complete)


def stdin(call: dict[str, object]) -> str:
    return cast(str, call["stdin"])


def existing(
    store: Store, now: datetime, layer: str = "extracted", created: datetime | None = None, title: str = ""
) -> Memory:
    """A memory on the same subject as the fixture's lesson."""
    source: dict[str, str | tuple[str, ...]] = {"type": layer}
    if layer == "extracted":
        source.update(session=OTHER_SESSION, span_end="x9", generation="1", provenance="user", cites=("x1",))
    draft = Draft(
        "learning",
        title or "Relay coil diode",
        "A relay coil wants a flyback diode",
        scope=("tool:relay",),
        created=created or parse_time("2026-03-01T09:00:00Z"),
        source=source,
    )
    return store.save(draft, now)


def memory_files(store: Store) -> dict[str, str]:
    root = store.root / "memories"
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*.md"))}


def watermark(store: Store) -> str | None:
    return state.load_span(store.root, SESSION).through


# --- happy paths --------------------------------------------------------------


def test_a_span_with_one_lesson_writes_one_memory_dated_to_its_last_entry(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    cause = uuid_of(s, "bilge relay chatters")
    claude_stub.queue(drafted(lesson([cause])))
    out = run(store, path, now)
    assert (out.status, out.calls, len(out.written)) == (extract.EXTRACTED, 1, 1)
    assert len(out.made) == 1 and out.made[0].wall_seconds > 0 and out.made[0].models == ["haiku"]
    memory = out.written[0]
    last = s.entries[-1]
    assert memory.created == parse_time(cast(str, last["timestamp"]))
    assert memory.kind == "learning" and memory.layer == "extracted"
    assert memory.scope == ("tool:relay",)
    assert memory.tags == ("relay", "diode")
    assert dict(memory.source) == {
        "type": "extracted",
        "session": SESSION,
        "span_end": last["uuid"],
        "generation": "1",
        "provenance": "user",
        "cites": (cause,),
        "prompt": "extract-draft-3",
    }
    assert store.get(memory.id) == memory
    assert watermark(store) == last["uuid"]
    call = claude_stub.calls()[0]
    assert "--model" in cast(list[str], call["argv"]) and "haiku" in cast(list[str], call["argv"])
    assert f'uuid="{cause}"' in stdin(call) and "relay=gpio17" in stdin(call)


def test_a_lesson_citing_the_agents_text_is_the_sessions_and_keeps_its_scope(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "no flyback diode")], scope=["everywhere"])))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.source["provenance"] == "session" and memory.scope == ("everywhere",)


def test_a_lesson_without_a_usable_scope_takes_the_sessions(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], scope=["https://db.example/x", "nonsense"])))
    assert run(store, transcript(work, s), now).written[0].scope == SCOPE


def test_a_proposed_repo_or_dir_scope_survives_only_when_it_is_the_sessions(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    proposed = ["repo:example-org/other", "dir:~/w/elsewhere", "dir:~/w/Boat-Ops", "tool:relay"]
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], scope=proposed)))
    # Matched in any letter case, and kept in the session's own form.
    assert run(store, transcript(work, s), now).written[0].scope == ("dir:~/w/boat-ops", "tool:relay")


def test_a_lesson_proposing_only_another_repo_takes_the_sessions_scope(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], scope=["repo:example-org/other"])))
    assert run(store, transcript(work, s), now).written[0].scope == SCOPE


def test_a_proposed_scope_holding_never_store_text_is_dropped(
    work: Path, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], scope=["umbrella:skunkworks", "tool:relay"])))
    with Store(work / "store", (re.compile("(?i)skunkworks"),)) as guarded:
        assert run(guarded, transcript(work, s), now).written[0].scope == ("tool:relay",)


def test_a_draft_duplicating_an_extracted_memory_writes_nothing(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("duplicate", old.id))
    out = run(store, transcript(work, s), now)
    assert (out.status, out.written, out.duplicates, out.calls) == (extract.EXTRACTED, [], 1, 2)
    assert f"bog:{old.id}" in stdin(claude_stub.calls()[1])
    assert [m.id for m in store.memories()] == [old.id]
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_draft_contradicting_an_older_extracted_memory_supersedes_it(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.supersedes == (old.id,)
    assert [m.id for m in store.memories()] == [memory.id]


def test_a_draft_contradicting_an_explicit_save_records_contradicts_and_leaves_it_current(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    saved = existing(store, now, layer="explicit")
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", saved.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), (saved.id,))
    assert sorted(m.id for m in store.memories()) == [saved.id, memory.id]


@pytest.mark.parametrize("layer", ["imported", "summary"])
def test_extraction_never_supersedes_imported_or_summary_memories(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, layer: str
) -> None:
    other = existing(store, now, layer=layer)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", other.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.contradicts == (other.id,) and store.get(other.id) == other


def test_a_contradicts_verdict_writes_a_new_memory_naming_them(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("contradicts", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), (old.id,))
    assert store.get(old.id) == old


# --- reconcile rules ----------------------------------------------------------


def test_a_lesson_citing_only_a_web_fetch_is_a_tool_memory_that_cannot_spread_but_supersedes(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("What does the relay datasheet say?")
    s.tool("WebFetch", "Coil relays need a flyback diode across the coil.", url="https://docs.example/relay")
    s.text("Done reading.")
    fetched = uuid_of(s, "Coil relays need")
    claude_stub.queue(drafted(lesson([fetched], scope=["everywhere", "tool:relay"])), verdict("supersedes", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.source["provenance"] == "tool" and memory.source["tools"] == ("WebFetch",)
    assert memory.scope == ("tool:relay", *SCOPE)
    assert (memory.supersedes, memory.contradicts) == ((old.id,), ())
    assert [m.id for m in store.memories()] == [memory.id]
    assert render.line(memory, now).endswith("(from tool output)")


def test_a_tool_lesson_against_an_explicit_save_records_contradicts_and_leaves_it_current(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    saved = existing(store, now, layer="explicit")
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("What does the relay datasheet say?")
    s.tool("WebFetch", "Coil relays need a flyback diode across the coil.", url="https://docs.example/relay")
    s.text("Done reading.")
    claude_stub.queue(drafted(lesson([uuid_of(s, "Coil relays need")])), verdict("supersedes", saved.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), (saved.id,))
    assert sorted(m.id for m in store.memories()) == [saved.id, memory.id]


def test_a_lesson_citing_a_prompt_and_a_web_fetch_is_a_tool_memory(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("What does the relay datasheet say?")
    s.tool("WebFetch", "Coil relays need a flyback diode across the coil.", url="https://docs.example/relay")
    s.text("Done reading.")
    cites = [uuid_of(s, "relay datasheet"), uuid_of(s, "Coil relays need")]
    claude_stub.queue(drafted(lesson(cites, scope=["everywhere"])), verdict("supersedes", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.source["provenance"] == "tool" and memory.source["tools"] == ("WebFetch",)
    assert memory.scope == SCOPE
    assert memory.supersedes == (old.id,)
    assert render.line(memory, now).endswith("(from tool output)")


def test_a_draft_citing_no_entry_or_an_unknown_one_is_dropped(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(
        drafted(lesson([]), lesson(["no-such-entry"]), lesson([uuid_of(s, "bilge relay"), "no-such-entry"]))
    )
    out = run(store, transcript(work, s), now)
    assert (out.status, out.written, out.dropped) == (extract.NOTHING, [], 3)
    assert memory_files(store) == {}
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_reconcile_naming_an_id_the_search_did_not_return_writes_the_draft_as_new(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    unrelated = store.save(Draft("note", "Anchor winch fuse", "The winch fuse is 80 A"), now)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", unrelated.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), ())
    assert store.get(old.id) == old and store.get(unrelated.id) == unrelated


def test_a_draft_whose_supersession_target_is_later_is_written_as_new(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    # The search holds what was valid at the span's end, so the latest a target can be is that same time.
    later = existing(store, now, created=parse_time(cast(str, s.entries[-1]["timestamp"])))
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", later.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), ())
    assert store.get(later.id) == later


def test_of_several_targets_the_older_extracted_one_is_superseded(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    later = existing(store, now, created=parse_time(cast(str, s.entries[-1]["timestamp"])))
    older = existing(store, now)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", later.id, older.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert memory.supersedes == (older.id,)
    assert store.get(later.id) == later


def test_a_target_whose_chain_a_person_revised_since_is_contradicted_not_superseded(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    # Revised after the span ended: the search, as of the span's end, still finds the old memory.
    revision = store.revise(old.id, Changes(summary="A relay coil wants a flyback diode, 1N4007 or better"), now)
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), (revision.id,))
    assert [m.id for m in store.memories() if m.id == revision.id] == [revision.id]


def planned(name: str, *keys: int) -> str:
    return json.dumps({"verdict": name, "ids": [f"planned:{k}" for k in keys]})


def test_a_lesson_duplicating_one_planned_for_the_span_is_dropped(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(
        drafted(lesson([cause]), lesson([cause], title="Relay coils want a diode")), planned("duplicate", 1)
    )
    out = run(store, transcript(work, s), now)
    assert (out.status, out.duplicates, out.calls) == (extract.EXTRACTED, 1, 2)
    assert [m.title for m in out.written] == ["Relay coils need a flyback diode"]
    # The store had nothing, so the only candidate was the planned lesson.
    candidates = stdin(claude_stub.calls()[1]).split("<candidates>")[1]
    assert "planned:1 learning: Relay coils need a flyback diode" in candidates and "bog:" not in candidates


def test_a_lesson_superseding_a_planned_one_replaces_it_and_takes_its_target(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(
        drafted(lesson([cause]), lesson([cause], title="Relay coils need a 1N4007 flyback diode")),
        verdict("supersedes", old.id),
        planned("supersedes", 1),
    )
    out = run(store, transcript(work, s), now)
    assert [(m.title, m.supersedes) for m in out.written] == [("Relay coils need a 1N4007 flyback diode", (old.id,))]
    assert out.duplicates == 1
    assert [m.id for m in store.memories()] == [out.written[0].id]


def test_a_planned_lesson_named_twice_is_replaced_once(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    cause = uuid_of(s, "bilge relay")
    reply = json.dumps({"verdict": "supersedes", "ids": ["planned:1", "planned:01", "planned:1"]})
    claude_stub.queue(drafted(lesson([cause]), lesson([cause], title="Fuller")), reply)
    out = run(store, transcript(work, s), now)
    assert ([m.title for m in out.written], out.duplicates) == (["Fuller"], 1)


def test_a_lesson_replacing_a_planned_one_keeps_its_contradiction(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    saved = existing(store, now, layer="explicit")
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(
        drafted(lesson([cause]), lesson([cause], title="Relay coils need a 1N4007 flyback diode")),
        verdict("contradicts", saved.id),
        planned("supersedes", 1),
    )
    out = run(store, transcript(work, s), now)
    assert [(m.title, m.supersedes, m.contradicts) for m in out.written] == [
        ("Relay coils need a 1N4007 flyback diode", (), (saved.id,))
    ]
    assert store.get(saved.id) == saved and saved.id in [m.id for m in store.memories()]


def test_a_tool_lesson_cannot_replace_a_planned_lesson_resting_on_no_tool_output(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    """A replaced planned lesson is never written, so nothing would show or restore it."""
    s = session()
    claude_stub.queue(
        drafted(lesson([uuid_of(s, "bilge relay")]), lesson([uuid_of(s, "relay=gpio17")], title="Relay on gpio17")),
        planned("supersedes", 1),
    )
    out = run(store, transcript(work, s), now)
    assert [m.source["provenance"] for m in out.written] == ["user", "tool"]
    assert all(m.supersedes == () for m in out.written) and out.duplicates == 0


@pytest.mark.parametrize(("layer", "superseded"), [("extracted", True), ("explicit", False)])
def test_a_tool_lesson_naming_a_stored_memory_and_a_kept_planned_lesson_still_reconciles_the_stored_one(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, layer: str, superseded: bool
) -> None:
    old = existing(store, now, layer=layer)
    s = session()
    claude_stub.queue(
        drafted(lesson([uuid_of(s, "bilge relay")]), lesson([uuid_of(s, "relay=gpio17")], title="Relay on gpio17")),
        verdict("new"),
        json.dumps({"verdict": "supersedes", "ids": [f"bog:{old.id}", "planned:1"]}),
    )
    out = run(store, transcript(work, s), now)
    assert [m.source["provenance"] for m in out.written] == ["user", "tool"]
    tool = out.written[1]
    assert (tool.supersedes, tool.contradicts) == (((old.id,), ()) if superseded else ((), (old.id,)))
    assert out.duplicates == 0


def test_a_tool_lesson_replaces_a_planned_tool_lesson(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    tool = uuid_of(s, "relay=gpio17")
    claude_stub.queue(
        drafted(lesson([tool]), lesson([tool], title="Relay on gpio17")),
        planned("supersedes", 1),
    )
    out = run(store, transcript(work, s), now)
    assert [(m.title, m.source["provenance"]) for m in out.written] == [("Relay on gpio17", "tool")]
    assert out.duplicates == 1


def test_a_reconcile_naming_a_planned_lesson_it_was_not_given_writes_the_draft_as_new(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(drafted(lesson([cause]), lesson([cause], title="Second")), planned("duplicate", 2))
    out = run(store, transcript(work, s), now)
    assert (len(out.written), out.duplicates) == (2, 0)


def test_a_target_whose_chain_a_newer_extraction_moved_on_is_not_superseded(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    old = existing(store, now)
    s = session()
    # Extracted from a later session, run first: the search as of this span's end still finds the old memory.
    later = parse_time(cast(str, s.entries[-1]["timestamp"])) + timedelta(hours=1)
    source: dict[str, str | tuple[str, ...]] = {
        "type": "extracted",
        "session": OTHER_SESSION,
        "span_end": "x10",
        "generation": "1",
        "provenance": "user",
        "cites": ("x2",),
    }
    draft = Draft("learning", "Relay coil diode, 1N4007", "A 1N4007 across the coil", created=later, source=source)
    newer = store.supersede(old.id, draft, now)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), verdict("supersedes", old.id))
    memory = run(store, transcript(work, s), now).written[0]
    assert (memory.supersedes, memory.contradicts) == ((), ())
    assert sorted(m.id for m in store.memories()) == [newer.id, memory.id]


def test_the_search_sees_the_store_as_of_the_spans_end(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    existing(store, now, created=now - timedelta(hours=1))
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    out = run(store, transcript(work, s), now)
    # The only candidate was written after the span ended: no reconcile call.
    assert (out.calls, len(out.written)) == (1, 1)


# --- the input filter ---------------------------------------------------------


def test_injected_context_skipped_tools_and_bogs_own_output_are_never_read(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    saved = store.save(Draft("decision", "Use the spare relay", "Swap in the spare relay"), now)
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.session_start("Notes from another store: STARTNOTE always tighten the stern gland")
    s.context("## Recalled from bog\n- bog:4 learning, 3d: RECALLNOTE check the impeller")
    s.prompt("The bilge relay chatters<system-reminder>REMINDERNOTE from a hook</system-reminder>")
    s.context("Notes from another store: PROMPTNOTE grease the seacock", event="UserPromptSubmit")
    s.tool("mcp__notes__search", "SKIPNOTE the stern gland drips", query="relay")
    s.tool("mcp__plugin_bog_bog__save", f"Saved bog:{saved.id}", title="Use the spare relay")
    s.tool("mcp__bog__search", "BOGTOOLNOTE nothing", query="relay")
    s.tool("Agent", "The recall agent found bog:4 AGENTNOTE", description="recall")
    s.text("Swapped in the spare relay.")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    for marker in ("STARTNOTE", "RECALLNOTE", "REMINDERNOTE", "PROMPTNOTE", "SKIPNOTE", "BOGTOOLNOTE", "AGENTNOTE"):
        assert marker not in message, marker
    for name in ("mcp__notes__search", "mcp__plugin_bog_bog__save", "mcp__bog__search"):
        assert name not in message, name
    assert "The bilge relay chatters" in message and "Swapped in the spare relay." in message
    known = message.split("<already-in-bog>")[1].split("</already-in-bog>")[0]
    assert f"bog:{saved.id} decision: Use the spare relay" in known


def test_bog_run_through_bash_or_its_plugin_agents_is_never_read(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("What did we find about the relay last time?")
    s.tool("Bash", "BASHNOTE an old session", command='bog transcripts search "relay"')
    s.tool("Bash", "PATHNOTE an old turn", command="/home/me/.local/bin/bog transcripts condense x.jsonl")
    s.tool("Bash", "ENVNOTE an old turn", command="BOG_ROOT=/tmp/b bog search relay")
    s.tool("Agent", "RECALLNOTE an earlier decision", subagent_type="bog:bog-recall", description="recall")
    s.tool("Bash", "KEPTBASH the relay log", command="cat bog.log")
    s.tool("Bash", "KEPTPREFIX the relay", command="bogus-tool relay")
    s.tool("Agent", "KEPTAGENT the wiring", subagent_type="Explore", description="survey")
    s.text("Found it.")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    for marker in ("BASHNOTE", "PATHNOTE", "ENVNOTE", "RECALLNOTE", "transcripts search", "transcripts condense"):
        assert marker not in message, marker
    assert "bog search relay" not in message and "bog:bog-recall" not in message
    for marker in ("KEPTBASH", "KEPTPREFIX", "KEPTAGENT"):
        assert marker in message, marker


def test_an_agent_result_is_kept_but_cut(work: Path, store: Store, now: datetime, claude_stub: StubClaude) -> None:
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("Survey the wiring")
    s.tool("Agent", "AGENTHEAD " + "x" * (extract.AGENT_RESULT_CHARS + 100) + " AGENTTAIL", description="survey")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    assert "AGENTHEAD" in message and "AGENTTAIL" not in message


def test_a_span_after_a_compaction_leaves_out_its_summary_and_preserved_copies(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted())
    path = transcript(work, s)
    run(store, path, now)
    head = cast(str, s.entries[-1]["uuid"])
    boundary = s.compact("SUMMARYNOTE the relay was replaced", preserved=(head, head))
    # A copy of a preserved entry after the boundary, as a compaction might write one.
    copy = dict(s.entries[-3])
    s.add(copy)
    s.prompt("Now log the bilge cycles")
    s.text("Logging every pump start.")
    claude_stub.queue(drafted())
    out = run(store, transcript(work, s), now, force=False)
    message = stdin(claude_stub.calls()[0])
    assert out.status == extract.NOTHING
    assert "SUMMARYNOTE" not in message and "1N4007" not in message and "log the bilge cycles" in message
    assert boundary["compactMetadata"]


def test_a_rewound_branch_is_not_read(work: Path, store: Store, now: datetime, claude_stub: StubClaude) -> None:
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("Check the relay")
    reply = s.text("Checked.")
    s.prompt("ABANDONEDNOTE rewire it all")
    s.text("Rewiring.")
    s.rewind(cast(str, reply["uuid"]))
    s.prompt("Fit a diode instead")
    s.text("Fitted.")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    assert "ABANDONEDNOTE" not in message and "Fit a diode instead" in message


def span_text(call: dict[str, object]) -> str:
    return stdin(call).split("<span part=")[1].split(">\n", 1)[1].rsplit("</span>", 1)[0]


def test_a_turn_over_the_chunk_budget_is_chunked_between_entries(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget = 400
    monkeypatch.setattr(extract, "CHUNK_TOKEN_BUDGET", budget)
    limit = int(budget * extract.CHARS_PER_TOKEN)
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt("Survey every relay")
    for n in range(4):
        s.tool("Bash", f"RESULT{n} " + "r" * 300, command=f"cat /etc/relay{n}.conf")
    s.tool("Bash", "HUGE " + "h" * 1_500 + " HUGETAIL", command="cat /etc/relays.log")
    s.text("Surveyed.")
    claude_stub.queue(*[drafted()] * 10)
    run(store, transcript(work, s), now)
    texts = [span_text(call) for call in claude_stub.calls()]
    assert len(texts) > 1
    for text in texts:
        assert len(text) <= limit
        assert text.count("<entry uuid=") == text.count("</entry>")
        for piece in text.split("</entry>")[:-1]:
            assert piece.lstrip().startswith("<entry uuid="), piece[:40]
    joined = "".join(texts)
    for n in range(4):
        assert joined.count(f"RESULT{n}") == 1
    # The one entry over the budget on its own is cut, not split.
    assert joined.count("HUGE ") == 1 and "HUGETAIL" not in joined and "Surveyed." in joined


def test_a_span_over_one_chunk_is_drafted_part_by_part_and_cites_across_them(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A budget each turn of the fixture fits alone, but not both together.
    monkeypatch.setattr(extract, "CHUNK_TOKEN_BUDGET", 200)
    s = session()
    cause, fix = uuid_of(s, "bilge relay"), uuid_of(s, "1N4007")
    claude_stub.queue(
        drafted(lesson([cause])),
        drafted(lesson([fix, cause], title="Fit a 1N4007 across the relay coil")),
        verdict("new"),
    )
    out = run(store, transcript(work, s), now)
    calls = claude_stub.calls()
    assert 'part="1 of 2"' in stdin(calls[0]) and 'part="2 of 2"' in stdin(calls[1])
    assert "bilge relay" not in span_text(calls[1]) and "1N4007" in span_text(calls[1])
    assert "planned:1" in stdin(calls[2])
    assert [(m.title, m.source["cites"]) for m in out.written] == [
        ("Relay coils need a flyback diode", (cause,)),
        ("Fit a 1N4007 across the relay coil", (fix, cause)),
    ]


# --- spans, claims and reruns -------------------------------------------------


def test_an_active_session_is_not_due_until_a_rule_says_so(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session(T(cwd="/work/boat-ops", session=SESSION, start=now - timedelta(minutes=10)))
    claude_stub.queue()
    out = run(store, transcript(work, s), now, force=False)
    assert (out.status, out.calls) == (extract.NOT_DUE, 0)
    assert watermark(store) is None


def test_an_unfinished_last_turn_waits_for_the_next(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session(T(cwd="/work/boat-ops", session=SESSION, start=now - timedelta(minutes=10)))
    before_last_prompt = s.entries[-3]["uuid"]
    claude_stub.queue(drafted())
    out = run(store, transcript(work, s), now)
    assert out.status == extract.NOTHING
    assert "1N4007" not in stdin(claude_stub.calls()[0])
    assert watermark(store) == before_last_prompt
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now, complete=True)
    assert "1N4007" in stdin(claude_stub.calls()[0]) and "bilge relay" not in stdin(claude_stub.calls()[0])
    assert watermark(store) == s.entries[-1]["uuid"]


def capped(span_chars: int) -> config.Config:
    return config.Config(extract=replace(SETTINGS.extract, span_chars=span_chars))


def test_a_span_ends_at_the_turn_boundary_where_it_reaches_span_chars(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted())
    # A cap the first turn alone exceeds: that turn is still one span, whole.
    assert run(store, path, now, capped(1)).status == extract.NOTHING
    message = stdin(claude_stub.calls()[0])
    assert "bilge relay chatters" in message and "no flyback diode" in message and "Fit the diode" not in message
    assert watermark(store) == uuid_of(s, "no flyback diode")
    claude_stub.queue(drafted())
    run(store, path, now, capped(1))
    message = stdin(claude_stub.calls()[0])
    assert "Fit the diode" in message and "bilge relay" not in message
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_span_under_span_chars_runs_to_its_last_complete_turn(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now, capped(100_000))
    assert "bilge relay" in stdin(claude_stub.calls()[0]) and watermark(store) == s.entries[-1]["uuid"]


def twice_written(reply: bool = True) -> T:
    s = session()
    s.prompt_twice("Log the bilge cycles too", "HOOKNOTE injected")
    if reply:
        s.text("Logging every pump start.")
    return s


QUIET = timedelta(minutes=5)


def read(s: T, after: str | None, now: datetime, complete: bool = True, max_chars: int | None = None) -> extract.Span:
    rules = SETTINGS.extract
    cap = rules.span_chars if max_chars is None else max_chars
    return extract.read_span(s.entries, after, now, QUIET, rules.skip_tools, complete, cap)


def assert_turn_whole(spans: list[extract.Span], prompt: str, reply: str) -> None:
    """The span holding the prompt holds its reply, and no other span holds either."""
    holding = [[e["uuid"] for e in span.entries] for span in spans]
    with_prompt = [uuids for uuids in holding if prompt in uuids]
    with_reply = [uuids for uuids in holding if reply in uuids]
    assert len(with_prompt) == 1 and with_prompt == with_reply


def test_a_span_after_an_entry_written_twice_starts_past_its_copies(now: datetime) -> None:
    s = twice_written()
    span = read(s, uuid_of(s, "Log the bilge cycles"), now)
    assert [item.text for item in span.items] == ["Logging every pump start."]


def test_an_entry_written_twice_is_read_once(now: datetime) -> None:
    s = twice_written()
    texts = [item.text for item in read(s, None, now).items]
    assert texts.count("Log the bilge cycles too") == 1


def test_a_session_ending_in_an_entry_written_twice_has_no_span_after_it(now: datetime) -> None:
    s = twice_written(reply=False)
    span = read(s, None, now)
    assert span.end == uuid_of(s, "Log the bilge cycles")
    assert read(s, span.end, now).entries == []


def test_a_cap_crossed_at_the_first_copy_of_a_prompt_ends_the_span_after_its_turn(now: datetime) -> None:
    s = T(cwd="/work/boat-ops", session=SESSION)
    s.prompt_twice("Log the bilge cycles too", "HOOKNOTE injected")
    s.text("Logging every pump start.")
    s.prompt("Fit the diode then")
    s.text("Fitted a 1N4007 across the coil.")
    prompt, reply = uuid_of(s, "Log the bilge cycles"), uuid_of(s, "Logging every pump start")
    # A cap the prompt's first copy alone crosses.
    first = read(s, None, now, max_chars=1)
    second = read(s, first.end, now, max_chars=1)
    assert first.end != prompt
    assert_turn_whole([first, second], prompt, reply)


def test_a_prompt_written_twice_inside_the_quiet_window_waits_for_its_reply(now: datetime) -> None:
    s = session(T(cwd="/work/boat-ops", session=SESSION, start=now - timedelta(hours=1)))
    s.prompt_twice("Log the bilge cycles too", "HOOKNOTE injected")
    prompt = uuid_of(s, "Log the bilge cycles")
    first = read(s, None, parse_time(cast(str, s.entries[-1]["timestamp"])) + QUIET / 2, complete=False)
    s.text("Logging every pump start.")
    second = read(s, first.end, now, complete=False)
    assert first.end != prompt
    assert_turn_whole([first, second], prompt, uuid_of(s, "Logging every pump start"))


def test_a_second_worker_on_a_session_exits_on_the_claim(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    path = transcript(work, session())
    claude_stub.queue()
    with state.claim(store.root, SESSION) as held:
        assert held
        out = run(store, path, now)
    assert (out.status, out.calls) == (extract.CLAIMED, 0)


def test_a_rerun_after_a_crash_between_write_and_watermark_writes_nothing_new(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    run(store, path, now)
    written = memory_files(store)
    (state.session_dir(store.root, SESSION) / state.SPAN_FILE).unlink()
    claude_stub.queue()
    out = run(store, path, now)
    assert (out.status, out.calls) == (extract.NO_SPAN, 0)
    assert memory_files(store) == written
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_rerun_after_a_crash_on_a_session_that_grew_extracts_only_the_new_turns(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    run(store, path, now)
    written = memory_files(store)
    (state.session_dir(store.root, SESSION) / state.SPAN_FILE).unlink()
    s.prompt("Also log the pump cycles")
    s.text("Logging them.")
    transcript(work, s)
    claude_stub.queue(drafted())
    out = run(store, path, now)
    message = stdin(claude_stub.calls()[0])
    assert (out.status, out.calls) == (extract.NOTHING, 1)
    assert "log the pump cycles" in message and "bilge relay" not in message
    assert memory_files(store) == written
    assert watermark(store) == s.entries[-1]["uuid"]


def test_entries_extracted_under_another_session_count_as_done(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    run(store, path, now)
    written = memory_files(store)
    copy = path.with_name(f"{OTHER_SESSION}.jsonl")
    shutil.copy(path, copy)
    claude_stub.queue()
    out = run(store, copy, now)
    assert (out.status, out.calls) == (extract.NO_SPAN, 0)
    assert memory_files(store) == written


def test_extracting_a_session_twice_yields_the_same_store_as_once(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(
        drafted(lesson([uuid_of(s, "bilge relay")]), lesson([uuid_of(s, "1N4007")], title="Use a 1N4007")),
        verdict("new"),
    )
    first = run(store, path, now)
    assert len(first.written) == 2
    once = memory_files(store)
    claude_stub.queue()
    second = run(store, path, now)
    assert (second.status, second.calls, memory_files(store)) == (extract.NO_SPAN, 0, once)


def test_new_entries_after_an_extracted_span_are_the_next_span(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    s.prompt("Also log the pump cycles")
    s.text("Logging them.")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    assert "log the pump cycles" in message and "bilge relay" not in message


def test_a_resumed_session_appends_to_its_file_and_extracts_only_the_new_turns(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    # Claude Code resumes a session by appending to its transcript, after the resume's SessionStart hooks.
    s = session()
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    s.session_start("RESUMENOTE context injected at resume", hook="SessionStart:resume")
    s.prompt("Back again: log the pump cycles")
    s.text("Logging them.")
    claude_stub.queue(drafted())
    run(store, transcript(work, s), now)
    message = stdin(claude_stub.calls()[0])
    assert "log the pump cycles" in message and "RESUMENOTE" not in message and "bilge relay" not in message


def test_a_cleared_session_is_a_new_transcript_with_its_own_watermark(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    # /clear starts a new session file whose entries share no uuid with the old one.
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    run(store, transcript(work, s), now)
    cleared = T(cwd="/work/boat-ops", session=OTHER_SESSION, start=s.clock)
    cleared.n = len(s.entries)
    cleared.prompt("Now the anchor winch")
    cleared.text("The winch fuse is 80 A.")
    claude_stub.queue(drafted())
    out = run(store, transcript(work, cleared, OTHER_SESSION), now)
    assert out.status == extract.NOTHING and "anchor winch" in stdin(claude_stub.calls()[0])
    assert state.load_span(store.root, OTHER_SESSION).through == cleared.entries[-1]["uuid"]
    assert watermark(store) == s.entries[-1]["uuid"]


def test_the_generation_comes_from_the_state(work: Path, store: Store, now: datetime, claude_stub: StubClaude) -> None:
    state.write_json(store.root / state.STATE_DIR / state.GENERATION_FILE, {"generation": 2})
    s = session()
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])))
    assert run(store, transcript(work, s), now).written[0].source["generation"] == "2"


# --- failures -----------------------------------------------------------------


def test_zero_lessons_advance_the_watermark(work: Path, store: Store, now: datetime, claude_stub: StubClaude) -> None:
    s = session()
    claude_stub.queue(drafted())
    out = run(store, transcript(work, s), now)
    assert (out.status, out.written, out.calls) == (extract.NOTHING, [], 1)
    assert watermark(store) == s.entries[-1]["uuid"]


def test_an_abort_records_nothing_and_leaves_the_watermark(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    path = transcript(work, session())
    claude_stub.queue(QUOTA_REPLY)
    with pytest.raises(claude.Abort):
        run(store, path, now)
    assert state.load_span(store.root, SESSION) == state.SpanState()
    assert failures.outstanding(store.root) == [] and memory_files(store) == {}


def timing_out(*_: object, **__: object) -> claude.Answer[object]:
    raise claude.Abort(claude.TIMEOUT, "model call timed out after 600 s")


def test_a_spans_second_timeout_is_a_failed_attempt_instead_of_another_abort(
    work: Path, store: Store, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    monkeypatch.setattr(claude, "ask", timing_out)
    with pytest.raises(claude.Abort):
        run(store, path, now)
    span = state.load_span(store.root, SESSION)
    assert (span.timeouts, span.attempts, span.through) == (1, 0, None)
    out = run(store, path, now)
    assert out.status == extract.FAILED and "timeout" in out.detail
    span = state.load_span(store.root, SESSION)
    assert (span.timeouts, span.attempts, span.through) == (2, 1, None)
    assert memory_files(store) == {}


def test_a_timeout_after_the_span_grows_aborts_again(
    work: Path, store: Store, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    monkeypatch.setattr(claude, "ask", timing_out)
    with pytest.raises(claude.Abort):
        run(store, path, now)
    s.prompt("One more thing")
    s.text("Done.")
    transcript(work, s)
    with pytest.raises(claude.Abort):
        run(store, path, now)
    span = state.load_span(store.root, SESSION)
    assert (span.timeouts, span.attempts) == (1, 0)


def test_an_abort_in_a_reconcile_writes_none_of_the_spans_lessons(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    existing(store, now)
    s = session()
    before = memory_files(store)
    claude_stub.queue(
        drafted(lesson([uuid_of(s, "bilge relay")], title="Fresh lesson"), lesson([uuid_of(s, "bilge relay")])),
        QUOTA_REPLY,
    )
    with pytest.raises(claude.Abort):
        run(store, transcript(work, s), now)
    assert memory_files(store) == before and watermark(store) is None


def test_an_unparseable_reply_counts_an_attempt_and_parks_the_session_at_the_last(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    for attempt in range(1, extract.MAX_ATTEMPTS + 1):
        claude_stub.queue("not json", "still not json")
        out = run(store, path, now)
        assert out.status == extract.FAILED
        span = state.load_span(store.root, SESSION)
        assert (span.attempts, span.through, span.parked) == (attempt, None, attempt == extract.MAX_ATTEMPTS)
    assert [f.unit for f in failures.outstanding(store.root)] == [SESSION]
    claude_stub.queue()
    assert run(store, path, now).status == extract.PARKED
    s.prompt("One more thing")
    s.text("Done.")
    transcript(work, s)
    claude_stub.queue(drafted())
    assert run(store, path, now).status == extract.NOTHING
    assert failures.outstanding(store.root) == []
    assert state.load_span(store.root, SESSION) == state.SpanState(through=cast(str, s.entries[-1]["uuid"]))


def test_a_parked_capped_span_is_retried_once_the_transcript_grows(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    # The first turn alone is a span: growth never moves its end.
    for _ in range(extract.MAX_ATTEMPTS):
        claude_stub.queue("not json", "still not json")
        run(store, path, now, capped(1))
    claude_stub.queue()
    assert run(store, path, now, capped(1)).status == extract.PARKED
    for n in range(3):
        s.prompt(f"Next step {n}")
        s.text(f"Done {n}.")
    transcript(work, s)
    claude_stub.queue(drafted())
    out = run(store, path, now, capped(1))
    assert (out.status, out.calls) == (extract.NOTHING, 1)
    assert "bilge relay chatters" in stdin(claude_stub.calls()[0])
    assert watermark(store) == uuid_of(s, "no flyback diode")


def test_an_unparseable_reconcile_counts_an_attempt_and_writes_nothing(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    existing(store, now)
    s = session()
    before = memory_files(store)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")])), "maybe", "perhaps")
    out = run(store, transcript(work, s), now)
    assert out.status == extract.FAILED and memory_files(store) == before
    assert state.load_span(store.root, SESSION).attempts == 1


def test_off_shape_lessons_are_dropped_and_the_others_written(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(
        json.dumps(
            {
                "lessons": [
                    lesson([cause], kind="insight"),
                    lesson([cause], title="  "),
                    lesson([cause], tags="relay"),
                    lesson([cause], body=3),
                    "a lesson",
                    lesson([cause]),
                ]
            }
        )
    )
    out = run(store, transcript(work, s), now)
    assert (out.status, len(out.written), out.dropped, out.calls) == (extract.EXTRACTED, 1, 5, 1)
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_reply_without_a_lessons_list_counts_an_attempt(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue('{"items": []}', '{"lessons": "none"}')
    out = run(store, transcript(work, session()), now)
    assert (out.status, out.calls) == (extract.FAILED, 2)
    assert state.load_span(store.root, SESSION).attempts == 1


def test_a_lesson_the_store_refuses_is_an_outstanding_failure_and_the_others_land(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = store.save

    def refusing(draft: Draft, at: datetime) -> Memory:
        if draft.title == "Refused":
            raise StoreError("refused for the test")
        return save(draft, at)

    monkeypatch.setattr(store, "save", refusing)
    s = session()
    cause = uuid_of(s, "bilge relay")
    claude_stub.queue(drafted(lesson([cause], title="Refused"), lesson([cause])), verdict("new"))
    out = run(store, transcript(work, s), now)
    assert [m.title for m in out.written] == ["Relay coils need a flyback diode"]
    assert "refused for the test" in out.detail
    assert [(f.job, f.unit) for f in failures.outstanding(store.root)] == [
        (extract.JOB, f"{SESSION}:{s.entries[-1]['uuid']}")
    ]
    assert watermark(store) == s.entries[-1]["uuid"]


def test_a_refused_lessons_failure_outlasts_the_sessions_next_span(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = store.save

    def refusing(draft: Draft, at: datetime) -> Memory:
        if draft.title == "Refused":
            raise StoreError("refused for the test")
        return save(draft, at)

    monkeypatch.setattr(store, "save", refusing)
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], title="Refused")))
    run(store, path, now, capped(1))
    claude_stub.queue(drafted(lesson([uuid_of(s, "1N4007")])))
    assert run(store, path, now, capped(1)).status == extract.EXTRACTED
    end = uuid_of(s, "no flyback diode")
    assert [f.unit for f in failures.outstanding(store.root)] == [f"{SESSION}:{end}"]


def test_a_token_in_a_draft_is_masked_before_the_file_is_written(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    body = f"Pushed with {TOKEN} to ACME Corp's mirror."
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay")], body=body, summary=f"token {TOKEN}")))
    memory = run(store, transcript(work, s), now).written[0]
    text = "\n".join(memory_files(store).values())
    assert TOKEN not in text and "[REDACTED]" in text and "[withheld]" in text
    assert TOKEN not in memory.summary


# --- a rebuild started meanwhile ------------------------------------------------


def test_a_rebuild_started_after_a_span_stops_the_next(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = session()
    path = transcript(work, s)
    settings = replace(SETTINGS, extract=replace(SETTINGS.extract, span_chars=1))
    claude_stub.queue(drafted(), drafted())
    outcomes = extract.extract_all(store, path, SCOPE, settings, lambda: now, force=True)
    first = next(outcomes)
    assert first.status == extract.NOTHING
    moved = watermark(store)
    state.start_rebuild(store.root, now)
    assert [o.status for o in outcomes] == [extract.REBUILDING]
    assert len(claude_stub.calls()) == 1 and watermark(store) == moved


def test_a_rebuild_started_during_a_spans_model_calls_leaves_it_unwritten(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay chatters")])))
    reconcile = extract.reconcile

    def rebuild_then_reconcile(
        store_: Store,
        span: extract.Span,
        session_: str,
        scope: tuple[str, ...],
        settings: config.Config,
        lessons: list[extract.Lesson],
        out: extract.Outcome,
        hide: Collection[int] = (),
        generation: int | None = None,
    ) -> list[tuple[Draft, extract.Plan]]:
        state.start_rebuild(store.root, now)
        return reconcile(store_, span, session_, scope, settings, lessons, out, hide, generation)

    monkeypatch.setattr(extract, "reconcile", rebuild_then_reconcile)
    out = run(store, path, now)
    assert (out.status, out.written) == (extract.REBUILDING, [])
    assert memory_files(store) == {} and watermark(store) is None


def test_a_rebuild_starting_between_the_mark_check_and_the_generation_read_leaves_the_span_unwritten(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay chatters")])))
    real = state.rebuilding
    checks: list[None] = []

    def rebuild_after_the_first_check(root: Path) -> state.Rebuild | None:
        found = real(root)
        if not checks:
            checks.append(None)
            state.start_rebuild(root, now)
        return found

    monkeypatch.setattr(state, "rebuilding", rebuild_after_the_first_check)
    out = run(store, path, now)
    assert (out.status, out.written) == (extract.REBUILDING, [])
    assert memory_files(store) == {} and watermark(store) is None


def test_a_rebuild_starting_as_a_span_writes_waits_for_the_write(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay chatters")])))
    real_write, real_one = extract.write, extract._write  # pyright: ignore[reportPrivateUsage]
    rebuild = threading.Thread(target=state.start_rebuild, args=(store.root, now))
    marked_at_write: list[bool] = []

    def rebuild_then_write(
        store_: Store, unit: str, planned: list[tuple[Draft, extract.Plan]], out: extract.Outcome, clock: extract.Clock
    ) -> None:
        # The rebuild gets its chance to start between the span's last check and its write.
        rebuild.start()
        rebuild.join(timeout=0.5)
        real_write(store_, unit, planned, out, clock)

    def noting_the_mark(store_: Store, draft_: Draft, plan: extract.Plan, at: datetime) -> Memory:
        marked_at_write.append(state.rebuilding(store_.root) is not None)
        return real_one(store_, draft_, plan, at)

    monkeypatch.setattr(extract, "write", rebuild_then_write)
    monkeypatch.setattr(extract, "_write", noting_the_mark)
    out = run(store, path, now)
    rebuild.join(timeout=5)
    assert not rebuild.is_alive() and state.rebuilding(store.root) is not None
    assert marked_at_write == [False]
    assert out.status == extract.EXTRACTED and len(out.written) == 1


def test_a_write_stamps_the_generation_its_span_started_with(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session()
    path = transcript(work, s)
    claude_stub.queue(drafted(lesson([uuid_of(s, "bilge relay chatters")])))
    started_with = state.generation(store.root)
    real = extract.reconcile

    def generation_moves_after_reconciling(
        store_: Store,
        span: extract.Span,
        session_: str,
        scope: tuple[str, ...],
        settings: config.Config,
        lessons: list[extract.Lesson],
        out: extract.Outcome,
        hide: Collection[int] = (),
        generation: int | None = None,
    ) -> list[tuple[Draft, extract.Plan]]:
        state.write_json(store.root / "state" / state.GENERATION_FILE, {"generation": started_with + 1})
        planned = real(store_, span, session_, scope, settings, lessons, out, hide, generation)
        state.write_json(store.root / "state" / state.GENERATION_FILE, {"generation": started_with})
        return planned

    monkeypatch.setattr(extract, "reconcile", generation_moves_after_reconciling)
    [memory] = run(store, path, now).written
    assert memory.source["generation"] == str(started_with)


# --- scopes of the repositories a span worked on -------------------------------

ADMIN = ("repo:example-org/admin", "dir:~/w/admin")
BOAT_OPS = ("repo:example-org/boat-ops", "dir:~/w/boat-ops")
CHART = ("repo:example-org/chart", "dir:~/w/chart")


@pytest.fixture
def home(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home holding the repos admin, boat-ops, chart and other, each with a remote."""
    home = work / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test Author")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")
    for name in ("admin", "boat-ops", "chart", "other"):
        (repo(home / "w" / name, origin=f"git@git.example:example-org/{name}.git") / "src").mkdir()
    return home


def worked(cwd: Path, *calls: tuple[str, dict[str, object]]) -> T:
    """The fixture's session, started in `cwd`, making the calls before its lesson."""
    s = T(cwd=str(cwd), session=SESSION)
    s.prompt("The bilge relay chatters whenever the pump starts")
    for name, inp in calls:
        s.tool(name, **inp)
    s.text("The relay coil has no flyback diode, so the GPIO resets when the coil releases.")
    return s


def extracted_scope(
    work: Path, store: Store, now: datetime, claude_stub: StubClaude, s: T, own: tuple[str, ...], **over: object
) -> tuple[str, ...]:
    claude_stub.queue(drafted(lesson([uuid_of(s, "flyback diode")], **over)))
    out = extract.extract(store, transcript(work, s), own, SETTINGS, lambda: now, force=True)
    return out.written[0].scope


def test_a_repo_the_span_edited_from_another_repos_session_is_kept(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = worked(home / "w" / "admin", ("Edit", {"file_path": str(home / "w" / "boat-ops" / "src" / "x.py")}))
    found = extracted_scope(work, store, now, claude_stub, s, ADMIN, scope=["repo:Example-Org/boat-ops", "tool:relay"])
    assert found == ("repo:example-org/boat-ops", "tool:relay")
    message = stdin(claude_stub.calls()[0])
    assert "The session's project: repo:example-org/admin, dir:~/w/admin\n" in message
    assert "Repositories the span worked in: repo:example-org/boat-ops, dir:~/w/boat-ops\n" in message


def test_a_lesson_from_a_session_with_no_scope_takes_the_repos_its_span_worked_in(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = worked(home, ("Bash", {"command": "git -C ~/w/boat-ops commit -am relay"}))
    assert extracted_scope(work, store, now, claude_stub, s, (), scope=[]) == BOAT_OPS
    message = stdin(claude_stub.calls()[0])
    assert "The session's project: none\n" in message


def test_a_repo_the_span_only_read_about_is_dropped_for_the_sessions_scope(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = worked(home / "w" / "admin", ("Read", {"file_path": str(home / "w" / "other" / "README.md")}))
    assert extracted_scope(work, store, now, claude_stub, s, ADMIN, scope=["repo:example-org/other"]) == ADMIN
    assert "Repositories the span worked in: none\n" in stdin(claude_stub.calls()[0])


@pytest.mark.parametrize(("output", "is_error", "found"), [("ok", None, (*ADMIN, *BOAT_OPS)), ("denied", True, ADMIN)])
def test_an_edit_whose_result_lands_in_the_next_span_counts_there_unless_denied(
    home: Path, now: datetime, output: str, is_error: bool | None, found: tuple[str, ...]
) -> None:
    s = T(cwd=str(home / "w" / "admin"), session=SESSION)
    s.prompt("Fit the diode across the relay coil")
    tid = s.call("Edit", file_path=str(home / "w" / "boat-ops" / "src" / "relay.py"))
    first = read(s, None, now)
    assert first.end == s.entries[-1]["uuid"]
    s.result(tid, output, is_error=is_error)
    s.text("Fitted a 1N4007 across the coil.")
    second = read(s, first.end, now)
    projects, skip = context.ProjectScopes(SETTINGS), SETTINGS.extract.skip_tools
    extract.touch(first, projects, skip)
    extract.touch(second, projects, skip)
    assert first.touched == ADMIN
    assert second.touched == found


def test_of_two_repos_the_span_worked_in_a_lesson_keeps_the_one_it_proposes(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = worked(
        home,
        ("Bash", {"command": "cd ~/w/boat-ops && make"}),
        ("Write", {"file_path": str(home / "w" / "chart" / "src" / "y.py")}),
    )
    assert extracted_scope(work, store, now, claude_stub, s, (), scope=["dir:~/w/chart"]) == ("dir:~/w/chart",)


def test_a_lesson_proposing_nothing_usable_in_a_session_with_a_scope_takes_the_sessions(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = worked(home / "w" / "admin", ("Bash", {"command": "cd ~/w/boat-ops && make"}))
    assert extracted_scope(work, store, now, claude_stub, s, ADMIN, scope=[]) == ADMIN


def test_a_tool_lesson_in_a_span_that_worked_elsewhere_trades_everywhere_for_the_sessions_and_spans_repos(
    home: Path, work: Path, store: Store, now: datetime, claude_stub: StubClaude
) -> None:
    s = T(cwd=str(home / "w" / "admin"), session=SESSION)
    s.prompt("Why does the relay chatter?")
    s.tool("Bash", command="cd ~/w/boat-ops && make")
    s.tool("WebFetch", "Relay coils need flyback diodes.", url="https://docs.example/relay")
    claude_stub.queue(drafted(lesson([uuid_of(s, "need flyback diodes")], scope=["everywhere"])))
    out = extract.extract(store, transcript(work, s), ADMIN, SETTINGS, lambda: now, force=True)
    memory = out.written[0]
    assert memory.source["provenance"] == "tool"
    assert memory.scope == (*ADMIN, *BOAT_OPS)
