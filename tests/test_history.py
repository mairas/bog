"""The history run: transcripts and older sessions extracted in time order, with the stub `claude` and a real store."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from bog import claude, cli, config, extract, failures, history, older, state
from bog.store.files import Memory
from bog.store.store import Draft, Store
from bog.transcripts import Entry, parse_time
from tests.conftest import StubClaude
from tests.eval.builder import T
from tests.test_context import repo

SID_A = "aaaaaaaa-1111-2222-3333-444444444444"
SID_B = "bbbbbbbb-1111-2222-3333-444444444444"
SID_SDK = "cccccccc-1111-2222-3333-444444444444"
OLDER_SID = "older-0001"
# One span per turn, so a session holds several units.
SETTINGS = config.Config(extract=config.Extract(span_chars=1))
QUOTA_REPLY: dict[str, object] = {"result": "usage limit reached", "is_error": True, "exit": 1}
NO_LESSONS = json.dumps({"lessons": []})
MOVED_SCOPE = "dir:~/w/boat-ops"


class Session(T):
    """Entry uuids prefixed with the session's, so no two sessions share one."""

    def base(self, kind: str) -> Entry:
        e = super().base(kind)
        e["uuid"] = f"{self.session[:8]}-{e['uuid']}"
        return e


@pytest.fixture
def home(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = work / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    return path


@pytest.fixture
def store(work: Path) -> Iterator[Store]:
    with Store(work / "store", (re.compile("(?i)acme corp"),)) as s:
        yield s


@pytest.fixture
def projects(work: Path) -> Path:
    return work / "projects"


def session(home: Path, sid: str, start: str, entrypoint: str = "cli", place: str = "w/boat-ops") -> Session:
    return Session(cwd=str(home / place), entrypoint=entrypoint, session=sid, start=parse_time(start))


def save(projects: Path, s: T) -> Path:
    return s.write(projects / "-home-w-boat-ops" / f"{s.session}.jsonl")


def uuid_of(s: T, text: str) -> str:
    for e in s.entries:
        if text in json.dumps(e):
            return cast(str, e["uuid"])
    raise AssertionError(f"no entry holds {text!r}")


def lesson(title: str, cites: list[str]) -> dict[str, object]:
    return {"kind": "learning", "title": title, "summary": title, "body": "", "scope": [], "tags": [], "cites": cites}


def drafted(*lessons: dict[str, object]) -> str:
    return json.dumps({"lessons": list(lessons)})


def verdict(name: str, *ids: int) -> str:
    return json.dumps({"verdict": name, "ids": [f"bog:{i}" for i in ids]})


@pytest.fixture
def fixture(home: Path, projects: Path, work: Path) -> Fixture:
    return Fixture(home, projects, work)


class Fixture:
    """Two transcripts and an older session, interleaved in time:
    A1 (09:00), the older session (09:30), B1 (10:00), A2 (11:00)."""

    def __init__(self, home: Path, projects: Path, work: Path) -> None:
        self.a = session(home, SID_A, "2026-03-02T09:00:00Z")
        self.a.prompt("alpha-one: the anchor drags in soft mud")
        self.a.text("A heavier anchor holds.")
        self.a.clock += timedelta(hours=2)
        self.a.prompt("alpha-two: thanks")
        self.a.text("Glad to help.")
        save(projects, self.a)
        self.b = session(home, SID_B, "2026-03-02T10:00:00Z")
        self.b.prompt("bravo-one: the halyard chafes at the sheave")
        self.b.text("Replace the sheave.")
        save(projects, self.b)
        self.older = work / "older.jsonl"
        entries = [
            {"id": "o1", "at": "2026-03-02T09:30:00Z", "role": "user", "text": "older-one: the bilge pump clogs"}
        ]
        line = {"session": OLDER_SID, "scope": ["repo:example-org/boat-ops"], "entries": entries}
        self.older.write_text(json.dumps(line) + "\n")

    @property
    def a1(self) -> str:
        return uuid_of(self.a, "alpha-one")

    @property
    def a1_end(self) -> str:
        return uuid_of(self.a, "heavier anchor")

    @property
    def a_end(self) -> str:
        return cast(str, self.a.entries[-1]["uuid"])

    @property
    def b_end(self) -> str:
        return cast(str, self.b.entries[-1]["uuid"])

    def replies(self, **over: str | dict[str, object]) -> list[tuple[str, str | dict[str, object]]]:
        found: dict[str, str | dict[str, object]] = {
            "alpha-one": drafted(lesson("Anchors drag", [self.a1])),
            "older-one": drafted(lesson("Bilge clogs", ["o1"])),
            "bravo-one": drafted(lesson("Halyards chafe", [uuid_of(self.b, "bravo-one")])),
            "alpha-two": NO_LESSONS,
        }
        found.update(over)
        return list(found.items())


def run(
    store: Store,
    projects: Path,
    now: datetime,
    *,
    older_file: Path | None = None,
    settings: config.Config = SETTINGS,
    workers: int = history.DEFAULT_WORKERS,
    max_units: int | None = None,
    dry_run: bool = False,
    rebuild: bool = False,
) -> int:
    return history.run(
        store,
        settings,
        lambda: now,
        projects=projects,
        older_file=older_file,
        workers=workers,
        max_units=max_units,
        dry_run=dry_run,
        rebuild=rebuild,
    )


def extracted(store: Store) -> list[Memory]:
    return sorted((m for m in store.memories() if m.layer == "extracted"), key=lambda m: m.id)


def drafts_made(claude_stub: StubClaude) -> list[str]:
    """The draft calls, by the unit text their stdin holds."""
    found: list[str] = []
    for call in claude_stub.calls():
        stdin = cast(str, call["stdin"])
        found += [k for k in ("alpha-one", "older-one", "bravo-one", "alpha-two") if k in stdin and "<span" in stdin]
    return found


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file's bytes and time, but SQLite's shared-memory index, which a read touches."""
    files = (p for p in root.rglob("*") if p.is_file() and not p.name.endswith("-shm"))
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in files}


# --- the happy path -----------------------------------------------------------


def test_units_of_both_sources_are_written_in_time_order(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 0
    memories = extracted(store)
    assert [m.title for m in memories] == ["Anchors drag", "Bilge clogs", "Halyards chafe"]
    assert [m.created for m in memories] == sorted(m.created for m in memories)
    assert memories[1].created == parse_time("2026-03-02T09:30:00Z")
    assert (memories[1].source["session"], memories[1].source["span_end"]) == (OLDER_SID, "o1")
    assert memories[1].scope == ("repo:example-org/boat-ops",)
    # The zero-lesson span moves its session's watermark too.
    assert state.load_span(store.root, SID_A).through == fixture.a_end
    assert state.load_span(store.root, SID_B).through == fixture.b_end
    assert sorted(drafts_made(claude_stub)) == ["alpha-one", "alpha-two", "bravo-one", "older-one"]


def test_a_rerun_after_a_full_run_does_nothing(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now, older_file=fixture.older)
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert claude_stub.calls() == [] and len(extracted(store)) == 3


def test_as_of_a_time_between_two_units_only_the_first_is_found(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now, older_file=fixture.older)
    between = parse_time("2026-03-02T09:15:00Z")
    assert [h.memory.title for h in store.search("anchors", at=between)] == ["Anchors drag"]
    assert store.search("bilge", at=between) == []
    assert [h.memory.title for h in store.search("bilge")] == ["Bilge clogs"]


@pytest.mark.parametrize("reply", ["supersedes", "duplicate"])
def test_a_span_repeating_an_imported_memory_never_supersedes_it(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude, reply: str
) -> None:
    imported = store.save(
        Draft(
            "learning",
            "Anchors drag in mud",
            "A heavier anchor holds in soft mud",
            created=parse_time("2026-03-01T09:00:00Z"),
            source={"type": "imported"},
        ),
        now,
    )
    claude_stub.queue_keyed(("<draft>", verdict(reply, imported.id)), *fixture.replies())
    assert run(store, projects, now) == 0
    assert store.head(imported.id).id == imported.id
    repeats = [m for m in extracted(store) if m.title == "Anchors drag"]
    if reply == "duplicate":
        assert repeats == []
    else:
        assert [m.contradicts for m in repeats] == [(imported.id,)]


# --- resuming -----------------------------------------------------------------


def test_a_run_capped_by_max_units_resumes_at_the_next_unit(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older, max_units=2) == 0
    assert [m.title for m in extracted(store)] == ["Anchors drag", "Bilge clogs"]
    assert "max-units" in capsys.readouterr().out
    assert state.load_span(store.root, SID_A).through == fixture.a1_end
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert sorted(drafts_made(claude_stub)) == ["alpha-two", "bravo-one"]
    assert [m.title for m in extracted(store)] == ["Anchors drag", "Bilge clogs", "Halyards chafe"]


def test_an_older_unit_done_is_recorded_and_not_extracted_again(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects / "none", now, older_file=fixture.older)
    lines = (store.root / "state" / history.DONE_FILE).read_text().splitlines()
    assert [json.loads(line) for line in lines] == [{"session": OLDER_SID, "end": "o1"}]
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects / "none", now, older_file=fixture.older) == 0
    assert claude_stub.calls() == [] and len(extracted(store)) == 1


def test_an_older_unit_the_store_holds_is_done_without_the_done_file(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects / "none", now, older_file=fixture.older)
    # A crash between the writes and the done file leaves the unit unrecorded.
    (store.root / "state" / history.DONE_FILE).unlink()
    claude_stub.queue_keyed(("<draft>", verdict("new")), *fixture.replies())
    assert run(store, projects / "none", now, older_file=fixture.older) == 0
    assert claude_stub.calls() == [] and len(extracted(store)) == 1


def test_a_transcript_span_the_store_already_holds_moves_the_watermark_without_a_call(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now)
    # A crash between the writes and the watermark leaves the watermark behind.
    state.save_span(store.root, SID_B, state.SpanState())
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now) == 0
    assert claude_stub.calls() == []
    assert state.load_span(store.root, SID_B).through == fixture.b_end
    assert len(extracted(store)) == 2


# --- aborts and failures ------------------------------------------------------


def test_a_quota_abort_stops_the_run_pauses_and_a_rerun_refuses(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_stub.queue_keyed(*fixture.replies(**{"bravo-one": QUOTA_REPLY}))
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert [m.title for m in extracted(store)] == ["Anchors drag", "Bilge clogs"]
    assert state.load_span(store.root, SID_A).through == fixture.a1_end
    assert state.load_span(store.root, SID_B).through is None
    until = failures.paused_until(store.root, now)
    assert until is not None
    err = capsys.readouterr().err
    assert "quota" in err and f"{OLDER_SID} through o1" in err
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert claude_stub.calls() == []
    assert f"paused until {until.isoformat()}" in capsys.readouterr().err
    assert history.RUN_UNIT in [f.unit for f in failures.outstanding(store.root)]
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, until + timedelta(seconds=1), older_file=fixture.older) == 0
    assert history.RUN_UNIT not in [f.unit for f in failures.outstanding(store.root)]


def test_a_failed_unit_is_reported_and_its_session_waits_while_the_run_goes_on(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_stub.queue_keyed(*fixture.replies(**{"alpha-one": "not json"}))
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert [m.title for m in extracted(store)] == ["Bilge clogs", "Halyards chafe"]
    a = state.load_span(store.root, SID_A)
    assert (a.through, a.attempts) == (None, 1)
    # Its draft may have run ahead, but the unit is not settled.
    assert fixture.a_end not in capsys.readouterr().out
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert sorted(drafts_made(claude_stub)) == ["alpha-one", "alpha-two"]
    assert state.load_span(store.root, SID_A).through == fixture.a_end


def timing_out_on(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model calls whose message holds `text` time out; the rest reach the stub."""
    ask = claude.ask

    def asking(system: str, message: str, *args: object, **kwargs: object) -> object:
        if text in message:
            raise claude.Abort(claude.TIMEOUT, "model call timed out after 600 s")
        return ask(system, message, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(claude, "ask", asking)


def test_an_older_unit_that_times_out_fails_without_stopping_the_run(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timing_out_on("older-one", monkeypatch)
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert [m.title for m in extracted(store)] == ["Anchors drag", "Halyards chafe"]
    assert failures.paused_until(store.root, now) is None
    assert not (store.root / "state" / history.DONE_FILE).exists()


def test_a_transcript_units_first_timeout_stops_the_run(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timing_out_on("bravo-one", monkeypatch)
    claude_stub.queue_keyed(*fixture.replies())
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert [m.title for m in extracted(store)] == ["Anchors drag", "Bilge clogs"]
    assert state.load_span(store.root, SID_B).timeouts == 1
    assert failures.paused_until(store.root, now) is not None


def test_a_malformed_older_line_stops_before_any_call(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    fixture.older.write_text(fixture.older.read_text() + '{"session": "x", "scope": [], "entries": [{}]}\n')
    claude_stub.queue_keyed(*fixture.replies())
    before = snapshot(store.root)
    with pytest.raises(older.OlderFileError, match="line 2"):
        run(store, projects, now, older_file=fixture.older)
    assert claude_stub.calls() == [] and snapshot(store.root) == before


# --- parallel drafts ----------------------------------------------------------


def test_drafts_run_ahead_but_reconciles_and_writes_keep_unit_order(
    home: Path, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    # Every lesson finds this one, so every unit makes a reconcile call.
    store.save(
        Draft(
            "learning",
            "Windlass notes",
            "windlass",
            created=parse_time("2026-03-01T09:00:00Z"),
            source={"type": "explicit"},
        ),
        now,
    )
    s = session(home, SID_A, "2026-03-02T09:00:00Z")
    replies: list[tuple[str, str | dict[str, object]]] = []
    for n in range(1, 5):
        s.prompt(f"unit-{n}: the windlass slips")
        s.text("Noted.")
        s.clock += timedelta(hours=1)
        reply = drafted(lesson(f"Windlass lesson{n}", [uuid_of(s, f"unit-{n}")]))
        # The first unit's draft finishes last.
        replies.append((f"unit-{n}:", {"result": reply, "sleep": 0.6} if n == 1 else reply))
        replies.append((f"lesson{n}", verdict("new")))
    save(projects, s)
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, workers=4) == 0
    calls = [cast(str, c["stdin"]) for c in claude_stub.calls()]
    reconciles = [i for i, stdin in enumerate(calls) if stdin.startswith("<draft>")]
    order = [int(m[1]) for i in reconciles if (m := re.search(r"title: Windlass lesson(\d)", calls[i]))]
    assert order == [1, 2, 3, 4]
    later_drafts = [i for i, stdin in enumerate(calls) if "unit-4:" in stdin and "<span" in stdin]
    assert later_drafts[0] < reconciles[0]
    memories = extracted(store)
    assert [m.title for m in memories] == [f"Windlass lesson{n}" for n in range(1, 5)]
    assert [m.created for m in memories] == sorted(m.created for m in memories)


# --- which sessions count, and their scope ------------------------------------


def test_a_non_interactive_transcript_is_excluded_and_counted(
    fixture: Fixture,
    home: Path,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sdk = session(home, SID_SDK, "2026-03-02T09:10:00Z", entrypoint="sdk-cli")
    sdk.prompt("sdk-run: lint the repo")
    sdk.text("Done.")
    save(projects, sdk)
    run(store, projects, now, dry_run=True)
    assert "non-interactive-entrypoint 1" in capsys.readouterr().out
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now)
    assert all("sdk-run" not in cast(str, c["stdin"]) for c in claude_stub.calls())
    assert state.load_span(store.root, SID_SDK).through is None


def test_a_moved_directory_gives_its_recorded_dir_scope(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now)
    assert {m.scope for m in extracted(store)} == {(MOVED_SCOPE,)}
    assert MOVED_SCOPE in cast(str, claude_stub.calls()[0]["stdin"])


def test_an_existing_directory_keeps_its_own_scope(
    home: Path, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    (home / "w" / "present").mkdir(parents=True)
    s = session(home, SID_A, "2026-03-02T09:00:00Z", place="w/present")
    s.prompt("alpha-one: the anchor drags in soft mud")
    s.text("A heavier anchor holds.")
    save(projects, s)
    claude_stub.queue_keyed(("alpha-one", drafted(lesson("Anchors drag", [uuid_of(s, "alpha-one")]))))
    run(store, projects, now)
    assert [m.scope for m in extracted(store)] == [("dir:~/w/present",)]


def test_an_older_session_with_a_transcript_is_left_to_the_transcript(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    line = {
        "session": SID_A,
        "scope": [],
        "entries": [{"id": "x1", "at": "2026-03-02T08:00:00Z", "role": "user", "text": "hi"}],
    }
    fixture.older.write_text(json.dumps(line) + "\n")
    run(store, projects, now, older_file=fixture.older, dry_run=True)
    out = capsys.readouterr().out
    assert "older sessions excluded: has-a-transcript 1" in out


# --- the dry run --------------------------------------------------------------


def test_a_dry_run_counts_each_source_and_writes_nothing(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    before = snapshot(store.root)
    assert run(store, projects, now, older_file=fixture.older, dry_run=True) == 0
    assert claude_stub.calls() == [] and snapshot(store.root) == before
    out = capsys.readouterr().out
    assert "transcripts: 3 pending, 0 done, 2 sessions, 2026-03-02T09:00:20+00:00 to 2026-03-02T11:00:40+00:00" in out
    assert "older sessions: 1 pending, 0 done, 1 session, 2026-03-02T09:30:00+00:00 to 2026-03-02T09:30:00+00:00" in out
    assert "transcripts: 0 prompts off the read chain, in 0 files" in out


def test_a_dry_run_after_a_capped_run_counts_the_done_units(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now, older_file=fixture.older, max_units=2)
    capsys.readouterr()
    run(store, projects, now, older_file=fixture.older, dry_run=True)
    out = capsys.readouterr().out
    assert "transcripts: 2 pending, 1 done, 2 sessions" in out
    assert "older sessions: 0 pending, 1 done, 0 sessions" in out


def test_a_dry_run_counts_prompts_the_chain_reader_drops(
    home: Path, store: Store, projects: Path, now: datetime, capsys: pytest.CaptureFixture[str]
) -> None:
    s = session(home, SID_A, "2026-03-02T09:00:00Z")
    s.prompt("first try")
    s.text("ok")
    s.rewind(None)
    s.prompt("second try")
    s.text("ok")
    save(projects, s)
    run(store, projects, now, dry_run=True)
    assert "transcripts: 1 prompts off the read chain, in 1 files" in capsys.readouterr().out


def test_a_dry_run_works_while_paused(
    fixture: Fixture, store: Store, projects: Path, now: datetime, capsys: pytest.CaptureFixture[str]
) -> None:
    failures.pause(store.root, now, "usage limit reached")
    assert run(store, projects, now, dry_run=True) == 0
    assert "paused until" in capsys.readouterr().out


# --- the command --------------------------------------------------------------


def test_the_command_runs_a_dry_run(
    fixture: Fixture, work: Path, projects: Path, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--root", str(work / "store"), "extract-history", "--projects", str(projects)]
    assert cli.main([*argv, "--older", str(fixture.older), "--dry-run"]) == 0
    # The default span size holds each session in one span.
    assert "transcripts: 2 pending" in capsys.readouterr().out
    assert claude_stub.calls() == []


def test_the_command_names_a_malformed_older_line(
    fixture: Fixture, work: Path, projects: Path, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture.older.write_text("{}\n")
    argv = [
        "--root",
        str(work / "store"),
        "extract-history",
        "--projects",
        str(projects),
        "--older",
        str(fixture.older),
    ]
    assert cli.main(argv) == 1
    assert "line 1" in capsys.readouterr().err
    assert claude_stub.calls() == []


# --- the rebuild --------------------------------------------------------------

GONE_SID = "dddddddd-1111-2222-3333-444444444444"
EARLY = parse_time("2026-03-01T09:00:00Z")
# Every lesson and memory shares the word, so every reconcile sees every memory it may.
FIRST = {"alpha-one": "Mooring anchors drag", "older-one": "Mooring bilge clogs", "bravo-one": "Mooring halyards chafe"}
SECOND = {"alpha-one": "Mooring anchor holds", "older-one": "Mooring pump clogs", "bravo-one": "Mooring sheave wears"}


def generation_replies(fixture: Fixture, titles: dict[str, str]) -> list[tuple[str, str | dict[str, object]]]:
    cites = {
        "alpha-one": fixture.a1,
        "alpha-two": uuid_of(fixture.a, "alpha-two"),
        "older-one": "o1",
        "bravo-one": uuid_of(fixture.b, "bravo-one"),
    }
    over = {k: drafted(lesson(title, [cites[k]])) for k, title in titles.items()}
    return [("<draft>", verdict("new")), *fixture.replies(**over)]


@dataclass
class Layers:
    """The store before a rebuild: the first generation, a superseded lesson
    among it, a lesson of a session whose transcript is gone, and an
    explicit, an imported and a summary memory."""

    first: list[Memory]
    superseded: Memory
    kept: Memory
    others: list[Memory]

    @property
    def retired(self) -> list[Memory]:
        return [*self.first, self.superseded]


def first_generation(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    titles: dict[str, str] = FIRST,
) -> Layers:
    others = [
        store.save(Draft("learning", "Mooring explicit note", "lines", created=EARLY), now),
        store.save(
            Draft("learning", "Mooring imported note", "lines", created=EARLY, source={"type": "imported"}), now
        ),
        store.save(
            Draft(
                "summary",
                "Mooring session summary",
                "lines",
                created=EARLY,
                source={"type": "summary", "session": SID_A, "through": fixture.a_end},
            ),
            now,
        ),
    ]
    kept = store.save(
        Draft(
            "learning",
            "Mooring lines stretch",
            "lines",
            created=EARLY,
            source={"type": "extracted", "session": GONE_SID, "span_end": "gone-1", "generation": "1"},
        ),
        now,
    )
    claude_stub.queue_keyed(*generation_replies(fixture, titles))
    assert run(store, projects, now, older_file=fixture.older) == 0
    first = [m for m in extracted(store) if m.id != kept.id]
    anchors = next(m for m in first if m.title == FIRST["alpha-one"])
    source = dict(anchors.source)
    head = store.supersede(
        anchors.id,
        Draft("learning", "Mooring anchors drag in mud", "mud", created=anchors.created, source=source),
        now,
    )
    first = [head if m.id == anchors.id else m for m in first]
    superseded = store.get(anchors.id)
    assert superseded is not None
    return Layers(first, superseded, kept, others)


def files(root: Path, memories: list[Memory]) -> dict[int, bytes]:
    found = {m.id: next(root.glob(f"*/*/{m.id}-*.md")) for m in memories}
    return {i: p.read_bytes() for i, p in found.items()}


def reconciles(claude_stub: StubClaude) -> list[str]:
    return [stdin for c in claude_stub.calls() if (stdin := cast(str, c["stdin"])).startswith("<draft>")]


def test_a_rebuild_writes_a_new_generation_and_retires_the_one_before(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    before = files(store.root, [*layers.others, *layers.retired])
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older, rebuild=True) == 0
    new = [m for m in extracted(store) if m.id != layers.kept.id]
    assert [m.title for m in new] == [SECOND[k] for k in ("alpha-one", "older-one", "bravo-one")]
    assert {m.source["generation"] for m in new} == {"2"}
    assert min(m.id for m in new) > max(m.id for m in [*layers.retired, *layers.others, layers.kept])
    for memory in layers.retired:
        assert store.get(memory.id) is None
        assert [p.parent for p in store.root.glob(f"*/*/{memory.id}-*.md")] == [store.root / "retired" / memory.kind]
    assert files(store.root, layers.retired) == {m.id: before[m.id] for m in layers.retired}
    assert files(store.root, layers.others) == {m.id: before[m.id] for m in layers.others}
    assert store.head(layers.kept.id) == layers.kept
    assert state.generation(store.root) == 2 and state.rebuilding(store.root) is None
    out = capsys.readouterr().out
    assert "rebuild: generation 2 started" in out
    assert "rebuild: retired 4, kept 1 whose source is gone" in out
    assert "rebuild: generation 2 finished" in out


def test_retired_memories_leave_every_read_and_the_id_counter_stays_above_them(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True)
    retired = {m.id for m in layers.retired}
    assert retired.isdisjoint(h.memory.id for h in store.search("mooring", limit=50))
    assert retired.isdisjoint(m.id for m in store.memories())
    assert retired.isdisjoint(m.id for m in store.history("learning"))
    held = len(store.memories())
    assert (store.status().memories, store.reindex()) == (held, held)
    assert retired.isdisjoint(h.memory.id for h in store.search("mooring", limit=50))
    on_disk = [int(p.name.split("-")[0]) for p in store.root.glob("*/*/*.md")]
    assert int((store.root / "state" / "counter").read_text()) > max(on_disk)


def test_reconcile_in_a_rebuild_sees_every_memory_but_the_generation_it_replaces(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True)
    seen = "\n".join(reconciles(claude_stub))
    assert reconciles(claude_stub)
    for memory in layers.retired:
        assert f"bog:{memory.id} " not in seen
    for memory in [*layers.others, layers.kept]:
        assert f"bog:{memory.id} " in seen


def test_a_rebuild_without_the_older_file_keeps_the_older_lessons(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    bilge = next(m for m in layers.first if m.title == FIRST["older-one"])
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, rebuild=True) == 0
    assert store.head(bilge.id) == bilge and bilge.source["generation"] == "1"
    assert "rebuild: retired 3, kept 2 whose source is gone" in capsys.readouterr().out


@pytest.mark.parametrize("again", [False, True])
def test_a_capped_rebuild_continues_at_its_generation(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
    again: bool,
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=2) == 0
    assert state.rebuilding(store.root) is not None
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older, rebuild=again) == 0
    assert sorted(drafts_made(claude_stub)) == ["alpha-two", "bravo-one"]
    out = capsys.readouterr().out
    assert "rebuild: generation 2 continuing" in out and "rebuild: generation 2 finished" in out
    assert state.generation(store.root) == 2 and state.rebuilding(store.root) is None
    new = [m for m in extracted(store) if m.id != layers.kept.id]
    assert sorted(m.title for m in new) == sorted(SECOND.values())
    assert all(store.get(m.id) is None for m in layers.retired)


def test_a_crash_before_a_session_is_retired_is_finished_by_the_next_run(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)

    def crash(self: Store, memory_ids: object) -> int:
        raise RuntimeError("killed")

    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    # A context of its own: undoing the whole monkeypatch would take the stub off PATH too.
    with monkeypatch.context() as patched, pytest.raises(RuntimeError, match="killed"):
        patched.setattr(Store, "retire", crash)
        run(store, projects, now, older_file=fixture.older, rebuild=True)
    # The first unit and the older session's only one were written before its retire.
    assert len([m for m in extracted(store) if m.source.get("generation") == "2"]) == 2
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert len([m for m in extracted(store) if m.source.get("generation") == "2"]) == 3
    assert all(store.get(m.id) is None for m in layers.retired)
    assert state.rebuilding(store.root) is None


def test_a_quota_abort_in_a_rebuild_pauses_and_the_resumed_run_keeps_the_generation(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    replies = generation_replies(fixture, SECOND)
    claude_stub.queue_keyed(*[(k, QUOTA_REPLY if k == "bravo-one" else r) for k, r in replies])
    assert run(store, projects, now, older_file=fixture.older, rebuild=True) == 1
    until = failures.paused_until(store.root, now)
    assert until is not None
    assert state.rebuilding(store.root) == state.Rebuild(2, now, (OLDER_SID,))
    halyards = next(m for m in layers.first if m.title == FIRST["bravo-one"])
    assert store.head(halyards.id) == halyards
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, until + timedelta(seconds=1), older_file=fixture.older) == 0
    assert state.generation(store.root) == 2 and state.rebuilding(store.root) is None
    assert store.get(halyards.id) is None


def test_a_rebuild_refuses_to_start_while_paused(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    failures.pause(store.root, now, "usage limit reached")
    assert run(store, projects, now, rebuild=True) == 1
    assert state.generation(store.root) == 1 and state.rebuilding(store.root) is None
    assert claude_stub.calls() == []


def test_a_failed_unit_holds_its_session_and_the_rebuild_open(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    replies = generation_replies(fixture, SECOND)
    claude_stub.queue_keyed(*[(k, "not json" if k == "alpha-one" else r) for k, r in replies])
    assert run(store, projects, now, older_file=fixture.older, rebuild=True) == 1
    assert SID_A in [f.unit for f in failures.outstanding(store.root)]
    anchors = next(m for m in layers.first if m.source["session"] == SID_A)
    assert store.head(anchors.id) == anchors
    assert state.rebuilding(store.root) is not None
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert sorted(drafts_made(claude_stub)) == ["alpha-one", "alpha-two"]
    assert store.get(anchors.id) is None and state.rebuilding(store.root) is None
    assert SID_A not in [f.unit for f in failures.outstanding(store.root)]


def test_a_rebuild_moves_a_watermark_behind_it_and_never_one_ahead(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    state.save_span(store.root, SID_A, state.SpanState(through=fixture.a_end))
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, rebuild=True, max_units=1) == 0
    assert state.load_span(store.root, SID_A).through == fixture.a_end
    assert state.load_span(store.root, SID_B).through is None
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now) == 0
    assert state.load_span(store.root, SID_B).through == fixture.b_end
    assert state.load_span(store.root, SID_A).through == fixture.a_end
    # A live run after the rebuild finds nothing left.
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now) == 0 and claude_stub.calls() == []


def test_a_rebuild_dry_run_changes_nothing_and_counts_what_it_would_do(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first_generation(fixture, store, projects, now, claude_stub)
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    before = snapshot(store.root)
    assert run(store, projects, now, older_file=fixture.older, rebuild=True, dry_run=True) == 0
    assert claude_stub.calls() == [] and snapshot(store.root) == before
    out = capsys.readouterr().out
    assert "rebuild: generation 2 would start" in out
    assert "transcripts: 3 pending, 0 done, 2 sessions" in out
    assert "older sessions: 1 pending, 0 done, 1 session" in out
    assert "rebuild: would retire 4, keep 1 whose source is gone" in out


def test_a_dry_run_during_a_rebuild_counts_what_is_left(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=2)
    capsys.readouterr()
    before = snapshot(store.root)
    assert run(store, projects, now, older_file=fixture.older, dry_run=True) == 0
    assert snapshot(store.root) == before
    out = capsys.readouterr().out
    assert "rebuild: generation 2 in progress" in out
    assert "transcripts: 2 pending, 1 done, 2 sessions" in out
    assert "older sessions: 0 pending, 1 done, 0 sessions" in out
    # The older session is retired; the transcripts' three lessons wait for their sessions.
    assert "rebuild: would retire 3, keep 1 whose source is gone" in out


def test_a_rebuild_of_an_empty_history_finishes_at_once(
    store: Store, projects: Path, now: datetime, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(store, projects, now, rebuild=True) == 0
    out = capsys.readouterr().out
    assert "rebuild: generation 2 started" in out and "rebuild: generation 2 finished" in out
    assert state.rebuilding(store.root) is None and claude_stub.calls() == []


def test_the_command_runs_a_rebuild_dry_run(
    fixture: Fixture, work: Path, projects: Path, claude_stub: StubClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--root", str(work / "store"), "extract-history", "--projects", str(projects), "--rebuild", "--dry-run"]
    assert cli.main(argv) == 0
    assert "rebuild: generation 2 would start" in capsys.readouterr().out
    assert claude_stub.calls() == [] and not (work / "store" / "state" / state.REBUILD_FILE).exists()


# --- the rebuild's plan -------------------------------------------------------


def test_a_rebuild_planned_with_older_sessions_refuses_to_go_on_without_them(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=1)
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now) == 1
    assert claude_stub.calls() == []
    assert f"--older file holding {OLDER_SID}" in capsys.readouterr().err
    assert state.rebuilding(store.root) is not None
    bilge = next(m for m in layers.first if m.title == FIRST["older-one"])
    assert store.head(bilge.id) == bilge


def test_a_turn_added_during_a_rebuild_is_left_to_the_plain_run(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    # One span per session: a later turn would move the span's end.
    settings = config.Config()
    claude_stub.queue_keyed(*fixture.replies())
    run(store, projects, now, older_file=fixture.older, settings=settings)
    claude_stub.queue_keyed(("<draft>", verdict("new")), *fixture.replies())
    run(store, projects, now, older_file=fixture.older, settings=settings, rebuild=True, max_units=2)
    second = [m.title for m in extracted(store) if m.source["generation"] == "2"]
    assert second == ["Bilge clogs", "Halyards chafe"]
    b_end = fixture.b_end
    fixture.b.clock += timedelta(hours=3)
    fixture.b.prompt("bravo-two: the winch grinds")
    fixture.b.text("Grease the winch.")
    save(projects, fixture.b)
    replies = [("<draft>", verdict("new")), *fixture.replies()]
    replies.insert(1, ("bravo-two", drafted(lesson("Winches grind", [uuid_of(fixture.b, "bravo-two")]))))
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, older_file=fixture.older, settings=settings) == 0
    assert state.rebuilding(store.root) is None
    stdins = [cast(str, c["stdin"]) for c in claude_stub.calls() if "<span" in cast(str, c["stdin"])]
    assert len(stdins) == 1 and "alpha-one" in stdins[0]
    assert [m.title for m in extracted(store) if m.title == "Halyards chafe"] == ["Halyards chafe"]
    assert state.load_span(store.root, SID_B).through == b_end
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, older_file=fixture.older, settings=settings) == 0
    assert "Winches grind" in [m.title for m in extracted(store)]


def drop(how: str, fixture: Fixture, projects: Path) -> str:
    """Take session A out of the rebuild; the reason the run gives."""
    path = next(projects.glob(f"*/{SID_A}.jsonl"))
    if how == "excluded":
        path.write_text(path.read_text().replace('"entrypoint": "cli"', '"entrypoint": "sdk-cli"'))
        return "its transcript is excluded: non-interactive-entrypoint"
    if how == "rewritten":
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[: next(i for i, line in enumerate(lines) if fixture.a1_end in line) + 1]))
        return "its transcript no longer holds the entry the rebuild planned to end at"
    path.unlink()
    return "its transcript is gone"


@pytest.mark.parametrize("how", ["gone", "excluded", "rewritten"])
def test_a_transcript_dropped_part_way_keeps_what_the_rebuild_did_not_redo(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
    how: str,
) -> None:
    layers = first_generation(
        fixture, store, projects, now, claude_stub, {**FIRST, "alpha-two": "Mooring thanks noted"}
    )
    thanks = next(m for m in layers.first if m.title == "Mooring thanks noted")
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=1)
    written = [m for m in extracted(store) if m.source["generation"] == "2"]
    assert [m.source["session"] for m in written] == [SID_A]
    reason = drop(how, fixture, projects)
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0
    # The redone span's lessons replace the earlier ones; the span not redone keeps its own.
    assert store.head(written[0].id) == written[0]
    assert all(store.get(m.id) is None for m in layers.retired if m.source["span_end"] == fixture.a1_end)
    assert store.head(thanks.id) == thanks
    out = capsys.readouterr().out
    assert f"rebuild: dropped {SID_A}: {reason}" in out
    assert "rebuild: retired 4, kept 2 whose source is gone" in out
    assert "rebuild: generation 2 finished" in out
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0 and claude_stub.calls() == []


def test_a_transcript_dropped_after_a_unit_with_no_lessons_retires_what_it_redid(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(
        fixture, store, projects, now, claude_stub, {**FIRST, "alpha-two": "Mooring thanks noted"}
    )
    thanks = next(m for m in layers.first if m.title == "Mooring thanks noted")
    replies = [(k, NO_LESSONS if k == "alpha-one" else r) for k, r in generation_replies(fixture, SECOND)]
    claude_stub.queue_keyed(*replies)
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=1)
    # Only the done file knows the unit was redone: it wrote no memory.
    assert [m for m in extracted(store) if m.source["generation"] == "2"] == []
    drop("gone", fixture, projects)
    capsys.readouterr()
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert all(store.get(m.id) is None for m in layers.retired if m.source["span_end"] == fixture.a1_end)
    assert store.head(thanks.id) == thanks
    assert "rebuild: retired 4, kept 2 whose source is gone" in capsys.readouterr().out


def test_a_transcript_deleted_after_its_rebuild_finished_keeps_its_new_lessons(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=3)
    halyards = next(m for m in layers.first if m.source["session"] == SID_B)
    assert store.get(halyards.id) is None
    next(projects.glob(f"*/{SID_B}.jsonl")).unlink()
    capsys.readouterr()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert [m.title for m in extracted(store) if m.source["session"] == SID_B] == [SECOND["bravo-one"]]
    out = capsys.readouterr().out
    assert f"rebuild: dropped {SID_B}: its transcript is gone" in out
    assert "rebuild: retired 2, kept 1 whose source is gone" in out


def test_a_kept_memory_superseded_by_a_dropped_sessions_lesson_stays_reachable(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    replies = generation_replies(fixture, SECOND)
    claude_stub.queue_keyed((f"title: {SECOND['alpha-one']}", verdict("supersedes", layers.kept.id)), *replies)
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=1)
    successor = store.head(layers.kept.id)
    assert successor.title == SECOND["alpha-one"]
    drop("gone", fixture, projects)
    claude_stub.queue_keyed(*replies)
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert store.head(layers.kept.id) == successor
    assert successor.id in [m.id for m in store.memories()]


def test_a_rebuild_unit_the_store_holds_is_done_without_the_done_file(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    first_generation(fixture, store, projects, now, claude_stub)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    run(store, projects, now, older_file=fixture.older, rebuild=True, max_units=2)
    # A stop between a unit's writes and its done line leaves the unit unrecorded.
    (store.root / "state" / history.REBUILD_DONE_FILE).unlink()
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert sorted(drafts_made(claude_stub)) == ["alpha-two", "bravo-one"]
    assert sorted(m.title for m in extracted(store) if m.source["generation"] == "2") == sorted(SECOND.values())


def test_bog_extract_refuses_while_a_rebuild_is_in_progress(
    fixture: Fixture,
    work: Path,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = work / "store"
    state.start_rebuild(root, now)
    before = snapshot(root)
    argv = ["--root", str(root), "extract", SID_B, "--projects", str(projects), "--complete"]
    assert cli.main(argv) == 1
    assert "rebuild of generation 2 is in progress" in capsys.readouterr().err
    assert claude_stub.calls() == [] and snapshot(root) == before


# --- live extraction meeting a rebuild ------------------------------------------


def test_an_extraction_settling_while_a_rebuild_lists_its_layer_writes_nothing(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bog import extract
    from bog.transcripts import read_entries

    first_generation(fixture, store, projects, now, claude_stub)
    started_at = state.generation(store.root)
    [span, *_] = extract.spans(read_entries(projects / "-home-w-boat-ops" / f"{SID_B}.jsonl"), None, now, SETTINGS)
    cite = span.items[0].uuid
    stray = extract.Lesson("learning", "Zzqx windlass fuse", "Zzqx", "", (), (), (cite,))
    real = history.rebuild_units
    settled: list[extract.Outcome] = []

    def listing_while_a_span_settles(
        store_: Store,
        settings: config.Config,
        at: datetime,
        projects_: Path,
        sessions: list[older.Session],
        generation: int,
        plan: history.RebuildPlan | None,
    ) -> history.RebuildListing:
        # A live span that started before the rebuild settles while the rebuild lists the layer.
        settled.append(
            extract.settle(
                store,
                SID_B,
                span,
                fixture.b_end,
                state.SpanState(),
                (),
                SETTINGS,
                lambda: now,
                lambda: extract.Drafts(lessons=[stray]),
                started_at,
            )
        )
        return real(store_, settings, at, projects_, sessions, generation, plan)

    monkeypatch.setattr(history, "rebuild_units", listing_while_a_span_settles)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older, rebuild=True) == 0
    assert [o.status for o in settled] == [extract.REBUILDING]
    assert all(m.title != "Zzqx windlass fuse" for m in store.memories())


def test_a_rebuild_whose_listing_failed_after_its_mark_resumes_from_the_mark(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    real = history.rebuild_units

    def unreadable(*args: object, **kwargs: object) -> history.RebuildListing:
        raise OSError("the projects directory went away")

    monkeypatch.setattr(history, "rebuild_units", unreadable)
    with pytest.raises(OSError):
        run(store, projects, now, older_file=fixture.older, rebuild=True)
    marked = state.rebuilding(store.root)
    assert marked is not None and marked.generation == 2
    assert not (store.root / "state" / history.REBUILD_PLAN_FILE).exists()

    monkeypatch.setattr(history, "rebuild_units", real)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now, older_file=fixture.older) == 0
    assert state.rebuilding(store.root) is None and state.generation(store.root) == 2
    assert all(store.get(m.id) is None for m in layers.retired)
    assert {m.source.get("generation") for m in extracted(store) if m.id != layers.kept.id} == {"2"}


def interrupted_listing(
    fixture: Fixture, store: Store, projects: Path, now: datetime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rebuild started with the older sessions stops while it lists the layer, before its plan is saved."""
    real = history.rebuild_units

    def unreadable(*args: object, **kwargs: object) -> history.RebuildListing:
        raise OSError("the projects directory went away")

    monkeypatch.setattr(history, "rebuild_units", unreadable)
    with pytest.raises(OSError):
        run(store, projects, now, older_file=fixture.older, rebuild=True)
    monkeypatch.setattr(history, "rebuild_units", real)
    assert not (store.root / "state" / history.REBUILD_PLAN_FILE).exists()


def test_a_rebuild_marked_with_older_sessions_and_no_plan_refuses_to_go_on_without_them(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layers = first_generation(fixture, store, projects, now, claude_stub)
    interrupted_listing(fixture, store, projects, now, monkeypatch)
    capsys.readouterr()
    before = snapshot(store.root)
    claude_stub.queue_keyed(*generation_replies(fixture, SECOND))
    assert run(store, projects, now) == 1
    assert claude_stub.calls() == [] and snapshot(store.root) == before
    assert f"--older file holding {OLDER_SID}" in capsys.readouterr().err
    bilge = next(m for m in layers.first if m.title == FIRST["older-one"])
    assert store.head(bilge.id) == bilge


def test_a_dry_run_of_a_rebuild_marked_with_no_plan_writes_nothing(
    fixture: Fixture,
    store: Store,
    projects: Path,
    now: datetime,
    claude_stub: StubClaude,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first_generation(fixture, store, projects, now, claude_stub)
    interrupted_listing(fixture, store, projects, now, monkeypatch)
    capsys.readouterr()
    before = snapshot(store.root)
    claude_stub.queue()
    assert run(store, projects, now, older_file=fixture.older, dry_run=True) == 0
    assert claude_stub.calls() == [] and snapshot(store.root) == before
    out = capsys.readouterr().out
    assert "rebuild: generation 2 in progress" in out
    assert "older sessions: 1 pending, 0 done, 1 session" in out


def test_a_rebuild_with_an_unreadable_plan_stops(
    fixture: Fixture, store: Store, projects: Path, now: datetime, claude_stub: StubClaude
) -> None:
    first_generation(fixture, store, projects, now, claude_stub)
    state.start_rebuild(store.root, now)
    (store.root / "state" / history.REBUILD_PLAN_FILE).write_text("not json")
    claude_stub.queue()
    assert run(store, projects, now, older_file=fixture.older) == 1
    assert claude_stub.calls() == []


def test_history_and_live_extraction_give_a_span_the_repos_it_worked_in(
    home: Path, work: Path, projects: Path, now: datetime, claude_stub: StubClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test Author")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "author@example.com")
    repo(home / "w" / "boat-ops", origin="git@git.example:example-org/boat-ops.git")
    s = session(home, SID_A, "2026-03-02T09:00:00Z", place="")
    s.prompt("alpha-one: the anchor drags in soft mud")
    s.tool("Bash", command="git -C ~/w/boat-ops commit -am relay")
    s.text("A heavier anchor holds.")
    path = save(projects, s)
    reply = ("alpha-one", drafted(lesson("Anchors drag", [uuid_of(s, "alpha-one")])))
    claude_stub.queue_keyed(reply)
    with Store(work / "history-store") as by_history:
        run(by_history, projects, now)
        from_history = [m.scope for m in extracted(by_history)]
    claude_stub.queue_keyed(reply)
    with Store(work / "live-store") as live:
        extract.extract(live, path, (), SETTINGS, lambda: now, complete=True, force=True)
        from_live = [m.scope for m in extracted(live)]
    assert from_history == from_live == [("repo:example-org/boat-ops", "dir:~/w/boat-ops")]
