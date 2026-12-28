"""The read model over synthetic roots: a store and its injection log under
`root`, transcripts under `projects`, never the user's."""

from __future__ import annotations

import errno
import os
import re
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import injection_log, observe, render, retention
from bog import transcripts as t
from bog.mask import WITHHELD
from bog.store.files import Memory
from bog.store.index import Index
from bog.store.store import Draft, Store
from tests.conftest import NOW
from tests.eval.builder import START
from tests.eval.builder import T as BuiltT
from tests.test_mask import GITHUB_TOKEN
from tests.test_running import STARTED, Processes, instance
from tests.test_transcripts import MCP, VALIDATION_ERROR, cli_search_output, mcp_result, subagent

SESSION_A = "aaaaaaaa-0000-4000-8000-000000000001"
SESSION_B = "bbbbbbbb-0000-4000-8000-000000000002"
SESSION_C = "cccccccc-0000-4000-8000-000000000003"


@pytest.fixture
def root(work: Path) -> Path:
    return work / "bog"


@pytest.fixture
def projects(work: Path) -> Path:
    path = work / "projects"
    path.mkdir()
    return path


class Clock:
    """The observer's monotonic clock, moved by hand."""

    def __init__(self) -> None:
        self.at = 100.0

    def __call__(self) -> float:
        return self.at


def observer(
    root: Path,
    projects: Path,
    never_store: tuple[str, ...] = (),
    clock: Clock | None = None,
    sessions: Path | None = None,
    processes: Processes | None = None,
) -> observe.Observer:
    patterns = tuple(re.compile(p) for p in never_store)
    return observe.Observer(
        root, projects, patterns, monotonic=clock or Clock(), sessions=sessions, starts=processes or Processes({})
    )


def pin(path: Path, written: datetime) -> None:
    os.utime(path, (written.timestamp(), written.timestamp()))


def session(sid: str, cwd: str = "/work/alpha", entrypoint: str = "cli", start: datetime = START) -> BuiltT:
    return BuiltT(cwd=cwd, entrypoint=entrypoint, session=sid, start=start)


def write(projects: Path, s: BuiltT, written: datetime, project: str = "-work-alpha") -> Path:
    path = s.write(projects / project / f"{s.session}.jsonl")
    pin(path, written)
    return path


def logged(root: Path, at: datetime, sid: str, event: str, ids: tuple[int, ...] = (), **extra: int) -> None:
    injection_log.append(root, at, sid, "p1", event, ids, extra.get("hook_ms", 5), extra.get("since_prompt_ms"))


def agent_logged(root: Path, at: datetime, sid: str, ids: tuple[int, ...], agent: str) -> None:
    """A subagent's delivery after tools, as the hook logs it."""
    injection_log.append(root, at, sid, "p1", "PostToolBatch", ids, 5, None, agent=agent, agent_type="general-purpose")


def draft(title: str, **source: str) -> Draft:
    return Draft("learning", title, f"Summary of {title}", f"Body of {title}", source=source or {"type": "explicit"})


def save(root: Path, d: Draft, created: datetime | None = None) -> Memory:
    with Store(root) as store:
        return store.save(replace(d, created=created), NOW)


def stamp_of(at: str) -> datetime:
    return t.parse_time(at)


def rows(page: observe.SessionPage) -> list[str]:
    return [r.session for r in page.rows]


# --- the session list ------------------------------------------------------------


def test_every_interactive_session_is_listed_newest_first_with_its_bog_label(root: Path, projects: Path) -> None:
    auto, explicit, quiet = session(SESSION_A), session(SESSION_B), session(SESSION_C)
    for s, text in ((auto, "fix the parser"), (explicit, "look it up"), (quiet, "no bog here")):
        s.prompt(text)
    explicit.result(explicit.call(MCP + "search", query="parser"), mcp_result("No memories match."))
    write(projects, auto, NOW - timedelta(hours=3))
    write(projects, explicit, NOW - timedelta(hours=2))
    write(projects, quiet, NOW - timedelta(hours=1))
    unattended = session("dddddddd-0000-4000-8000-000000000004", entrypoint="sdk-cli")
    unattended.prompt("summarize the session")
    write(projects, unattended, NOW)
    memory = save(root, draft("Parser"))
    logged(root, START - timedelta(days=1), "eeeeeeee-0000-4000-8000-000000000005", "SessionStart")
    logged(root, START, SESSION_A, "SessionStart", (memory.id,))
    o = observer(root, projects)
    o.sessions(NOW)
    o.settle()
    page = o.sessions(NOW)
    assert rows(page) == [SESSION_C, SESSION_B, SESSION_A, "eeeeeeee-0000-4000-8000-000000000005"]
    assert page.total == 4
    first = page.rows[0]
    assert (first.repo, first.cwd, first.branch, first.first_prompt, first.transcript) == (
        "alpha",
        "/work/alpha",
        "main",
        "no bog here",
        True,
    )
    assert stamp_of(first.started or "") == START + timedelta(seconds=10)
    assert stamp_of(first.last_active) == NOW - timedelta(hours=1)
    assert [r.label for r in page.rows] == ["not-active", None, None, "nothing-delivered"]


def test_a_session_of_a_client_bog_does_not_know_is_listed(root: Path, projects: Path) -> None:
    s = session(SESSION_A, entrypoint="some-future-client")
    s.prompt("fix the parser")
    write(projects, s, NOW)
    assert rows(observer(root, projects).sessions(NOW)) == [SESSION_A]


def test_counts_are_null_until_the_transcript_is_parsed_and_change_the_version(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("look it up")
    s.result(s.call(MCP + "search", query="x"), mcp_result("No memories match."))
    s.result(s.call(MCP + "save", title="T"), mcp_result("bog:7 saved"))
    write(projects, s, NOW)
    run = subagent(projects / "-work-alpha" / SESSION_A, "a1", s.clock, {"agentType": "general-purpose"})
    run.write(projects / "-work-alpha" / SESSION_A / "subagents" / "agent-a1.jsonl")
    save(root, draft("Lesson", type="extracted", session=SESSION_A, span_end="e1"))
    logged(root, START, SESSION_A, "SessionStart", (1,))
    logged(root, START, SESSION_A, "UserPromptSubmit")
    o = observer(root, projects)
    before = o.sessions_version(NOW)
    assert o.sessions(NOW).rows[0].counts is None
    o.settle()
    assert o.sessions(NOW).rows[0].counts == observe.Counts(recalls=2, captured=2, runs=1)
    after = o.sessions_version(NOW)
    assert after != before
    assert o.sessions_version(NOW + timedelta(seconds=30)) == after, "nothing changed"


def test_a_session_where_bog_ran_and_delivered_nothing_says_so(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("hello")
    write(projects, s, NOW)
    logged(root, START, SESSION_A, "SessionStart")
    logged(root, START + timedelta(minutes=1), SESSION_A, "UserPromptSubmit")
    o = observer(root, projects)
    assert o.sessions(NOW).rows[0].label is None, "unknown until the transcript is parsed"
    o.settle()
    assert o.sessions(NOW).rows[0].label == "nothing-delivered"


def test_a_session_older_than_the_first_empty_line_has_no_label(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("hello")
    write(projects, s, NOW)
    logged(root, START + timedelta(days=1), SESSION_B, "SessionStart")
    [row] = observer(root, projects).sessions(NOW).rows[:1]
    assert (row.session, row.label) == (SESSION_A, None)


def test_a_filter_finds_sessions_beyond_the_first_page_and_pages_follow(root: Path, projects: Path) -> None:
    for i in range(55):
        s = session(f"{i:08d}-0000-4000-8000-000000000000", cwd=f"/work/repo{i}")
        s.prompt("the windlass" if i == 0 else f"task {i}")
        write(projects, s, NOW - timedelta(minutes=i))
    o = observer(root, projects)
    first, second = o.sessions(NOW), o.sessions(NOW, offset=50)
    assert (len(first.rows), first.total, len(second.rows), second.offset) == (50, 55, 5, 50)
    assert rows(second)[-1] == "00000054-0000-4000-8000-000000000000"
    assert rows(o.sessions(NOW, query="WINDLASS")) == ["00000000-0000-4000-8000-000000000000"]
    assert rows(o.sessions(NOW, query="repo54")) == ["00000054-0000-4000-8000-000000000000"]
    assert o.sessions(NOW, query="nothing like it").total == 0


@contextmanager
def unreadable(path: Path) -> Generator[None]:
    """The directory closed to its owner, and opened again so the work directory can be removed."""
    path.chmod(0)
    try:
        yield
    finally:
        path.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory whatever its mode")
def test_an_unreadable_projects_directory_is_an_error_naming_it_and_the_reason(
    root: Path, projects: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work))
    o = observer(root, projects)
    with unreadable(projects), pytest.raises(observe.ProjectsUnreadable) as caught:
        o.sessions(NOW)
    assert (caught.value.projects, caught.value.reason) == ("~/projects", os.strerror(errno.EACCES))


def test_a_missing_projects_directory_is_an_error_naming_it_and_the_reason(
    root: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work))
    o = observer(root, work / "mistyped")
    with pytest.raises(observe.ProjectsUnreadable) as caught:
        o.sessions(NOW)
    assert (caught.value.projects, caught.value.reason) == ("~/mistyped", os.strerror(errno.ENOENT))
    assert o.feed_version(SESSION_A, NOW) is None, "a feed is still looked up, and found missing"


def test_a_readable_empty_projects_directory_is_an_empty_list(
    root: Path, projects: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work))
    page = observer(root, projects).sessions(NOW)
    assert (page.rows, page.total, page.projects) == ((), 0, "~/projects")


def test_a_session_without_an_injection_log_or_a_store_is_listed(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("hello")
    write(projects, s, NOW)
    o = observer(root, projects)
    assert rows(o.sessions(NOW)) == [SESSION_A]
    o.settle()
    assert o.sessions(NOW).rows[0].counts == observe.Counts(0, 0, 0)
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None and feed.items == ()
    assert o.feed_version(SESSION_A, NOW) is not None
    assert not root.exists(), "no store directories were created"


def test_each_transcript_is_named_once_and_a_new_one_is_picked_up(
    root: Path, projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session(SESSION_A)
    s.prompt("hello")
    write(projects, s, NOW - timedelta(minutes=5))
    scanned: list[Path] = []
    real = t.scan_head

    def counted(path: Path) -> t.Info:
        scanned.append(path)
        return real(path)

    monkeypatch.setattr(t, "scan_head", counted)
    o = observer(root, projects)
    o.sessions(NOW)
    newer = session(SESSION_B)
    newer.prompt("later")
    write(projects, newer, NOW)
    assert rows(o.sessions(NOW)) == [SESSION_B, SESSION_A]
    assert sorted(p.stem for p in scanned) == [SESSION_A, SESSION_B]


def test_a_session_opened_by_a_slash_command_shows_its_first_prompt_once_one_arrives(
    root: Path, projects: Path
) -> None:
    s = session(SESSION_A)
    s.user(
        "<command-name>/model</command-name>\n<command-message>model</command-message>\n<command-args></command-args>"
    )
    write(projects, s, NOW - timedelta(minutes=5))
    clock = Clock()
    o = observer(root, projects, clock=clock)
    [row] = o.sessions(NOW).rows
    assert (row.session, row.first_prompt) == (SESSION_A, None)
    s.prompt("tune the windlass relay")
    write(projects, s, NOW)
    clock.at += observe.RECONCILE_EVERY_S
    [row] = o.sessions(NOW).rows
    assert row.first_prompt == "tune the windlass relay"
    assert rows(o.sessions(NOW, query="windlass")) == [SESSION_A]


def test_a_non_interactive_transcript_with_a_prompt_stays_unlisted_and_is_read_once(
    root: Path, projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session(SESSION_A, entrypoint="sdk-cli")
    s.prompt("a background task")
    write(projects, s, NOW)
    scanned: list[Path] = []
    real = t.scan_head

    def counted(path: Path) -> t.Info:
        scanned.append(path)
        return real(path)

    monkeypatch.setattr(t, "scan_head", counted)
    clock = Clock()
    o = observer(root, projects, clock=clock)
    assert o.sessions(NOW).total == 0
    clock.at += observe.RECONCILE_EVERY_S
    assert o.sessions(NOW).total == 0
    assert [p.stem for p in scanned] == [SESSION_A]
    assert o.feed(SESSION_A, NOW) is None


def test_the_page_names_the_projects_directory_with_home_shortened(
    root: Path, projects: Path, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(work))
    assert observer(root, projects).sessions(NOW).projects == "~/projects"
    monkeypatch.setenv("HOME", str(work / "elsewhere"))
    assert observer(root, projects).sessions(NOW).projects == str(projects)


def test_a_first_prompt_is_masked_and_never_store_text_withheld(root: Path, projects: Path) -> None:
    s = session(SESSION_A, cwd="/work/acme-portal")
    s.prompt(f"deploy with {GITHUB_TOKEN} for Acme")
    write(projects, s, NOW)
    [row] = observer(root, projects, never_store=("(?i)acme",)).sessions(NOW).rows
    assert GITHUB_TOKEN not in (row.first_prompt or "") and "Acme" not in (row.first_prompt or "")
    assert "acme" not in (row.cwd or "") and "acme" not in (row.repo or "")


SECRET_HOST = "dock2.example.internal"
SECRET_PATTERN = r"dock2\.example\.internal"


def spanning(limit: int) -> str:
    """Text whose never-store match starts before the cut at `limit` and ends
    after it, while the shorter withheld marker ends before it."""
    return "x" * (limit - len(SECRET_HOST) + 3) + f" {SECRET_HOST} please"


def assert_withheld(text: str | None) -> None:
    assert text is not None and "dock2" not in text and WITHHELD in text


def test_a_first_prompt_is_withheld_before_it_is_cut(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt(spanning(t.FIRST_PROMPT_MAX_CHARS))
    write(projects, s, NOW)
    [row] = observer(root, projects, never_store=(SECRET_PATTERN,)).sessions(NOW).rows
    assert_withheld(row.first_prompt)


def test_a_malformed_log_line_is_skipped(root: Path, projects: Path) -> None:
    logged(root, START, SESSION_A, "SessionStart", (1,))
    with (root / "log" / "injections.jsonl").open("a") as f:
        f.write('{"at": "not a time", "session": "x", "ids": [1]}\n[1, 2]\n{"session": 3}\n')
    logged(root, START + timedelta(minutes=1), SESSION_B, "SessionStart", (2,))
    with (root / "log" / "injections.jsonl").open("a") as f:
        f.write('{"trunc')
    assert rows(observer(root, projects).sessions(NOW)) == [SESSION_B, SESSION_A]


def test_appends_after_a_trim_replaced_the_log_are_all_read(root: Path, projects: Path) -> None:
    clock = Clock()
    seen = observer(root, projects, clock=clock)
    for minute in range(2):
        logged(root, START + timedelta(minutes=minute), SESSION_A, "SessionStart", (1,))
    logged(root, NOW, SESSION_B, "SessionStart", (2,))
    assert rows(seen.sessions(NOW)) == [SESSION_B, SESSION_A]
    log = root / "log" / "injections.jsonl"
    before = log.stat().st_size
    assert retention.trim_json_log(log, NOW - timedelta(hours=1)) == 2
    trimmed = log.stat().st_size
    appended = [f"dddddddd-0000-4000-8000-{n:012d}" for n in range(6)]
    for n, sid in enumerate(appended):
        logged(root, NOW + timedelta(seconds=n), sid, "SessionStart", (3,))
    assert log.stat().st_size - trimmed > before - trimmed  # the log is now longer than when it was last read
    clock.at += 3600
    assert set(rows(seen.sessions(NOW + timedelta(minutes=1)))) == {SESSION_B, *appended}


# --- the feed ------------------------------------------------------------------------


def kinds(items: tuple[observe.Item, ...]) -> list[tuple[str, str]]:
    return [(i.badge, i.action) if isinstance(i, observe.FeedEntry) else ("run", i.agent_type or "") for i in items]


def test_auto_and_explicit_recalls_and_captures_make_one_feed_in_time_order(root: Path, projects: Path) -> None:
    a, b = save(root, draft("Alpha")), save(root, draft("Beta"))
    s = session(SESSION_A)
    s.prompt("look it up")  # START + 10 s
    s.result(s.call(MCP + "search", query="windlass"), mcp_result(render.recall_block([a], NOW)))  # + 20 s
    s.result(s.call("Bash", command="bog get 2"), "---\nid: 2\n---\n")  # + 40 s
    s.result(s.call(MCP + "save", title="T"), mcp_result(f"bog:{b.id} saved"))  # + 60 s
    s.result(s.call("Bash", command="bog transcripts search windlass"), "nothing")  # + 80 s
    write(projects, s, NOW)
    lesson = save(
        root, draft("Lesson", type="extracted", session=SESSION_A, span_end="e3"), START + timedelta(seconds=30)
    )
    summarized = replace(draft("Summary", type="summary", session=SESSION_A), kind="summary")
    summary = save(root, summarized, START + timedelta(seconds=90))
    logged(root, START, SESSION_A, "SessionStart", (a.id,), hook_ms=40)
    logged(root, START + timedelta(seconds=50), SESSION_A, "PostToolBatch", (b.id,), hook_ms=3, since_prompt_ms=900)
    logged(root, START + timedelta(seconds=70), SESSION_A, "UserPromptSubmit")
    feed = observer(root, projects).feed(SESSION_A, NOW)
    assert feed is not None
    assert kinds(feed.items) == [
        ("auto", "session-start"),
        ("explicit", "search"),
        ("captured", "extracted"),
        ("explicit", "get"),
        ("auto", "tools"),
        ("captured", "saved"),
        ("explicit", "transcripts"),
        ("captured", "summary"),
    ]
    entries = [i for i in feed.items if isinstance(i, observe.FeedEntry)]
    start, search, extracted, get, tools, saved, lookup, summarized = entries
    assert (start.latency_ms, tools.latency_ms, search.latency_ms) == (40, 900, None)
    assert (search.argument, [m.id for m in search.memories]) == ("windlass", [a.id])
    assert (get.argument, [m.id for m in get.memories]) == ("2", [2])
    assert [m.id for m in saved.memories] == [b.id]
    assert (lookup.argument, lookup.memories) == ("search windlass", ())
    assert [m.id for m in extracted.memories] == [lesson.id] and [m.id for m in summarized.memories] == [summary.id]
    line = search.memories[0]
    assert (line.kind, line.title, line.summary, line.body, line.status) == (
        "learning",
        "Alpha",
        "Summary of Alpha",
        "Body of Alpha",
        "current",
    )
    assert len({e.key for e in entries}) == len(entries)
    header = feed.header
    assert (header.repo, header.branch, header.first_prompt, header.transcript) == ("alpha", "main", "look it up", True)
    assert (header.auto_runs, header.auto_delivered) == (3, 2)


def test_a_subagent_run_sits_between_recalls_with_its_own_nested(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("go")
    s.result(s.call(MCP + "search", query="before"), mcp_result("none"))
    launch = s.call("Agent", description="Find", subagent_type="bog:bog-recall", prompt="p")
    s.result(s.call(MCP + "search", query="after"), mcp_result("none"))
    path = write(projects, s, NOW - timedelta(hours=1))
    directory = path.with_suffix("")
    meta = {"agentType": "bog:bog-recall", "description": "Find", "toolUseId": launch, "finished": True}
    run = subagent(directory, "a1", s.clock - timedelta(seconds=15), meta)
    run.result(run.call("Bash", command="bog search windlass"), cli_search_output())
    run.write(directory / "subagents" / "agent-a1.jsonl")
    idle = subagent(directory, "a2", s.clock + timedelta(hours=1), {"agentType": "general-purpose"})
    pin(idle.write(directory / "subagents" / "agent-a2.jsonl"), NOW - timedelta(hours=1))
    feed = observer(root, projects).feed(SESSION_A, NOW)
    assert feed is not None
    assert kinds(feed.items) == [
        ("explicit", "search"),
        ("run", "bog:bog-recall"),
        ("explicit", "search"),
        ("run", "general-purpose"),
    ]
    first, second = (i for i in feed.items if isinstance(i, observe.RunView))
    assert (first.description, first.running, kinds(first.entries)) == ("Find", False, [("explicit", "search")])
    assert first.entries[0].argument == "windlass"
    assert (second.entries, second.running) == ((), False)


def test_a_subagent_delivery_sits_in_its_run_between_its_calls_with_no_latency(root: Path, projects: Path) -> None:
    a, b = save(root, draft("Alpha")), save(root, draft("Beta"))
    s = session(SESSION_A)
    s.prompt("go")
    s.call("Agent", description="Fix", subagent_type="general-purpose", prompt="p")
    path = write(projects, s, NOW - timedelta(hours=1))
    directory = path.with_suffix("")
    run = subagent(directory, "a1", s.clock, {"agentType": "general-purpose", "description": "Fix"})
    run.result(run.call(MCP + "search", query="first"), mcp_result("none"))
    delivered_at = run.clock + timedelta(seconds=5)
    run.result(run.call(MCP + "search", query="second"), mcp_result("none"))
    run.write(directory / "subagents" / "agent-a1.jsonl")
    logged(root, START, SESSION_A, "SessionStart", (a.id,))
    agent_logged(root, delivered_at, SESSION_A, (b.id,), "a1")
    logged(root, run.clock + timedelta(minutes=1), SESSION_A, "PostToolBatch", (a.id,), since_prompt_ms=900)
    feed = observer(root, projects).feed(SESSION_A, NOW)
    assert feed is not None
    assert kinds(feed.items) == [("auto", "session-start"), ("run", "general-purpose"), ("auto", "tools")]
    parent = feed.items[2]
    assert isinstance(parent, observe.FeedEntry) and (parent.latency_ms, parent.agent_type) == (900, None)
    [view] = [i for i in feed.items if isinstance(i, observe.RunView)]
    assert kinds(view.entries) == [("explicit", "search"), ("auto", "tools"), ("explicit", "search")]
    first, auto, second = view.entries
    assert (first.argument, second.argument) == ("first", "second")
    assert (auto.latency_ms, auto.agent_type, [m.id for m in auto.memories]) == (None, "general-purpose", [b.id])
    assert stamp_of(auto.at) == delivered_at
    header = feed.header
    assert (header.auto_runs, header.auto_subagent_runs, header.auto_delivered) == (3, 1, 3)


def test_a_subagent_delivery_whose_run_is_not_found_stays_on_the_timeline(root: Path, projects: Path) -> None:
    memory = save(root, draft("Alpha"))
    s = session(SESSION_A)
    s.prompt("go")
    write(projects, s, NOW - timedelta(hours=1))
    agent_logged(root, s.clock + timedelta(seconds=30), SESSION_A, (memory.id,), "a1")
    agent_logged(root, START, SESSION_B, (memory.id,), "a2")
    o = observer(root, projects)
    for sid in (SESSION_A, SESSION_B):
        feed = o.feed(sid, NOW)
        assert feed is not None
        [entry] = feed.items
        assert isinstance(entry, observe.FeedEntry)
        assert (entry.badge, entry.action, entry.agent_type, entry.latency_ms) == (
            "auto",
            "tools",
            "general-purpose",
            None,
        )
        assert (feed.header.auto_runs, feed.header.auto_subagent_runs) == (1, 1)


def test_a_call_argument_and_a_run_description_are_withheld_before_they_are_cut(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("go")
    s.result(s.call(MCP + "search", query=spanning(t.TARGET_MAX_CHARS)), mcp_result("none"))
    path = write(projects, s, NOW - timedelta(hours=1))
    directory = path.with_suffix("")
    meta = {"agentType": "general-purpose", "description": spanning(t.TARGET_MAX_CHARS)}
    subagent(directory, "a1", s.clock, meta).write(directory / "subagents" / "agent-a1.jsonl")
    feed = observer(root, projects, never_store=(SECRET_PATTERN,)).feed(SESSION_A, NOW)
    assert feed is not None
    [search] = [i for i in feed.items if isinstance(i, observe.FeedEntry)]
    [run] = [i for i in feed.items if isinstance(i, observe.RunView)]
    assert_withheld(search.argument)
    assert_withheld(run.description)


def test_an_unanswered_call_waits_while_its_transcript_is_fresh(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("go")
    s.call(MCP + "search", query="x")
    s.result(s.call(MCP + "get", id=9), "Error executing tool get: no memory bog:9", is_error=True)
    path = write(projects, s, NOW - timedelta(minutes=1))
    o = observer(root, projects)
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None
    assert [i.state for i in feed.items if isinstance(i, observe.FeedEntry)] == ["waiting", "error"]
    pin(path, NOW - timedelta(minutes=6))
    later = o.feed(SESSION_A, NOW)
    assert later is not None and [i.state for i in later.items if isinstance(i, observe.FeedEntry)] == [
        "no-result",
        "error",
    ]


def test_a_failed_call_shows_why_and_a_retried_save_does_not(root: Path, projects: Path) -> None:
    kept = save(root, draft("Kept"))
    s = session(SESSION_A)
    s.prompt("go")
    s.result(s.call(MCP + "save", kind="learning"), VALIDATION_ERROR, is_error=True)
    s.result(s.call(MCP + "save", kind="learning", title="T", scope="repo:a/b"), mcp_result(f"bog:{kept.id} saved"))
    s.result(s.call(MCP + "search", query="x"), "", is_error=True)
    write(projects, s, NOW)
    feed = observer(root, projects).feed(SESSION_A, NOW)
    assert feed is not None
    assert [(e.badge, e.action, e.state, e.reason) for e in feed.items if isinstance(e, observe.FeedEntry)] == [
        ("explicit", "save", "error", "title: Field required; scope: Input should be a valid list"),
        ("captured", "saved", "done", None),
        ("explicit", "search", "error", None),
    ]


def test_a_failed_calls_reason_is_withheld_then_cut_at_its_cap(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("go")
    s.result(s.call(MCP + "get", id=9), spanning(observe.REASON_MAX_CHARS), is_error=True)
    s.result(s.call(MCP + "get", id=8), "y" * (observe.REASON_MAX_CHARS + 50), is_error=True)
    write(projects, s, NOW)
    feed = observer(root, projects, never_store=(SECRET_PATTERN,)).feed(SESSION_A, NOW)
    assert feed is not None
    withheld, long = [e.reason for e in feed.items if isinstance(e, observe.FeedEntry)]
    assert_withheld(withheld)
    assert long == "y" * observe.REASON_MAX_CHARS + "…"


def test_delivered_memories_since_superseded_retired_or_missing_say_so(root: Path, projects: Path) -> None:
    old = save(root, draft("Old"), NOW - timedelta(days=2))
    gone = save(root, draft("Gone", type="extracted", session=SESSION_B, span_end="e1"))
    kept = save(root, draft("Kept"))
    with Store(root) as store:
        store.supersede(old.id, draft("New"), NOW)
        store.retire([gone.id])
    logged(root, START, SESSION_A, "SessionStart", (old.id, gone.id, kept.id, 999))
    feed = observer(root, projects).feed(SESSION_A, NOW)
    assert feed is not None
    [entry] = feed.items
    assert isinstance(entry, observe.FeedEntry)
    assert [(m.id, m.status) for m in entry.memories] == [
        (old.id, "superseded"),
        (gone.id, "retired"),
        (kept.id, "current"),
        (999, "missing"),
    ]
    assert entry.memories[-1].title is None


def test_a_session_whose_transcript_is_gone_keeps_its_log_and_store_entries(root: Path, projects: Path) -> None:
    memory = save(root, draft("Delivered"))
    lesson = save(root, draft("Lesson", type="extracted", session=SESSION_A, span_end="e1"), START)
    logged(root, START - timedelta(minutes=1), SESSION_A, "SessionStart", (memory.id,))
    logged(root, START + timedelta(minutes=1), SESSION_A, "UserPromptSubmit")
    o = observer(root, projects)
    [row] = o.sessions(NOW).rows
    assert (row.session, row.transcript, row.repo, row.counts) == (SESSION_A, False, None, observe.Counts(1, 1, 0))
    assert stamp_of(row.last_active) == START + timedelta(minutes=1)
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None and feed.header.transcript is False
    assert kinds(feed.items) == [("auto", "session-start"), ("captured", "extracted")]
    captured = feed.items[1]
    assert isinstance(captured, observe.FeedEntry) and [m.id for m in captured.memories] == [lesson.id]


def test_an_unknown_or_non_interactive_session_has_no_feed(root: Path, projects: Path) -> None:
    write(projects, session(SESSION_B, entrypoint="sdk-cli"), NOW)
    o = observer(root, projects)
    for sid in (SESSION_A, SESSION_B, "../../etc", "/tmp/x.jsonl"):
        assert o.feed(sid, NOW) is None
        assert o.feed_version(sid, NOW) is None


def test_concurrent_reads_of_a_growing_transcript_list_each_call_once(root: Path, projects: Path) -> None:
    s = session(SESSION_A)
    s.prompt("go")
    path = write(projects, s, NOW)
    o = observer(root, projects)
    o.feed(SESSION_A, NOW)
    for i in range(20):
        s.result(s.call(MCP + "search", query=f"q{i}"), mcp_result("none"))
    s.write(path)
    results: list[int] = []

    def read() -> None:
        feed = o.feed(SESSION_A, NOW)
        assert feed is not None
        results.append(len(feed.items))

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [20] * 4


def test_a_feed_writes_nothing_under_the_root_but_the_index(root: Path, projects: Path) -> None:
    memory = save(root, draft("Delivered"))
    logged(root, START, SESSION_A, "SessionStart", (memory.id,))
    s = session(SESSION_A)
    s.prompt("go")
    write(projects, s, NOW)

    def snapshot() -> dict[Path, tuple[int, bytes]]:
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*")
            if p.is_file() and not p.name.startswith("index.sqlite")
        }

    before = snapshot()
    o = observer(root, projects)
    o.sessions(NOW)
    o.settle()
    o.feed(SESSION_A, NOW)
    o.memory(memory.id)
    o.search("delivered")
    assert snapshot() == before


def test_a_feed_of_many_ids_reconciles_once_and_reads_share_a_reconcile(
    root: Path, projects: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = tuple(save(root, draft(f"M{i}")).id for i in range(20))
    logged(root, START, SESSION_A, "SessionStart", ids)
    count = 0
    real = Index.reconcile

    def counted(index: Index) -> None:
        nonlocal count
        count += 1
        real(index)

    monkeypatch.setattr(Index, "reconcile", counted)
    clock = Clock()
    o = observer(root, projects, clock=clock)
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None
    [entry] = feed.items
    assert isinstance(entry, observe.FeedEntry) and len(entry.memories) == 20
    o.feed(SESSION_A, NOW)
    o.memory(ids[0])
    assert count == 1
    clock.at += observe.RECONCILE_EVERY_S
    o.feed(SESSION_A, NOW)
    assert count == 2


def test_the_feed_version_follows_the_transcript_the_log_the_store_and_the_minute(root: Path, projects: Path) -> None:
    memory = save(root, draft("Delivered"))
    s = session(SESSION_A)
    s.prompt("go")
    path = write(projects, s, NOW)
    clock = Clock()
    o = observer(root, projects, clock=clock)
    version = o.feed_version(SESSION_A, NOW)
    assert version is not None
    assert o.feed_version(SESSION_A, NOW + timedelta(seconds=30)) == version
    assert o.feed_version(SESSION_A, NOW + timedelta(minutes=1)) != version
    with path.open("a") as f:
        f.write("{}\n")
    after_append = o.feed_version(SESSION_A, NOW)
    assert after_append != version
    logged(root, START, SESSION_A, "SessionStart", (memory.id,))
    after_log = o.feed_version(SESSION_A, NOW)
    assert after_log != after_append
    with Store(root) as store:
        store.supersede(memory.id, draft("Newer"), NOW)
    clock.at += observe.RECONCILE_EVERY_S
    o.feed_version(SESSION_A, NOW)  # a stale store version is refreshed in the background
    o.settle()
    assert o.feed_version(SESSION_A, NOW) != after_log
    run = subagent(path.with_suffix(""), "a1", s.clock, {"agentType": "general-purpose"})
    run.write(path.with_suffix("") / "subagents" / "agent-a1.jsonl")
    assert o.feed_version(SESSION_A, NOW) != after_log


# --- running instances ------------------------------------------------------------------


def prompted(sid: str) -> BuiltT:
    s = session(sid)
    s.prompt("go")
    return s


@pytest.fixture
def instances(work: Path) -> Path:
    path = work / "sessions"
    path.mkdir()
    return path


def test_a_row_and_its_header_say_whether_an_instance_runs_it(root: Path, projects: Path, instances: Path) -> None:
    for sid in (SESSION_A, SESSION_B, SESSION_C):
        write(projects, prompted(sid), NOW - timedelta(hours=1))
    instance(instances, 101, session=SESSION_A, status="idle")
    instance(instances, 102, session=SESSION_B, status="busy")
    o = observer(root, projects, sessions=instances, processes=Processes({101: STARTED, 102: STARTED}))
    by_session = {row.session: row.running for row in o.sessions(NOW).rows}
    assert by_session == {SESSION_A: "idle", SESSION_B: "busy", SESSION_C: None}
    headers = {sid: o.feed(sid, NOW) for sid in (SESSION_A, SESSION_B, SESSION_C)}
    assert {sid: feed.header.running for sid, feed in headers.items() if feed} == by_session


def test_without_a_sessions_directory_nothing_runs_and_no_process_is_asked(root: Path, projects: Path) -> None:
    write(projects, prompted(SESSION_A), NOW)
    processes = Processes({})
    o = observer(root, projects, processes=processes)
    assert [row.running for row in o.sessions(NOW).rows] == [None]
    assert processes.asked == []


def test_running_state_changes_both_versions_once_it_is_read_again(root: Path, projects: Path, instances: Path) -> None:
    write(projects, prompted(SESSION_A), NOW - timedelta(hours=1))
    clock = Clock()
    processes = Processes({101: STARTED})
    o = observer(root, projects, clock=clock, sessions=instances, processes=processes)
    listed, fed = o.sessions_version(NOW), o.feed_version(SESSION_A, NOW)
    instance(instances, 101, session=SESSION_A, status="idle")
    clock.at += observe.RECONCILE_EVERY_S
    idle_list, idle_feed = o.sessions_version(NOW), o.feed_version(SESSION_A, NOW)
    assert idle_list != listed and idle_feed != fed
    instance(instances, 101, session=SESSION_A, status="busy")
    clock.at += observe.RECONCILE_EVERY_S
    assert o.sessions_version(NOW) != idle_list
    assert o.feed_version(SESSION_A, NOW) != idle_feed


def test_a_page_and_a_header_say_whether_any_instance_is_seen(root: Path, projects: Path, instances: Path) -> None:
    write(projects, prompted(SESSION_A), NOW - timedelta(minutes=1))
    write(projects, prompted(SESSION_B), NOW - timedelta(hours=1))
    instance(instances, 102, session=SESSION_B, status="idle")
    o = observer(root, projects, sessions=instances, processes=Processes({102: STARTED}))
    page = o.sessions(NOW)
    assert page.sees_instances
    assert {row.session: row.running for row in page.rows} == {SESSION_A: None, SESSION_B: "idle"}
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None and feed.header.sees_instances and feed.header.running is None


@pytest.mark.parametrize("state", ["no directory", "empty", "invalid", "stale"])
def test_without_a_running_instance_none_is_seen(root: Path, projects: Path, instances: Path, state: str) -> None:
    write(projects, prompted(SESSION_A), NOW - timedelta(minutes=1))
    if state == "invalid":
        instance(instances, 101, session=SESSION_A, procStart=None)
    if state == "stale":
        instance(instances, 101, session=SESSION_A)
    o = observer(root, projects, sessions=None if state == "no directory" else instances, processes=Processes({}))
    assert not o.sessions(NOW).sees_instances
    feed = o.feed(SESSION_A, NOW)
    assert feed is not None and not feed.header.sees_instances


def test_another_session_s_instance_changes_a_feed_s_version(root: Path, projects: Path, instances: Path) -> None:
    write(projects, prompted(SESSION_A), NOW - timedelta(minutes=1))
    write(projects, prompted(SESSION_B), NOW - timedelta(hours=1))
    clock = Clock()
    o = observer(root, projects, clock=clock, sessions=instances, processes=Processes({102: STARTED}))
    unseen = o.feed_version(SESSION_A, NOW)
    instance(instances, 102, session=SESSION_B)
    clock.at += observe.RECONCILE_EVERY_S
    seen = o.feed_version(SESSION_A, NOW)
    assert seen != unseen
    (instances / "102.json").unlink()
    clock.at += observe.RECONCILE_EVERY_S
    assert o.feed_version(SESSION_A, NOW) == unseen


def test_the_process_table_is_read_at_most_once_per_interval(root: Path, projects: Path, instances: Path) -> None:
    write(projects, prompted(SESSION_A), NOW)
    instance(instances, 101, session=SESSION_A)
    clock = Clock()
    processes = Processes({101: STARTED})
    o = observer(root, projects, clock=clock, sessions=instances, processes=processes)
    o.sessions_version(NOW)
    o.sessions(NOW)
    o.feed_version(SESSION_A, NOW)
    o.feed(SESSION_A, NOW)
    assert len(processes.asked) == 1
    clock.at += observe.RECONCILE_EVERY_S
    o.sessions(NOW)
    assert len(processes.asked) == 2


# --- memories and search ----------------------------------------------------------------


def test_a_memory_s_view_has_its_chain_deliveries_and_source_session(root: Path, projects: Path) -> None:
    first = save(root, draft("Lesson", type="extracted", session=SESSION_C, span_end="e4"), NOW - timedelta(days=2))
    with Store(root) as store:
        second = store.supersede(first.id, draft("Lesson, revised"), NOW)
    logged(root, START, SESSION_A, "SessionStart", (first.id,))
    logged(root, START + timedelta(hours=1), SESSION_B, "PostToolBatch", (7, first.id))
    o = observer(root, projects)
    view = o.memory(first.id)
    assert view is not None
    assert (view.id, view.title, view.layer, view.status, view.superseded_by) == (
        first.id,
        "Lesson",
        "extracted",
        "superseded",
        second.id,
    )
    assert view.source == {"type": "extracted", "session": SESSION_C, "span_end": "e4"}
    assert view.captured_from == SESSION_C
    assert [(c.id, c.status) for c in view.chain or ()] == [(first.id, "superseded"), (second.id, "current")]
    assert [(d.session, d.event, d.agent_type) for d in view.delivered] == [
        (SESSION_A, "session-start", None),
        (SESSION_B, "tools", None),
    ]
    latest = o.memory(second.id)
    assert latest is not None and (latest.status, latest.captured_from, latest.delivered) == ("current", None, ())
    assert o.memory(999) is None


def test_a_subagent_delivery_in_a_memory_s_view_names_the_subagent_type(root: Path, projects: Path) -> None:
    memory = save(root, draft("Lesson"))
    at = START + timedelta(minutes=3)
    agent_logged(root, at, SESSION_A, (memory.id,), "a1")
    view = observer(root, projects).memory(memory.id)
    assert view is not None
    [delivery] = view.delivered
    assert (delivery.session, delivery.event, delivery.agent_type) == (SESSION_A, "tools", "general-purpose")
    assert stamp_of(delivery.at) == at


def test_a_retired_memory_has_a_view(root: Path, projects: Path) -> None:
    gone = save(root, draft("Gone", type="extracted", session=SESSION_A, span_end="e1"))
    with Store(root) as store:
        store.retire([gone.id])
    view = observer(root, projects).memory(gone.id)
    assert view is not None and view.status == "retired"


def test_a_missing_root_has_no_memories(root: Path, projects: Path) -> None:
    o = observer(root, projects)
    assert o.memory(1) is None
    assert o.search("anything").hits == ()
    assert not root.exists()


def test_search_finds_current_memories(root: Path, projects: Path) -> None:
    old = save(root, draft("Windlass slips"), NOW - timedelta(days=1))
    with Store(root) as store:
        new = store.supersede(old.id, draft("Windlass slips when wet"), NOW)
    save(root, draft("Anchor"))
    o = observer(root, projects)
    result = o.search("windlass")
    assert [m.id for m in result.hits] == [new.id]
    assert result.limit == observe.SEARCH_LIMIT
    assert o.search("   ").hits == ()
