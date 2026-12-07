"""Transcript fixtures are synthetic, shaped like Claude Code's jsonl entries."""

from __future__ import annotations

import argparse
import json
import os
import stat
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import transcripts as t
from tests.conftest import NOW

QUIET = timedelta(minutes=30)


def ts(minutes_ago: float) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


# --- entry builders, mirroring the real entry shapes ---------------------------


def base(kind: str, uid: str, when: str, cwd: str, entrypoint: str, branch: str) -> t.Entry:
    return {
        "type": kind,
        "uuid": uid,
        "timestamp": when,
        "cwd": cwd,
        "entrypoint": entrypoint,
        "gitBranch": branch,
        "sessionId": "s",
        "isSidechain": False,
        "userType": "external",
        "version": "2.1.0",
    }


class T:
    """Builds one transcript's entries with shared session metadata."""

    def __init__(self, cwd: str = "/work/alpha", entrypoint: str = "cli", branch: str = "main") -> None:
        self.cwd, self.entrypoint, self.branch = cwd, entrypoint, branch
        self.entries: list[t.Entry] = []
        self.n = 0

    def _id(self) -> str:
        self.n += 1
        return f"e{self.n}"

    def base(self, kind: str, when: str) -> t.Entry:
        return base(kind, self._id(), when, self.cwd, self.entrypoint, self.branch)

    def user(self, text: str, when: str, blocks: bool = False, **extra: object) -> str:
        e = self.base("user", when)
        content: object = [{"type": "text", "text": text}] if blocks else text
        e["message"] = {"role": "user", "content": content}
        e.update(extra)
        self.entries.append(e)
        return str(e["uuid"])

    def tool_result(self, when: str, output: str = "ok") -> str:
        e = self.base("user", when)
        e["message"] = {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": output}],
        }
        e["toolUseResult"] = {"stdout": output}
        self.entries.append(e)
        return str(e["uuid"])

    def assistant(self, when: str, *blocks: dict[str, object]) -> str:
        e = self.base("assistant", when)
        e["message"] = {"role": "assistant", "model": "m", "content": list(blocks)}
        self.entries.append(e)
        return str(e["uuid"])

    def text(self, when: str, text: str) -> str:
        return self.assistant(when, {"type": "text", "text": text})

    def tool(self, when: str, name: str, **inp: object) -> str:
        return self.assistant(when, {"type": "tool_use", "id": "toolu_1", "name": name, "input": inp})

    def thinking(self, when: str, text: str) -> str:
        return self.assistant(when, {"type": "thinking", "thinking": text, "signature": "x"})

    def raw(self, entry: t.Entry) -> None:
        self.entries.append(entry)

    def bookkeeping(self, when: str) -> None:
        self.raw({"type": "permission-mode", "permissionMode": "default", "sessionId": "s"})
        self.raw({"type": "last-prompt", "lastPrompt": "x", "leafUuid": "e1", "sessionId": "s"})
        self.raw({"type": "cost-state", "totalCostUSD": 0.1, "sessionId": "s"})
        e = self.base("system", when)
        e.update({"subtype": "stop_hook_summary", "content": "hook ran", "level": "info"})
        self.raw(e)
        e = self.base("attachment", when)
        e["attachment"] = {"type": "hook_additional_context", "content": ["ctx"]}
        self.raw(e)

    def write(self, path: Path, tail: str = "") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for e in self.entries:
                f.write(json.dumps(e) + "\n")
            f.write(tail)
        return path


def raw_user(content: object) -> t.Entry:
    return {"type": "user", "message": {"role": "user", "content": content}}


def main_fixture() -> T:
    s = T()
    s.raw({"type": "permission-mode", "permissionMode": "default", "sessionId": "s"})
    s.user("Fix the parser", ts(90))
    a = s.base("attachment", ts(90))
    a["attachment"] = {"type": "skill_listing", "content": "skills"}
    s.raw(a)
    s.thinking(ts(89), "private reasoning")
    s.text(ts(89), "Looking at the parser.")
    s.tool(ts(89), "Read", file_path="/src/parser.py")
    s.tool_result(ts(89), "def parse(): SECRETWORD")
    s.tool(ts(88), "Bash", command="pytest -q\n  --tb=short", description="Run tests")
    s.tool_result(ts(88), "1 passed")
    s.text(ts(88), "Fixed.")
    s.user("Base directory for this skill: /x", ts(87), blocks=True, isMeta=True)
    s.user("<task-notification>\n<task-id>abc</task-id>\n</task-notification>", ts(87))
    s.user(
        "<command-message>work</command-message>\n<command-name>/work</command-name>\n"
        "<command-args>plan.md</command-args>",
        ts(86),
    )
    s.tool(ts(86), "Agent", description="Review the diff", prompt="long prompt", subagent_type="x")
    s.tool(ts(86), "mcp__notes__save", title="A title", content="body")
    s.tool(ts(86), "TaskList")
    s.text(ts(85), "Done:\n- one\n- two")
    s.user("Summary of earlier conversation", ts(85), isCompactSummary=True, isVisibleInTranscriptOnly=True)
    s.raw(raw_user("[Request interrupted by user]"))
    s.raw(raw_user([{"type": "text", "text": "[Request interrupted by user for tool use]"}]))
    s.raw(
        raw_user(
            "<command-name>/clear</command-name>\n<command-message>clear</command-message>\n<command-args></command-args>"
        )
    )
    s.raw(
        raw_user(
            "<command-name>/compact</command-name>\n<command-message>compact</command-message>\n"
            "<command-args></command-args>"
        )
    )
    s.raw(raw_user("<local-command-caveat>Caveat: generated by local commands</local-command-caveat>"))
    s.raw(raw_user("<local-command-stdout>Compacted</local-command-stdout>"))
    s.bookkeeping(ts(1))
    return s


MAIN_CONDENSED = """## User
Fix the parser

## Assistant
Looking at the parser.
Read: /src/parser.py
Bash: pytest -q --tb=short
Fixed.

## User
/work plan.md

## Assistant
Agent: Review the diff
mcp__notes__save: A title
TaskList
Done:
- one
- two
"""

# The condensed tail after e9, the "Fixed." text entry.
MAIN_AFTER_E9 = MAIN_CONDENSED[MAIN_CONDENSED.index("## User\n/work") :]


# --- condensing ---------------------------------------------------------------


def test_condense_keeps_prompts_text_and_one_line_per_tool_call(work: Path) -> None:
    entries = t.read_entries(main_fixture().write(work / "main.jsonl"))
    assert t.condense(entries) == MAIN_CONDENSED
    assert t.size(entries) == (len(MAIN_CONDENSED), 2)


def test_condense_after_an_entry(work: Path) -> None:
    entries = t.read_entries(main_fixture().write(work / "main.jsonl"))
    assert t.condense(entries, after="e9") == MAIN_AFTER_E9
    assert t.condense(entries, after="e5").split("\n\n")[0] == "## Assistant\nBash: pytest -q --tb=short\nFixed.", (
        "a tail starting mid-turn opens with the assistant section"
    )
    assert t.condense(entries, after="e17") == ""
    with pytest.raises(ValueError, match="unknown entry: nope"):
        t.condense(entries, after="nope")


def test_a_long_tool_target_is_truncated() -> None:
    long = T()
    long.user("go", ts(10))
    long.tool(ts(9), "Bash", command="x" * 500)
    line = t.condense(long.entries).splitlines()[-1]
    assert line.startswith("Bash: xxx")
    assert len(line) <= 220


def test_session_commands_and_interrupts_are_not_prompts(work: Path) -> None:
    cleared = T()
    cleared.user(
        "<command-name>/model</command-name>\n<command-message>model</command-message>\n"
        "<command-args>claude-opus-x</command-args>",
        ts(21),
    )
    cleared.user(
        "<command-name>/clear</command-name>\n<command-message>clear</command-message>\n<command-args></command-args>",
        ts(20),
    )
    cleared.user("[Request interrupted by user]", ts(19))
    cleared.user("Real question", ts(18))
    cleared.text(ts(17), "answer")
    path = cleared.write(work / "cleared.jsonl")
    assert t.scan(path).first_prompt == "Real question"
    assert t.size(cleared.entries)[1] == 1
    assert t.user_turns(cleared.entries) == 1


def command(name: str, args: str = "") -> str | None:
    return t.prompt_text(raw_user(f"<command-name>{name}</command-name>\n<command-args>{args}</command-args>"))


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("/model", "x"),
        ("/effort", "high"),
        ("/login", ""),
        ("/logout", ""),
        ("/config", ""),
        ("/chrome", ""),
        ("/reload-skills", ""),
        ("/feedback", "it broke"),
        ("/autocompact", "off"),
        ("/clear", ""),
    ],
)
def test_settings_and_session_commands_are_not_prompts(name: str, args: str) -> None:
    assert command(name, args) is None


def test_skill_commands_and_compact_with_instructions_stay_prompts() -> None:
    assert command("/work", "plan.md") == "/work plan.md"
    assert command("/compact", "keep the plan") == "/compact keep the plan"


def test_no_messages_condense_to_nothing() -> None:
    empty = T()
    empty.bookkeeping(ts(5))
    assert (t.condense(empty.entries), t.size(empty.entries)) == ("", (0, 0))


def test_truncated_and_malformed_lines_are_skipped(work: Path) -> None:
    s = T()
    s.user("first", ts(50))
    s.text(ts(49), "answer")
    path = s.write(work / "t.jsonl", tail='{"type":"assistant","uuid":"e9","mess')
    entries = t.read_entries(path)
    assert len(entries) == 2
    assert t.condense(entries) == "## User\nfirst\n\n## Assistant\nanswer\n"

    mid = work / "mid.jsonl"
    lines = path.read_text().splitlines()
    mid.write_text(lines[0] + "\nnot json\n" + lines[1] + "\n")
    assert len(t.read_entries(mid)) == 2


# --- chunking -----------------------------------------------------------------


def test_chunks_split_at_turn_boundaries() -> None:
    turns = [f"## User\nq{i}\n\n## Assistant\n" + "a" * 40 for i in range(5)]
    budget = 56  # tokens -> 140 chars; two 65-char turns fit, three do not
    chunks = t.chunk(turns, budget_tokens=budget)
    assert chunks == ["\n\n".join(turns[0:2]) + "\n", "\n\n".join(turns[2:4]) + "\n", turns[4] + "\n"]
    assert all(len(c) <= budget * t.CHARS_PER_TOKEN for c in chunks)
    assert t.chunk(turns, budget_tokens=10_000) == ["\n\n".join(turns) + "\n"]


def test_an_oversize_turn_splits_at_lines_and_loses_nothing() -> None:
    big = ["## User\nq\n\n## Assistant\n" + "\n".join(["b" * 30] * 10)]
    pieces = t.chunk(big, budget_tokens=40)  # 100 chars
    assert len(pieces) > 1
    assert all(len(p) <= 100 for p in pieces)
    assert "".join(pieces).replace("\n", "") == big[0].replace("\n", "")

    huge = ["## User\n" + "z" * 250]
    pieces = t.chunk(huge, budget_tokens=40)
    assert all(len(p) <= 100 for p in pieces), "a single line over the budget is hard-split"
    assert "".join(pieces).replace("\n", "") == huge[0].replace("\n", "")


def test_a_token_is_two_and_a_half_characters() -> None:
    assert t.chunk(["x" * 249], budget_tokens=100) == ["x" * 249 + "\n"], "249 characters and a newline fit"
    assert len(t.chunk(["x" * 250], budget_tokens=100)) == 2, "250 and a newline do not"


def test_chunk_edges() -> None:
    assert t.chunk([], budget_tokens=10) == []
    for bad in (0, -5):
        with pytest.raises(ValueError):
            t.chunk([], budget_tokens=bad)
    assert t.CHUNK_TOKEN_BUDGET <= 120_000, "the default budget leaves headroom in a 200k window"


# --- eligibility --------------------------------------------------------------


def write_session(root: Path, project_dir: str, sid: str, builder: T) -> Path:
    return builder.write(root / project_dir / f"{sid}.jsonl")


def quiet_session(cwd: str = "/work/alpha", entrypoint: str = "cli", last: int = 40) -> T:
    s = T(cwd=cwd, entrypoint=entrypoint)
    s.user("hello", ts(last + 5))
    s.text(ts(last), "hi")
    return s


def build_listing_root(work: Path) -> tuple[Path, Path]:
    root = work / "projects"
    repo = work / "repo"
    (repo / ".worktrees" / "feat" / "alive").mkdir(parents=True)

    late = quiet_session()
    late.bookkeeping(ts(1))  # bookkeeping written long after the last message
    write_session(root, "-work-alpha", "s-quiet", late)
    write_session(root, "-work-alpha", "s-busy", quiet_session(last=10))
    write_session(root, "-work-alpha", "s-sdk", quiet_session(entrypoint="sdk-cli"))
    write_session(root, "-work-alpha", "s-sdkts", quiet_session(entrypoint="sdk-ts"))
    write_session(root, "-work-alpha", "s-desktop", quiet_session(entrypoint="claude-desktop"))
    write_session(root, "-work-alpha", "s-mcp", quiet_session(entrypoint="mcp"))
    noep = quiet_session()
    for e in noep.entries:
        del e["entrypoint"]
    write_session(root, "-work-alpha", "s-noep", noep)
    write_session(
        root, "-scratch", "s-scratch", quiet_session(cwd="/private/tmp/claude-501/-work-alpha/abc/scratchpad/auto")
    )
    write_session(root, "-scratch", "s-tmpscratch", quiet_session(cwd="/tmp/claude-501/-work-alpha/abc/scratchpad"))
    write_session(root, "-scratch", "s-notscratch", quiet_session(cwd="/private/tmp/claude-501/scratchpad-notes"))
    empty = T()
    empty.bookkeeping(ts(50))
    write_session(root, "-work-alpha", "s-empty", empty)
    write_session(root, "-work-alpha", "s-done", quiet_session())
    write_session(root, "-work-alpha", "s-resumed", quiet_session())
    write_session(root, "-repo", "s-gone", quiet_session(cwd=f"{repo}/.worktrees/feat/gone"))
    write_session(root, "-repo", "s-alive", quiet_session(cwd=f"{repo}/.worktrees/feat/alive"))
    write_session(root, "-work-orphan", "s-orphan", quiet_session(cwd="/work/orphan"))
    # Subagent transcripts live in a <session-id>/ subdirectory.
    quiet_session().write(root / "-work-alpha" / "s-quiet" / "subagents" / "agent-a1.jsonl")
    quiet_session().write(root / "-work-alpha" / "s-quiet" / "s-nested.jsonl")
    return root, repo


def recording_resolver(asked: list[tuple[str, str]]) -> t.Resolver:
    def resolve(session_id: str, cwd: str) -> str | None:
        asked.append((session_id, cwd))
        return None if cwd == "/work/orphan" else os.path.basename(cwd)

    return resolve


def test_listing_classifies_every_top_level_transcript(work: Path, now: datetime) -> None:
    root, repo = build_listing_root(work)
    asked: list[tuple[str, str]] = []
    summarized = {"s-done": now - timedelta(minutes=40), "s-resumed": now - timedelta(minutes=60)}
    listing = t.list_transcripts(root, now, QUIET, summarized.get, recording_resolver(asked))
    got = {info.session_id: (status, project) for info, status, project in listing}
    assert got == {
        "s-quiet": ("eligible", "alpha"),
        "s-busy": ("not-quiet", "alpha"),
        "s-sdk": ("non-interactive-entrypoint", None),
        "s-sdkts": ("non-interactive-entrypoint", None),
        "s-mcp": ("non-interactive-entrypoint", None),
        "s-desktop": ("eligible", "alpha"),
        "s-noep": ("no-entrypoint", None),
        "s-scratch": ("scratchpad-cwd", None),
        "s-tmpscratch": ("scratchpad-cwd", None),
        "s-notscratch": ("eligible", "scratchpad-notes"),
        "s-empty": ("no-messages", None),
        "s-done": ("unchanged", "alpha"),
        "s-resumed": ("eligible", "alpha"),
        "s-gone": ("eligible", "repo"),
        "s-alive": ("eligible", "alive"),
        "s-orphan": ("unresolved-project", None),
    }
    assert not any(i.session_id in ("agent-a1", "s-nested") for i, _, _ in listing)
    assert ("s-gone", str(repo)) in asked, "a deleted worktree resolves through its parent repo"
    assert ("s-alive", f"{repo}/.worktrees/feat/alive") in asked, "an existing worktree resolves as itself"

    info = next(i for i, _, _ in listing if i.session_id == "s-quiet")
    assert (info.last_message_at, info.last_message_uuid) == (ts(40), "e2"), (
        "quiet age comes from the last message, not bookkeeping"
    )
    stamps = [i.last_message_at for i, _, _ in listing if i.last_message_at]
    assert stamps == sorted(stamps), "listing is oldest first"


@pytest.mark.parametrize("entrypoint", ["sdk-cli", "mcp"])
def test_scanning_stops_at_a_non_interactive_entrypoint(work: Path, entrypoint: str) -> None:
    path = write_session(work, "p", "s", quiet_session(entrypoint=entrypoint))
    rest = iter(t.read_entries(path))
    assert (t.scan(path, rest).entrypoint, len(list(rest))) == (entrypoint, 1)


@pytest.mark.parametrize(
    ("entrypoint", "interactive"),
    [("cli", True), ("claude-desktop", True), ("sdk-cli", False), ("sdk-ts", False), ("mcp", False), (None, False)],
)
def test_only_cli_and_desktop_sessions_are_interactive(entrypoint: str | None, interactive: bool) -> None:
    assert t.is_interactive(entrypoint) is interactive


def test_naive_timestamps_are_utc() -> None:
    assert t.parse_time(NOW.strftime("%Y-%m-%dT%H:%M")) == NOW


# --- private files ------------------------------------------------------------


def test_private_files(work: Path) -> None:
    out = t.private_dir(work / "out" / "nested")
    t.write_private(out / "chunk.md", "text")
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert stat.S_IMODE((out / "chunk.md").stat().st_mode) == 0o600
    assert (out / "chunk.md").read_text() == "text"
    assert t.private_dir(out) == out, "an existing private directory is accepted"


def test_a_directory_others_can_read_is_refused(work: Path) -> None:
    loose = work / "loose"
    loose.mkdir()
    os.chmod(loose, 0o755)
    with pytest.raises(PermissionError, match="not a private directory"):
        t.private_dir(loose)
    plain = work / "file"
    plain.write_text("x")
    os.chmod(plain, 0o600)
    with pytest.raises(PermissionError, match="not a private directory"):
        t.private_dir(plain)


# --- helpers for the harness --------------------------------------------------


def test_kept_scans_and_keeps_in_one_pass(work: Path) -> None:
    path = write_session(work, "p", "s", quiet_session())
    entries: list[t.Entry] = []
    info = t.scan(path, t.kept(t.iter_entries(path), entries))
    assert entries == t.read_entries(path)
    assert info.entrypoint == "cli"


def test_kept_keeps_only_what_the_scan_read(work: Path) -> None:
    path = write_session(work, "p", "s", quiet_session(entrypoint="sdk-cli"))
    entries: list[t.Entry] = []
    t.scan(path, t.kept(t.iter_entries(path), entries))
    assert len(entries) == 1, "the scan stops at a non-interactive entrypoint, and so does the keeping"


@pytest.mark.parametrize(("text", "number"), [("1", 1), ("42", 42), (" 7 ", 7)])
def test_positive_int_takes_a_positive_number(text: str, number: int) -> None:
    assert t.positive_int(text) == number


@pytest.mark.parametrize("text", ["0", "-3", "", "1.5", "ten"])
def test_positive_int_refuses_anything_else(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="must be a positive integer"):
        t.positive_int(text)


# --- search -------------------------------------------------------------------


def build_search_root(work: Path) -> Path:
    root = work / "search-projects"
    a = T(cwd="/work/alpha", branch="feat/widget")
    a.user("Add the Widget cache\nwith details", "2026-03-01T10:00:00.000Z")
    a.text("2026-03-01T10:01:00.000Z", "The widget cache uses an LRU.")
    a.tool("2026-03-01T10:02:00.000Z", "Bash", command="grep zebra src")
    a.tool_result("2026-03-01T10:02:01.000Z", "zebra found in output")
    a.text("2026-03-01T10:03:00.000Z", "Widget done.")
    write_session(root, "-work-alpha", "sa", a)

    b = T(cwd="/work/beta")
    b.user("widget question", "2026-02-01T09:00:00.000Z")
    b.text("2026-02-01T09:00:30.000Z", "answer")
    write_session(root, "-work-beta", "sb", b)

    c = T(cwd="/work/gamma")
    c.user("Plan the trip", "2026-01-10T09:00:00.000Z")
    c.text("2026-01-12T09:00:00.000Z", "A quokka sighting.")
    c.text("2026-01-14T09:00:00.000Z", "Another quokka.")
    write_session(root, "-work-gamma", "sc", c)

    live = T(cwd="/work/alpha")  # the session running the search, still active
    live.user("search for selfquery notes", ts(2))
    live.tool(ts(1), "Bash", command="bog transcripts search selfquery")
    write_session(root, "-work-alpha", "s-live", live)

    sdk = T(cwd="/work/alpha", entrypoint="sdk-cli")
    sdk.user("widget observer prompt", "2026-03-02T09:00:00.000Z")
    write_session(root, "-work-alpha", "s-sdk", sdk)
    return root


def by_dir_name(session_id: str, cwd: str) -> str | None:
    return os.path.basename(cwd)


def rows(results: list[t.Result]) -> list[tuple[str, str, str, str, int]]:
    return [(r.session_id, r.date, r.branch, r.first_prompt, r.hits) for r in results]


def test_search_finds_user_and_assistant_text_case_insensitively(work: Path) -> None:
    root = build_search_root(work)
    assert rows(t.search_transcripts(root, "widget", resolve=by_dir_name)) == [
        ("sa", "2026-03-01", "feat/widget", "Add the Widget cache with details", 3),
        ("sb", "2026-02-01", "main", "widget question", 1),
    ]


def test_search_filters_by_project_and_inclusive_dates(work: Path) -> None:
    root = build_search_root(work)
    assert rows(t.search_transcripts(root, "widget", project="beta", resolve=by_dir_name)) == [
        ("sb", "2026-02-01", "main", "widget question", 1)
    ]
    assert [r.session_id for r in t.search_transcripts(root, "widget", since="2026-02-15", resolve=by_dir_name)] == [
        "sa"
    ]
    assert [r.session_id for r in t.search_transcripts(root, "widget", until="2026-02-01", resolve=by_dir_name)] == [
        "sb"
    ]


def test_search_skips_tool_calls_and_tool_output(work: Path) -> None:
    assert t.search_transcripts(build_search_root(work), "zebra", resolve=by_dir_name) == []


def test_a_result_is_dated_by_its_first_hit_in_range(work: Path) -> None:
    root = build_search_root(work)
    assert rows(t.search_transcripts(root, "quokka", resolve=by_dir_name)) == [
        ("sc", "2026-01-12", "main", "Plan the trip", 2)
    ]
    assert rows(t.search_transcripts(root, "quokka", since="2026-01-13", resolve=by_dir_name)) == [
        ("sc", "2026-01-14", "main", "Plan the trip", 1)
    ]


def test_search_reads_each_transcript_once(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = build_search_root(work)
    opened: list[str] = []
    real_iter_entries = t.iter_entries

    def recording(path: t.StrPath) -> Iterator[t.Entry]:
        opened.append(Path(path).name)
        return real_iter_entries(path)

    monkeypatch.setattr(t, "iter_entries", recording)
    t.search_transcripts(root, "widget", resolve=by_dir_name)
    assert sorted(opened) == sorted(["sa.jsonl", "sb.jsonl", "sc.jsonl", "s-live.jsonl", "s-sdk.jsonl"])


def test_search_leaves_out_the_excluded_session(work: Path) -> None:
    root = build_search_root(work)
    assert [r.session_id for r in t.search_transcripts(root, "selfquery", resolve=by_dir_name)] == ["s-live"]
    assert t.search_transcripts(root, "selfquery", resolve=by_dir_name, exclude_session="s-live") == []


def test_every_term_must_appear_in_one_entry(work: Path) -> None:
    assert rows(t.search_transcripts(build_search_root(work), "widget cache", resolve=by_dir_name)) == [
        ("sa", "2026-03-01", "feat/widget", "Add the Widget cache with details", 2)
    ]


def test_a_query_with_no_terms_is_refused(work: Path) -> None:
    with pytest.raises(ValueError, match="empty query"):
        t.search_transcripts(build_search_root(work), " ", resolve=by_dir_name)


def test_a_result_formats_as_one_tab_separated_line() -> None:
    result = t.Result("id", "2026-01-01", "b", "tab\there", 2)
    assert t.format_result(result) == "id\t2026-01-01\tb\ttab here\t2"


def test_the_project_filter_counts_live_worktrees_as_their_repo(work: Path) -> None:
    root = work / "search-projects"
    repo = work / "repo"
    cwds = {
        "s-main": repo,
        "s-sibling": work / "repo-worktrees" / "feat",
        "s-claude": repo / ".claude" / "worktrees" / "feat",
        "s-dot": repo / ".worktrees" / "feat",
        "s-nested": work / "repo-worktrees" / "feat" / ".claude" / "worktrees" / "spike",
    }
    for sid, cwd in cwds.items():
        cwd.mkdir(parents=True, exist_ok=True)
        s = T(cwd=str(cwd))
        s.user("lantern work", "2026-03-01T10:00:00.000Z")
        write_session(root, "p", sid, s)
    assert sorted(r.session_id for r in t.search_transcripts(root, "lantern", project="repo")) == sorted(cwds)


def test_search_skips_a_transcript_removed_since_the_listing(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = build_search_root(work)
    listed = t.top_level_transcripts(root)

    def listing(_: t.StrPath) -> list[Path]:
        return [*listed, root / "p" / "gone.jsonl"]

    monkeypatch.setattr(t, "top_level_transcripts", listing)
    assert [r.session_id for r in t.search_transcripts(root, "widget", resolve=by_dir_name)] == ["sa", "sb"]


# --- the active conversation, reminders and tool results ---------------------


def linked(uid: str, parent: str | None, kind: str = "user", content: object = "", **extra: object) -> t.Entry:
    """An entry with Claude Code's parent link; content goes in its message."""
    e: t.Entry = {"type": kind, "uuid": uid, "parentUuid": parent, "message": {"role": kind, "content": content}}
    e.update(extra)
    return e


def uuids(entries: list[t.Entry]) -> list[str]:
    return [str(e.get("uuid")) for e in entries]


def test_a_rewound_prompt_and_everything_after_it_are_not_active() -> None:
    # Rewinding to before p2 makes p3 a second child of a1; p2's branch is abandoned.
    entries: list[t.Entry] = [
        linked("p1", None, content="first"),
        linked("a1", "p1", "assistant", [{"type": "text", "text": "ok"}]),
        linked("p2", "a1", content="abandoned"),
        linked("a2", "p2", "assistant", [{"type": "text", "text": "abandoned reply"}]),
        {"type": "file-history-snapshot", "messageId": "x"},
        linked("p3", "a1", content="instead"),
        linked("a3", "p3", "assistant", [{"type": "text", "text": "kept"}]),
    ]
    assert uuids(t.active(entries)) == ["p1", "a1", "None", "p3", "a3"]


def test_a_rewind_to_the_first_prompt_drops_the_first_branch() -> None:
    entries = [
        linked("p1", None, content="abandoned"),
        linked("a1", "p1", "assistant", [{"type": "text", "text": "x"}]),
        linked("p2", None, content="instead"),
    ]
    assert uuids(t.active(entries)) == ["p2"]


def test_parallel_tool_calls_off_the_parent_chain_stay_active() -> None:
    # Claude Code hangs the next step off the first call's result, so the
    # second call and its result sit on a side branch that is not a rewind.
    entries = [
        linked("p1", None, content="go"),
        linked(
            "c1", "p1", "assistant", [{"type": "tool_use", "id": "t1", "name": "Read", "input": dict[str, object]()}]
        ),
        linked(
            "c2", "c1", "assistant", [{"type": "tool_use", "id": "t2", "name": "Read", "input": dict[str, object]()}]
        ),
        linked("r2", "c2", content=[{"type": "tool_result", "tool_use_id": "t2", "content": "two"}]),
        linked("r1", "c1", content=[{"type": "tool_result", "tool_use_id": "t1", "content": "one"}]),
        linked("a1", "r1", "assistant", [{"type": "text", "text": "done"}]),
    ]
    assert uuids(t.active(entries)) == ["p1", "c1", "c2", "r2", "r1", "a1"]


def test_the_active_chain_crosses_a_compaction_through_its_logical_parent() -> None:
    entries = [
        linked("p1", None, content="early"),
        linked("p1x", "p1", content="abandoned"),
        linked("p2", "p1", content="kept"),
        linked("b", None, "system", subtype="compact_boundary", logicalParentUuid="p2"),
        linked("s", "b", content="summary", isCompactSummary=True),
        linked("p3", "s", content="later"),
    ]
    assert uuids(t.active(entries)) == ["p1", "p2", "b", "s", "p3"]


def test_entries_without_parent_links_are_all_active() -> None:
    s = main_fixture()
    assert t.active(s.entries) == s.entries


def test_system_reminders_are_stripped_and_the_rest_kept() -> None:
    text = "Fix it<system-reminder>\nInjected by a hook\n</system-reminder> please\n<system-reminder>unclosed"
    assert t.strip_reminders(text) == "Fix it please\n"


def test_a_tool_results_text_joins_its_text_parts() -> None:
    assert t.result_text({"type": "tool_result", "content": "plain"}) == "plain"
    parts: list[object] = [
        {"type": "text", "text": "one"},
        {"type": "image", "source": {}},
        {"type": "text", "text": "two"},
    ]
    assert t.result_text({"type": "tool_result", "content": parts}) == "one\ntwo"
    assert t.result_text({"type": "tool_result"}) == ""


def test_a_compaction_names_the_entries_it_preserves() -> None:
    boundary = linked(
        "b",
        None,
        "system",
        subtype="compact_boundary",
        compactMetadata={
            "preservedSegment": {"headUuid": "h", "anchorUuid": "s", "tailUuid": "z"},
            "preservedMessages": {"uuids": ["h", "m"], "allUuids": ["h", "m", "z"]},
        },
    )
    assert t.is_boundary(boundary) and not t.is_boundary(linked("x", None))
    assert t.preserved(boundary) == {"h", "m", "z"}
    assert t.preserved(linked("b2", None, "system", subtype="compact_boundary")) == set()
