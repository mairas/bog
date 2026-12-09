"""Transcript fixtures are synthetic, shaped like Claude Code's jsonl entries."""

from __future__ import annotations

import argparse
import json
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from bog import cli, render
from bog import transcripts as t
from bog.store import files
from bog.store.files import Memory
from tests.conftest import NOW
from tests.eval.builder import T as BuiltT
from tests.test_mask import GITHUB_TOKEN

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


def test_the_head_scan_names_a_session_from_its_opening_lines(work: Path) -> None:
    s = T(cwd="/work/beta", branch="feat/x")
    s.user("first question", ts(50))
    s.text(ts(49), "x" * 5000)
    s.user("second question", ts(48))
    path = write_session(work, "p", "s", s)
    info = t.scan_head(path, first=256)
    assert (info.entrypoint, info.cwd, info.branch, info.first_prompt, info.first_message_at) == (
        "cli",
        "/work/beta",
        "feat/x",
        "first question",
        ts(50),
    )
    assert info.last_message_at == ts(50), "only the opening lines were read"


def test_the_head_scan_reads_further_until_the_first_prompt(work: Path) -> None:
    s = T()
    s.tool_result(ts(51), "y" * 3000)
    s.user("the prompt", ts(50))
    path = write_session(work, "p", "s", s)
    assert t.scan_head(path, first=256).first_prompt == "the prompt"
    assert t.scan_head(path, first=256, limit=1024).first_prompt is None


def test_the_head_scan_stops_at_a_non_interactive_entrypoint(work: Path) -> None:
    path = write_session(work, "p", "s", quiet_session(entrypoint="sdk-cli"))
    assert t.scan_head(path).entrypoint == "sdk-cli"


def test_the_head_scan_skips_a_line_still_being_written(work: Path) -> None:
    path = work / "s.jsonl"
    entry = json.dumps({"type": "user", "entrypoint": "cli", "timestamp": ts(5), "message": {"content": "hi"}})
    path.write_text('{"type": "user", "entrypoint": "cli", "mess')
    assert t.scan_head(path).entrypoint is None
    path.write_text(entry + "\n")
    assert t.scan_head(path).first_prompt == "hi"


def test_a_session_names_its_transcript_by_id_or_by_path(work: Path) -> None:
    path = write_session(work, "p", "s1", quiet_session())
    assert t.transcript_of("s1", work) == path
    assert t.transcript_of(str(path), work / "elsewhere") == path
    assert t.transcript_of("s*", work) is None
    assert t.transcript_of("s2", work) is None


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


# --- bog's own calls ----------------------------------------------------------
#
# Shapes as Claude Code writes them: an MCP result is a list of text blocks,
# with `is_error` set on a failed call and the error as a string; a Bash
# result is a string of the command's output. `api-request-blob` entries,
# without uuid or timestamp, repeat calls and results. A subagent writes
# `<session>/subagents/agent-<id>.jsonl` beside `agent-<id>.meta.json`, whose
# `toolUseId` is the parent's Agent call; a fork's transcript opens with a
# `fork-context-ref` entry that has no timestamp.

MCP = "mcp__plugin_bog_bog__"
CALL_SESSION = "11111111-2222-4333-8444-555555555555"


def stored(memory_id: int, when: datetime = NOW, body: str = "", superseded_by: int | None = None) -> Memory:
    return Memory(
        id=memory_id,
        kind="learning",
        title=f"Title {memory_id}",
        summary=f"Summary of {memory_id}",
        created=when - timedelta(days=2),
        written_at=when - timedelta(days=2),
        source={"type": "explicit"},
        superseded_by=superseded_by,
        body=body,
    )


def mcp_result(text: str) -> list[object]:
    return [{"type": "text", "text": text}]


def search_output(*memories: Memory) -> str:
    return render.recall_block(memories, NOW)


def calls_of(path: Path) -> list[t.BogCall]:
    found = t.TranscriptCalls(path)
    found.update()
    return found.calls


def blob(entry: t.Entry) -> t.Entry:
    """An api-request-blob copy of an entry's message."""
    return {"type": "api-request-blob", "hash": "h", "sessionId": CALL_SESSION, "message": entry["message"]}


def test_a_search_recalls_the_ids_opening_its_lines_not_those_its_summaries_cite(work: Path) -> None:
    s = BuiltT(session=CALL_SESSION)
    s.prompt("what do we know")
    tid = s.call(MCP + "search", query="parser bug")
    cited = replace(stored(12), summary="Replaces bog:13, see bog:14")
    s.result(tid, mcp_result(search_output(stored(11), cited)))
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.action, call.argument, call.ids, call.pending, call.error) == (
        "search",
        "parser bug",
        (11, 12),
        False,
        False,
    )
    assert call.at == s.entries[1]["timestamp"] and call.tool_use_id == tid


def test_a_get_recalls_only_its_own_id(work: Path) -> None:
    s = BuiltT()
    tid = s.call(MCP + "get", id="21")
    memory = stored(21, body="Builds on bog:23.")
    s.result(tid, mcp_result(render.detail(memory, NOW, 22)))
    s.result(s.call(MCP + "get", id=24), mcp_result(render.detail(stored(24), NOW, None)))
    first, second = calls_of(s.write(work / "s.jsonl"))
    assert (first.action, first.argument, first.ids) == ("get", "21", (21,))
    assert (second.argument, second.ids) == ("24", (24,))


def test_a_failed_get_or_save_recalls_nothing(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "get", id=99), "Error executing tool get: no memory bog:99", is_error=True)
    s.result(s.call(MCP + "save", kind="learning"), "Error executing tool save: title missing", is_error=True)
    get, save = calls_of(s.write(work / "s.jsonl"))
    assert (get.ids, get.error, get.pending) == ((), True, False)
    assert (save.action, save.ids, save.error) == ("save", (), True)


VALIDATION_ERROR = (
    "Error executing tool save: 2 validation errors for saveArguments\n"
    "title\n"
    "  Field required [type=missing, input_value={'kind': 'learning'}, input_type=dict]\n"
    "    For further information visit https://errors.pydantic.dev/2.14/v/missing\n"
    "scope\n"
    "  Input should be a valid list [type=list_type, input_value='repo:a/b', input_type=str]\n"
    "    For further information visit https://errors.pydantic.dev/2.14/v/list_type\n"
    "\n"
    "This tool's input schema was not in your prompt, so check it before retrying.\n"
)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (VALIDATION_ERROR, "title: Field required; scope: Input should be a valid list"),
        (
            "1 validation error for getArguments\nid\n  Input should be a valid integer [type=int_type]\n",
            "id: Input should be a valid integer",
        ),
        ("store locked", "store locked"),
        ("Error executing tool get: no memory bog:99", "no memory bog:99"),
        ("\n\n  Error executing tool search: index busy, try again.\nTraceback follows\n", "index busy, try again."),
        ("", ""),
        ("  \n ", ""),
    ],
)
def test_a_failed_call_keeps_why_in_one_line(work: Path, text: str, reason: str) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "save", kind="learning"), text, is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.error, call.reason) == (True, reason)


@pytest.mark.parametrize(
    ("command", "output", "reason"),
    [
        ("bog get 54", "Exit code 1\nbog: no memory bog:54", "no memory bog:54"),
        ("cd /tmp/x && bog get 9", "Exit code 1\nstarting\nbog: no memory bog:9\nmore", "no memory bog:9"),
        (
            "bog search tide && false",
            "Exit code 1\nbog:12  2026-11-02  learning  Tide tables\n    Read them at dawn",
            "",
        ),
        ("env | sort; bog get 5", "Exit code 1\nACME_CRED=Zx9qk2LmPw\nHOME=/home/u", ""),
    ],
)
def test_a_failed_bash_calls_reason_is_bogs_own_error_line(work: Path, command: str, output: str, reason: str) -> None:
    s = BuiltT()
    s.result(s.call("Bash", command=command), output, is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.error, call.reason) == (True, reason)


def test_bash_takes_the_last_error_line_not_a_memorys_or_a_warning(work: Path) -> None:
    s = BuiltT()
    output = "Exit code 1\nbog: quoted in a memory body\nbog: no memory bog:999\nbog: warning: index rebuilt"
    s.result(s.call("Bash", command="bog get 999"), output, is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert call.reason == "no memory bog:999"


def test_several_bog_commands_in_one_bash_call_get_no_reason(work: Path) -> None:
    s = BuiltT()
    output = "Exit code 1\nbog:5 learning 2026-01-01 Tide cache\nbog: no memory bog:9"
    s.result(s.call("Bash", command="bog get 5; bog get 9"), output, is_error=True)
    calls = calls_of(s.write(work / "s.jsonl"))
    assert [(c.error, c.reason) for c in calls] == [(True, ""), (True, "")]


def test_a_bash_error_line_is_masked(work: Path) -> None:
    s = BuiltT()
    s.result(s.call("Bash", command="bog get 5"), f"Exit code 1\nbog: token={GITHUB_TOKEN} refused", is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert call.reason.startswith("token=") and GITHUB_TOKEN not in call.reason


def test_a_failed_calls_reason_is_masked_and_uncut(work: Path) -> None:
    s = BuiltT()
    long = "x" * 400
    text = f"Error executing tool save: token={GITHUB_TOKEN} refused {long}"
    s.result(s.call(MCP + "save", kind="learning"), [{"type": "text", "text": text}], is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert GITHUB_TOKEN not in call.reason and call.reason.endswith(long)


def test_a_validation_reason_never_repeats_the_input(work: Path) -> None:
    s = BuiltT()
    text = VALIDATION_ERROR.replace("'repo:a/b'", "'private words'")
    s.result(s.call(MCP + "save", kind="learning"), text, is_error=True)
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert "input_value" not in call.reason and "private words" not in call.reason


def test_a_successful_call_has_no_reason(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "save", kind="learning", title="T", summary="S"), mcp_result("bog:31 saved"))
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.error, call.reason) == (False, "")


def test_a_save_names_the_memory_it_wrote(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "save", kind="learning", title="T", summary="S"), mcp_result("bog:31 supersedes bog:30"))
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.action, call.ids) == ("save", (31,))


def cli_search_output(*memories: Memory) -> str:
    return "\n".join(cli.line(m) for m in memories) + "\n"


@pytest.mark.parametrize(
    "command",
    [
        "bog search parser bug",
        "bog search parser bug | head -20",
        "cd /work/alpha && bog search parser bug 2>&1",
        "BOG_X=1 ~/.local/bin/bog --root /tmp/r search parser bug --limit 5",
    ],
)
def test_a_bash_search_recalls_the_ids_opening_its_lines(work: Path, command: str) -> None:
    s = BuiltT()
    cited = replace(stored(42), summary="see bog:43")
    s.result(s.call("Bash", command=command), cli_search_output(stored(41), cited))
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.action, call.argument, call.ids) == ("search", "parser bug", (41, 42))


def test_a_bash_get_recalls_its_id_only_when_the_file_was_printed(work: Path) -> None:
    s = BuiltT()
    s.result(s.call("Bash", command="bog get 51"), files.render(stored(51, body="see bog:52")))
    s.result(s.call("Bash", command="bog get 53 | head -5"), "bog: no memory bog:53")
    s.result(s.call("Bash", command="bog get 54"), "bog: no memory bog:54", is_error=True)
    found, piped, failed = calls_of(s.write(work / "s.jsonl"))
    assert (found.action, found.argument, found.ids) == ("get", "51", (51,))
    assert (piped.ids, failed.ids, failed.error) == ((), (), True)


@pytest.mark.parametrize(
    "command",
    [
        "bog list",
        "bog list --kind learning",
        "grep -rn 'bog search' src",
        "echo bog search x",
        "cat > notes.md <<'EOF'\nbog search inside a heredoc\nbog get 5\nEOF\nwc -l notes.md",
        "gh pr edit 3 --body \"$(cat <<'EOF'\nRun `bog search x`\nEOF\n)\"",
    ],
)
def test_a_bash_command_that_runs_no_bog_recall_is_not_listed(work: Path, command: str) -> None:
    s = BuiltT()
    s.result(s.call("Bash", command=command), "bog:7  2026-01-01  learning  x\n    y\n")
    assert calls_of(s.write(work / "s.jsonl")) == []


def test_other_tools_are_not_listed(work: Path) -> None:
    s = BuiltT()
    s.result(s.call("mcp__notes__search", query="x"), mcp_result(search_output(stored(1))))
    s.result(s.call("Grep", pattern="bog"), "bog:1")
    s.result(s.call(MCP + "unknown", query="x"), "x")
    assert calls_of(s.write(work / "s.jsonl")) == []


def test_a_transcript_lookup_has_its_subcommand_and_masked_argument_and_no_ids(work: Path) -> None:
    token = GITHUB_TOKEN
    s = BuiltT()
    s.result(s.call("Bash", command=f"bog transcripts condense /tmp/{token}.jsonl --out-dir /tmp/o"), "bog:9 x")
    s.result(s.call("Bash", command='bog transcripts search "parser bug" --since 2026-03-01'), "bog:9 x")
    condense, search = calls_of(s.write(work / "s.jsonl"))
    assert condense.action == "transcripts" and condense.ids == ()
    assert condense.argument.startswith("condense /tmp/") and token not in condense.argument
    assert (search.action, search.argument, search.ids) == ("transcripts", "search parser bug", ())


def test_a_call_without_a_result_is_pending(work: Path) -> None:
    s = BuiltT()
    s.call(MCP + "search", query="x")
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert (call.pending, call.ids) == (True, ())


def test_an_entry_written_twice_api_request_blobs_and_a_second_result_count_once(work: Path) -> None:
    s = BuiltT()
    tid = s.call(MCP + "search", query="x")
    call_entry = s.entries[-1]
    result_entry = s.result(tid, mcp_result(search_output(stored(1))))
    s.entries += [dict(call_entry), blob(call_entry), blob(result_entry)]
    s.result(tid, mcp_result(search_output(stored(2))))  # a later result for the same call: the first wins
    [call] = calls_of(s.write(work / "s.jsonl"))
    assert call.ids == (1,)


def test_a_line_written_in_two_parts_is_read_once_complete(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "get", id=1), mcp_result(render.detail(stored(1), NOW, None)))
    tid = s.call(MCP + "search", query="later")
    path = s.write(work / "s.jsonl")
    tail = json.dumps(s.result(tid, mcp_result(search_output(stored(2))))) + "\n"
    found = t.TranscriptCalls(path)
    with path.open("a") as f:
        f.write(tail[:40])
    found.update()
    assert [c.pending for c in found.calls] == [False, True]
    assert found.offset == path.stat().st_size - 40
    with path.open("a") as f:
        f.write(tail[40:])
    found.update()
    assert [(c.pending, c.ids) for c in found.calls] == [(False, (1,)), (False, (2,))]


def test_reading_from_a_saved_offset_gives_what_a_full_read_gives(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "search", query="one"), mcp_result(search_output(stored(1))))
    tid = s.call(MCP + "get", id=2)
    path = s.write(work / "s.jsonl")
    found = t.TranscriptCalls(path)
    found.update()
    s.result(tid, mcp_result(render.detail(stored(2), NOW, None)))
    s.result(s.call("Bash", command="bog search two"), cli_search_output(stored(3)))
    s.write(path)
    found.update()
    assert found.calls == calls_of(path)
    assert (found.first_at, found.last_at) == (s.entries[0]["timestamp"], s.entries[-1]["timestamp"])


def test_bytes_fed_by_the_caller_are_parsed_up_to_the_last_newline(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "get", id=1), mcp_result(render.detail(stored(1), NOW, None)))
    data = s.write(work / "s.jsonl").read_bytes()
    found = t.TranscriptCalls(work / "s.jsonl")
    assert found.feed(data[:-3]) == data[:-3].rindex(b"\n") + 1
    assert found.calls[0].pending
    assert found.feed(data[found.offset :]) == len(data) - data[:-3].rindex(b"\n") - 1
    assert found.calls[0].ids == (1,) and found.offset == len(data)


def test_an_unreadable_line_leaves_the_earlier_recalls(work: Path) -> None:
    s = BuiltT()
    s.result(s.call(MCP + "get", id=1), mcp_result(render.detail(stored(1), NOW, None)))
    path = s.write(work / "s.jsonl")
    with path.open("a") as f:
        f.write('{"type": "assistant", "message": \n{"truncat')
    assert [c.ids for c in calls_of(path)] == [(1,)]


# --- subagent runs --------------------------------------------------------------


def write_meta(path: Path, **fields: object) -> None:
    path.write_text(json.dumps(fields))


def subagent(
    session_dir: Path, agent_id: str, start: datetime, meta: Mapping[str, object] | None, fork: bool = False
) -> BuiltT:
    """A subagent transcript builder; its meta file is written now when given."""
    run = BuiltT(session=CALL_SESSION, start=start)
    # Real uuids and call ids are unique across a session's transcripts; the builder's restart at 1.
    run.n = run.tools = 1000 * int(agent_id[1:])
    if fork:
        run.entries.append(
            {"type": "fork-context-ref", "agentId": agent_id, "parentSessionId": CALL_SESSION, "parentLastUuid": "e1"}
        )
    run.prompt("the task")
    (session_dir / "subagents").mkdir(parents=True, exist_ok=True)
    if meta is not None:
        write_meta(session_dir / "subagents" / f"agent-{agent_id}.meta.json", **meta)
    return run


def session_files(work: Path) -> tuple[BuiltT, Path, Path]:
    main = BuiltT(session=CALL_SESSION)
    main.prompt("look it up")
    path = work / "proj" / f"{CALL_SESSION}.jsonl"
    return main, path, work / "proj" / CALL_SESSION


def session_calls(path: Path) -> t.SessionCalls:
    found = t.SessionCalls(path)
    found.update()
    return found


def test_subagent_runs_are_listed_with_or_without_recalls(work: Path) -> None:
    main, path, directory = session_files(work)
    launch = main.call("Agent", description="Find memories", subagent_type="bog:bog-recall", prompt="p")
    main.call("Agent", description="Review", subagent_type="general-purpose", prompt="p")
    main.write(path)
    meta = {"agentType": "bog:bog-recall", "description": "Find memories", "toolUseId": launch, "finished": True}
    recall = subagent(directory, "a1", main.clock, meta)
    recall.result(recall.call(MCP + "search", query="x"), mcp_result(search_output(stored(5))))
    recall.write(directory / "subagents" / "agent-a1.jsonl")
    plain = subagent(
        directory, "a2", main.clock + timedelta(minutes=1), {"agentType": "general-purpose", "description": "Review"}
    )
    plain.text("done")
    plain.write(directory / "subagents" / "agent-a2.jsonl")
    found = session_calls(path)
    assert found.main.calls == []
    first, second = found.runs
    assert (first.agent_id, first.agent_type, first.description, first.finished) == (
        "a1",
        "bog:bog-recall",
        "Find memories",
        True,
    )
    assert [c.ids for c in first.calls.calls] == [(5,)]
    assert first.launched_at == main.entries[1]["timestamp"]
    assert (first.started, first.ended) == (first.launched_at, recall.entries[-1]["timestamp"])
    assert (second.agent_type, second.calls.calls, second.finished, second.launched_at) == (
        "general-purpose",
        [],
        False,
        None,
    )
    assert second.started == plain.entries[0]["timestamp"]


def test_a_subagent_without_a_meta_file_is_of_unknown_type(work: Path) -> None:
    main, path, directory = session_files(work)
    main.write(path)
    run = subagent(directory, "a3", main.clock, None)
    run.write(directory / "subagents" / "agent-a3.jsonl")
    [found] = session_calls(path).runs
    assert (found.agent_id, found.agent_type, found.description) == ("a3", None, None)


def test_a_fork_spans_from_its_first_timestamped_entry_and_skips_repeated_parent_entries(work: Path) -> None:
    main, path, directory = session_files(work)
    main.result(main.call(MCP + "get", id=1), mcp_result(render.detail(stored(1), NOW, None)))
    main.write(path)
    fork = subagent(
        directory, "a4", main.clock + timedelta(minutes=1), {"agentType": "fork", "isFork": True}, fork=True
    )
    fork.entries[1:1] = [dict(main.entries[1]), dict(main.entries[2])]
    fork.write(directory / "subagents" / "agent-a4.jsonl")
    [run] = session_calls(path).runs
    assert run.calls.calls == []
    assert run.started == fork.entries[3]["timestamp"]


def test_a_nested_subagent_is_its_own_run(work: Path) -> None:
    main, path, directory = session_files(work)
    main.write(path)
    outer = subagent(directory, "a5", main.clock, {"agentType": "general-purpose", "description": "Outer"})
    inner_launch = outer.call("Agent", description="Inner", subagent_type="bog:bog-recall", prompt="p")
    outer.write(directory / "subagents" / "agent-a5.jsonl")
    meta = {
        "agentType": "bog:bog-recall",
        "description": "Inner",
        "toolUseId": inner_launch,
        "parentAgentId": "a5",
        "spawnDepth": 2,
    }
    inner = subagent(directory, "a6", outer.clock, meta)
    inner.result(inner.call(MCP + "get", id=8), mcp_result(render.detail(stored(8), NOW, None)))
    inner.write(directory / "subagents" / "agent-a6.jsonl")
    outer_run, inner_run = session_calls(path).runs
    assert (outer_run.agent_id, inner_run.agent_id) == ("a5", "a6")
    assert inner_run.launched_at == outer.entries[-1]["timestamp"]
    assert [c.ids for c in inner_run.calls.calls] == [(8,)]


def test_an_unfinished_run_is_running_only_while_its_transcript_is_fresh(work: Path) -> None:
    main, path, directory = session_files(work)
    main.write(path)
    run = subagent(directory, "a7", main.clock, {"agentType": "general-purpose", "description": "Long"})
    run_path = run.write(directory / "subagents" / "agent-a7.jsonl")
    now = NOW
    stale = (now - timedelta(minutes=10)).timestamp()
    os.utime(run_path, (stale, stale))
    os.utime(path, (stale, stale))
    found = session_calls(path)
    assert not found.runs[0].running(now)
    fresh = (now - timedelta(minutes=1)).timestamp()
    os.utime(run_path, (fresh, fresh))
    found.update()
    assert found.runs[0].running(now)
    write_meta(directory / "subagents" / "agent-a7.meta.json", agentType="general-purpose", finished=True)
    found.update()
    assert not found.runs[0].running(now) and found.runs[0].finished


def test_a_run_appearing_later_is_added_and_existing_runs_are_read_from_their_offset(work: Path) -> None:
    main, path, directory = session_files(work)
    main.write(path)
    first = subagent(directory, "a8", main.clock, {"agentType": "general-purpose"})
    tid = first.call(MCP + "search", query="x")
    first_path = first.write(directory / "subagents" / "agent-a8.jsonl")
    found = session_calls(path)
    assert [c.pending for c in found.runs[0].calls.calls] == [True]
    first.result(tid, mcp_result(search_output(stored(3))))
    first.write(first_path)
    later = subagent(directory, "a9", first.clock, {"agentType": "general-purpose"})
    later.write(directory / "subagents" / "agent-a9.jsonl")
    found.update()
    assert [r.agent_id for r in found.runs] == ["a8", "a9"]
    assert found.runs[0].calls.calls[0].ids == (3,)


# --- a subagent's task --------------------------------------------------------------


def test_a_subagents_transcript_is_beside_its_parents(work: Path) -> None:
    parent = work / "proj" / f"{CALL_SESSION}.jsonl"
    expected = work / "proj" / CALL_SESSION / "subagents" / "agent-a1b2.jsonl"
    assert t.subagent_transcript(parent, "a1b2") == expected


def test_a_subagents_task_is_its_first_lines_text(work: Path) -> None:
    path = work / "agent-a1.jsonl"
    first = {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "Fix the pump driver."}}
    reply = {"type": "assistant", "message": {"role": "assistant", "content": "On it."}}
    path.write_text(json.dumps(first) + "\n" + json.dumps(reply) + "\n")
    assert t.task_text(path) == "Fix the pump driver."


def test_a_built_subagent_runs_task_is_read(work: Path) -> None:
    run = subagent(work / "proj" / CALL_SESSION, "a1", NOW, None)
    assert t.task_text(run.write(work / "agent-a1.jsonl")) == "the task"


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        '{"type": "user", "message": {"role": "user", "content": "half a li',
        json.dumps({"type": "fork-context-ref", "agentId": "a1"}) + "\n",
        json.dumps({"type": "user", "message": {"role": "user", "content": "  "}}) + "\n",
    ],
    ids=["missing", "empty", "partial-line", "fork", "blank"],
)
def test_a_subagent_with_no_task_line_yet_has_no_task(work: Path, text: str | None) -> None:
    path = work / "agent-a1.jsonl"
    if text is not None:
        path.write_text(text)
    assert t.task_text(path) is None


# --- the directories a session worked in -------------------------------------


@pytest.fixture
def user_home(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = work / "home"
    monkeypatch.setenv("HOME", str(home))
    return home


def worked_in(*commands: str, cwd: str = "/work/a", skip: tuple[str, ...] = ()) -> list[str]:
    s = BuiltT(cwd=cwd)
    for command in commands:
        s.tool("Bash", command=command)
    return t.touched_dirs(s.entries, skip)


def test_each_working_directory_the_entries_record_is_touched() -> None:
    s = BuiltT(cwd="/work/a")
    s.prompt("start")
    s.cwd = "/work/b"
    s.text("moved")
    s.cwd = "/work/a"
    s.text("back")
    assert t.touched_dirs(s.entries, ()) == ["/work/a", "/work/b"]


@pytest.mark.parametrize(
    ("name", "field"),
    [("Edit", "file_path"), ("Write", "file_path"), ("MultiEdit", "file_path"), ("NotebookEdit", "notebook_path")],
)
def test_a_file_edit_touches_the_files_directory(name: str, field: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.tool(name, **{field: "/work/b/src/x.py"})
    assert t.touched_dirs(s.entries, ()) == ["/work/a", "/work/b/src"]


def test_a_relative_edit_path_resolves_against_the_entrys_directory() -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Edit", file_path="src/x.py")
    assert t.touched_dirs(s.entries, ()) == ["/work/a", "/work/a/src"]


@pytest.mark.parametrize(
    ("path", "found"),
    [("/work/b/app/[id]/page.tsx", "/work/b/app/[id]"), ("/work/b/$cash?/*.md", "/work/b/$cash?")],
)
def test_an_edit_path_is_taken_literally_not_as_a_shell_word(path: str, found: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Edit", file_path=path)
    assert t.touched_dirs(s.entries, ()) == ["/work/a", found]


def test_an_edit_path_under_home_is_expanded(user_home: Path) -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Write", file_path="~/w/b/x.py")
    assert t.touched_dirs(s.entries, ()) == ["/work/a", str(user_home / "w" / "b")]


def test_a_leading_cd_and_git_dash_c_touch_their_targets(user_home: Path) -> None:
    b = str(user_home / "w" / "b")
    assert worked_in("cd ~/w/b && git status") == ["/work/a", b]
    assert worked_in("git -C ~/w/b commit -m x") == ["/work/a", b]
    assert worked_in("FOO=1 git -c core.pager=cat -C /work/e add x") == ["/work/a", "/work/e"]
    assert worked_in("git -C /work -C e rebase main") == ["/work/a", "/work/e"]
    assert worked_in("make; cd /work/f && make") == ["/work/a", "/work/f"]


def test_relative_targets_resolve_against_the_working_directory_and_earlier_cds() -> None:
    assert worked_in("cd sub && git -C ../other commit") == ["/work/a", "/work/a/sub", "/work/a/other"]
    assert worked_in("cd /work/b && cd .. && git -C c commit") == ["/work/a", "/work/b", "/work", "/work/c"]


def test_a_relative_target_with_no_working_directory_is_ignored() -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Bash", command="cd sub && git -C /work/g commit && cd rel")
    for e in s.entries:
        del e["cwd"]
    assert t.touched_dirs(s.entries, ()) == ["/work/g"]


@pytest.mark.parametrize(
    "command",
    [
        "cat <<EOF\ncd /work/x\nEOF",
        'echo "cd /work/x"',
        "echo cd /work/x",
        "bash -c 'cd /work/x'",
        "grep -C 3 pattern /work/x/file",
        "git log -C /work/x",
        "cd $TARGET && git -C $(pwd) log",
        "cd ~other/x",
        "cd - && cd",
        "cd 'unterminated",
    ],
)
def test_a_cd_or_git_dash_c_that_is_not_a_command_of_its_own_is_not_counted(command: str) -> None:
    assert worked_in(command) == ["/work/a"]


@pytest.mark.parametrize(
    "command",
    [
        "git -C /work/x log",
        "git -C /work/x status",
        "git -C /work/x show HEAD",
        "git -C /work/x diff",
        "git -C /work/x",
    ],
)
def test_a_git_dash_c_that_only_reads_the_repository_is_not_counted(command: str) -> None:
    assert worked_in(command) == ["/work/a"]


@pytest.mark.parametrize(
    "subcommand",
    [
        "commit -m x",
        "add .",
        "checkout -b y",
        "checkout main",
        "worktree add ../z",
        "worktree remove ../z",
        "worktree move ../z ../w",
        "worktree prune",
        "stash",
        "stash -u",
        "stash push -m x",
        "stash -m x",
        "stash -u -m x",
        "stash --message x",
        "stash pop",
        "stash apply",
        "stash drop",
        "stash clear",
        "stash save x",
        "tag v1",
        "tag -a v1 -m x",
        "tag -d v1",
        "init",
    ],
)
def test_a_git_dash_c_that_changes_the_repository_is_counted(subcommand: str) -> None:
    assert worked_in(f"git -C /work/x {subcommand}") == ["/work/a", "/work/x"]


@pytest.mark.parametrize(
    "subcommand",
    [
        "worktree list",
        "worktree list --porcelain",
        "stash list",
        "stash show -p",
        "tag",
        "tag -l",
        "tag --list 'v*'",
        "tag -l 'v*'",
        "checkout",
    ],
)
def test_a_read_only_form_of_a_changing_subcommand_is_not_counted(subcommand: str) -> None:
    assert worked_in(f"git -C /work/x {subcommand}") == ["/work/a"]


@pytest.mark.parametrize("command", ["git -C $X/y commit -m x", 'git -C "$REPO" commit', "git -C /work/* add ."])
def test_a_git_dash_c_target_the_shell_decides_is_not_counted(command: str) -> None:
    assert worked_in(command) == ["/work/a"]


@pytest.mark.parametrize(
    "output",
    [
        "The user doesn't want to proceed with this tool use. The tool use was rejected.",
        "File has not been read yet. Read it first before writing to it.",
    ],
)
def test_an_edit_that_was_denied_or_failed_touches_nothing(output: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.result(s.call("Edit", file_path="/work/b/x.py"), output, is_error=True)
    assert t.touched_dirs(s.entries, ()) == ["/work/a"]


def test_an_edit_with_no_result_yet_touches_nothing() -> None:
    s = BuiltT(cwd="/work/a")
    s.call("Write", file_path="/work/b/x.py")
    assert t.touched_dirs(s.entries, ()) == ["/work/a"]


DENIALS = [
    "The user doesn't want to proceed with this tool use. The tool use was rejected.",
    "PreToolUse:Bash hook error: not allowed here",
    "Permission for this action was denied.",
    "BLOCKED: a hook's own words",
]


@pytest.mark.parametrize("output", DENIALS)
@pytest.mark.parametrize("command", ["git -C /work/x commit -m x", "cd /work/x && make"])
def test_a_denied_shell_command_touches_nothing(command: str, output: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.result(s.call("Bash", command=command), output, is_error=True)
    assert t.touched_dirs(s.entries, ()) == ["/work/a"]


@pytest.mark.parametrize("command", ["cd /work/y && pytest", "git -C /work/y commit -m x"])
def test_a_shell_command_that_ran_and_failed_is_counted(command: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.result(s.call("Bash", command=command), "Exit code 1\nFAILED tests/test_x.py", is_error=True)
    assert t.touched_dirs(s.entries, ()) == ["/work/a", "/work/y"]


def test_a_shell_command_that_ran_and_failed_is_counted_with_its_result_as_text_parts() -> None:
    s = BuiltT(cwd="/work/a")
    output = [{"type": "text", "text": "Exit code 2\nmake: *** [all] Error 2"}]
    s.result(s.call("Bash", command="cd /work/y && make"), output, is_error=True)
    assert t.touched_dirs(s.entries, ()) == ["/work/a", "/work/y"]


@pytest.mark.parametrize("command", ["git -C /work/x commit -m x", "cd /work/x"])
def test_a_shell_command_with_no_result_yet_touches_nothing(command: str) -> None:
    s = BuiltT(cwd="/work/a")
    s.call("Bash", command=command)
    assert t.touched_dirs(s.entries, ()) == ["/work/a"]


@pytest.mark.parametrize(
    ("name", "inp"), [("Edit", {"file_path": "/work/b/x.py"}), ("Bash", {"command": "git -C /work/b commit -m x"})]
)
def test_a_call_and_its_result_in_two_spans_count_in_both_given_the_whole_transcript(
    name: str, inp: dict[str, object]
) -> None:
    s = BuiltT(cwd="/work/a")
    tid = s.call(name, **inp)
    split = len(s.entries)
    s.result(tid, "ok")
    first, second = s.entries[:split], s.entries[split:]
    assert t.touched_dirs(first, (), s.entries) == ["/work/a", "/work/b"]
    assert t.touched_dirs(second, (), s.entries) == ["/work/a", "/work/b"]


def test_a_denied_edit_split_across_two_spans_counts_in_neither() -> None:
    s = BuiltT(cwd="/work/a")
    tid = s.call("Edit", file_path="/work/b/x.py")
    split = len(s.entries)
    s.result(tid, DENIALS[0], is_error=True)
    assert t.touched_dirs(s.entries[:split], (), s.entries) == ["/work/a"]
    assert t.touched_dirs(s.entries[split:], (), s.entries) == ["/work/a"]


def test_a_read_or_search_touches_nothing() -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Read", file_path="/work/c/README.md")
    s.tool("Grep", pattern="x", path="/work/c")
    assert t.touched_dirs(s.entries, ()) == ["/work/a"]


def test_bogs_own_calls_and_skipped_tools_touch_nothing() -> None:
    s = BuiltT(cwd="/work/a")
    s.tool("Bash", command="bog search relay; cd /work/d")
    s.tool("Edit", file_path="/work/d/x.py")
    s.tool("Agent", subagent_type="bog:bog-recall", prompt="cd /work/d")
    assert t.touched_dirs(s.entries, ("Edit",)) == ["/work/a"]
