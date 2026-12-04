"""Transcript fixtures are synthetic, shaped like Claude Code's jsonl entries
and claude-mem's schema."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    s.tool(ts(86), "mcp__engram__mem_save", title="A title", content="body")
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
mcp__engram__mem_save: A title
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


# --- the claude-mem archive ---------------------------------------------------

ARCHIVE_DECISION = (
    "## 2025-05-01T09:00:00.000Z [decision] Pick the pump\n\n- Pump A draws 2 A\n- Pump B is louder\n\n"
    "Chose pump A for its draw."
)
ARCHIVE_UNTITLED = "## 2025-05-01T10:00:00.000Z [discovery] -\n\nfacts that are not a list"
ARCHIVE_BARE = "## 2025-05-01T11:00:00.000Z [change] Only a title"


def build_archive(path: Path) -> Path:
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE sdk_sessions (id INTEGER PRIMARY KEY, content_session_id TEXT NOT NULL,
            memory_session_id TEXT UNIQUE, project TEXT NOT NULL, user_prompt TEXT,
            started_at TEXT NOT NULL, started_at_epoch INTEGER NOT NULL);
        CREATE TABLE observations (id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_session_id TEXT NOT NULL, project TEXT NOT NULL, text TEXT, type TEXT NOT NULL,
            title TEXT, subtitle TEXT, facts TEXT, narrative TEXT, concepts TEXT,
            created_at TEXT NOT NULL, created_at_epoch INTEGER NOT NULL);
        INSERT INTO sdk_sessions VALUES (2, 'cc-9', 'mem-9', 'pumps', 'p', '2025-05-01T08:00:00Z', 0);
    """)
    rows = [  # inserted out of order: sections follow created_at
        ("mem-9", "discovery", None, "facts that are not a list", None, "2025-05-01T10:00:00.000Z"),
        (
            "mem-9",
            "decision",
            "Pick the pump",
            '["Pump A draws 2 A", "Pump B is louder"]',
            "Chose pump A for its draw.",
            "2025-05-01T09:00:00.000Z",
        ),
        ("mem-9", "change", "Only a title", "[]", "", "2025-05-01T11:00:00.000Z"),
        ("mem-other", "decision", "Another session", None, "n", "2025-05-01T09:30:00.000Z"),
    ]
    for sid, kind, title, facts, narrative, created in rows:
        db.execute(
            "INSERT INTO observations (memory_session_id, project, type, title, facts, narrative, "
            "created_at, created_at_epoch) VALUES (?,'pumps',?,?,?,?,?,0)",
            (sid, kind, title, facts, narrative, created),
        )
    db.commit()
    db.close()
    return path


def test_an_archive_session_renders_one_section_per_observation(work: Path) -> None:
    db = build_archive(work / "archive.db")
    sections = [ARCHIVE_DECISION, ARCHIVE_UNTITLED, ARCHIVE_BARE]
    assert t.archive_turns(db, "cc-9") == sections, "found by its Claude Code ID"
    assert t.archive_turns(db, "mem-9") == sections, "found by its memory_session_id"
    for unknown in ("nope", "x' OR '1'='1"):
        with pytest.raises(ValueError, match="unknown archive session"):
            t.archive_turns(db, unknown)
    assert t.chunk(sections, budget_tokens=48)[1:] == [t.join_turns(sections[1:])], (
        "archive sections chunk like transcript turns"
    )


def test_the_archive_is_opened_read_only_and_never_created(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = build_archive(work / "archive.db")
    connects: list[tuple[str, object]] = []
    real_connect = sqlite3.connect

    def recording_connect(database: str, *args: object, **kwargs: object) -> sqlite3.Connection:
        connects.append((database, kwargs.get("uri")))
        return real_connect(database, uri=True)

    monkeypatch.setattr(sqlite3, "connect", recording_connect)
    t.archive_turns(db, "cc-9")
    assert [(parse_qs(urlparse(d).query), uri) for d, uri in connects] == [({"mode": ["ro"]}, True)]
    with pytest.raises(FileNotFoundError, match="archive not found"):
        t.archive_turns(work / "nope.db", "cc-9")
    assert not (work / "nope.db").exists()


def test_an_archive_without_observations_is_an_error(work: Path) -> None:
    tableless = work / "tableless.db"
    sqlite3.connect(tableless).executescript("CREATE TABLE other (id INTEGER PRIMARY KEY);").close()
    with pytest.raises(sqlite3.OperationalError, match="no such table: observations"):
        t.archive_turns(tableless, "cc-9")


@pytest.mark.parametrize(
    ("facts", "lines"),
    [
        ('["a", "b"]', ["- a", "- b"]),
        ('["x", {"k": "v"}, 3, null]', ["- x", '- {"k":"v"}', "- 3", "- null"]),
        ('{"a": 1, "b": [2]}', ['{"a":1,"b":[2]}']),
        ("42", ["42"]),
        ('"plain"', ["plain"]),
        ("not json", ["not json"]),
    ],
)
def test_fact_lines(facts: str, lines: list[str]) -> None:
    assert t._fact_lines(facts) == lines  # pyright: ignore[reportPrivateUsage]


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
