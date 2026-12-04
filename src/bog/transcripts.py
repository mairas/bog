"""Claude Code transcripts: reading, prompt detection, condensing, chunking,
eligibility, and claude-mem archive sessions rendered as sections.

Transcripts and the claude-mem archive are only ever read.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeGuard, cast

CHARS_PER_TOKEN = 2.5
# Haiku's window is 200k tokens. The chunk leaves room for the prompt, the
# running summary, the reply, and the character estimate running low on code.
CHUNK_TOKEN_BUDGET = 100_000
DEFAULT_QUIET_MINUTES = 30
TARGET_MAX_CHARS = 200
PLACEHOLDER = "-"

MESSAGE_TYPES = ("user", "assistant")
# A session a person ran; sdk-* and every other entrypoint, or none, is not one.
INTERACTIVE_ENTRYPOINTS = ("cli", "claude-desktop")
SCRATCHPAD_RE = re.compile(r"^(/private)?/tmp/claude-[^/]+/.+/scratchpad(/|$)")
WORKTREES_DIR = "/.worktrees/"
# Harness-generated text in user entries that no person typed.
NON_PROMPT_PREFIXES = (
    "<task-notification>",
    "<local-command-stdout>",
    "<local-command-caveat>",
    "[Request interrupted by user",
)
# Built-in commands that change settings or manage the session rather than
# ask anything, whatever their arguments. /compact with instructions says what
# to keep, so only a bare /compact is dropped.
SESSION_COMMANDS = (
    "/autocompact",
    "/chrome",
    "/clear",
    "/config",
    "/effort",
    "/feedback",
    "/login",
    "/logout",
    "/model",
    "/reload-skills",
)
COMMAND_NAME_RE = re.compile(r"<command-name>(.*?)</command-name>", re.S)
COMMAND_ARGS_RE = re.compile(r"<command-args>(.*?)</command-args>", re.S)
# Input fields that best name a tool call's target, in order of preference.
TARGET_KEYS = ("file_path", "notebook_path", "command", "pattern", "url", "query", "skill", "description")

Entry = dict[str, object]
Resolver = Callable[[str, str], str | None]
StrPath = str | os.PathLike[str]


# --- reading ------------------------------------------------------------------


def _is_object(value: object) -> TypeGuard[Entry]:
    """A parsed JSON object, whose keys are always strings."""
    return isinstance(value, dict)


def _mapping(value: object) -> Entry:
    """A JSON object, or an empty one for any other value."""
    return value if _is_object(value) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def iter_entries(path: StrPath) -> Iterator[Entry]:
    """Parse a transcript line by line, skipping lines that are not JSON objects
    (a truncated last line is a write in progress)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entry: object = json.loads(line)
            except ValueError:
                continue
            if _is_object(entry):
                yield entry


def read_entries(path: StrPath) -> list[Entry]:
    return list(iter_entries(path))


def parse_time(value: str) -> datetime:
    """An ISO timestamp; one without an offset is UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _blocks(entry: Entry) -> list[Entry]:
    content = _mapping(entry.get("message")).get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in cast(list[object], content) if _is_object(b)]
    return []


def _block_text(block: Entry) -> str:
    return _text(block.get("text")) or ""


def prompt_text(entry: Entry) -> str | None:
    """The text a person typed, for a `user` entry that carries a prompt;
    None for tool results, meta entries, compaction summaries, notifications,
    interrupt markers, settings and session commands, and a bare /compact."""
    if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isCompactSummary"):
        return None
    text = "\n".join(_block_text(b) for b in _blocks(entry) if b.get("type") == "text").strip()
    if not text or text.startswith(NON_PROMPT_PREFIXES):
        return None
    name = COMMAND_NAME_RE.search(text)
    if name:
        command_name = name.group(1).strip()
        args = COMMAND_ARGS_RE.search(text)
        command = " ".join(p for p in (command_name, args.group(1).strip() if args else "") if p)
        return None if command_name in SESSION_COMMANDS or command == "/compact" else command
    return text


def _first_text(values: Iterable[object]) -> str | None:
    for value in values:
        if isinstance(value, str):
            return value
    return None


def tool_line(block: Entry) -> str:
    name = block.get("name", "tool")
    inp = _mapping(block.get("input"))
    target = _first_text(inp.get(k) for k in TARGET_KEYS)
    if target is None:
        target = _first_text(inp.values()) or ""
    target = one_line(target, TARGET_MAX_CHARS)
    return f"{name}: {target}" if target else str(name)


def assistant_lines(entry: Entry) -> list[str]:
    if entry.get("type") != "assistant":
        return []
    lines: list[str] = []
    for b in _blocks(entry):
        if b.get("type") == "text" and _block_text(b).strip():
            lines.append(_block_text(b).strip())
        elif b.get("type") == "tool_use":
            lines.append(tool_line(b))
    return lines


def assistant_text(entry: Entry) -> str:
    if entry.get("type") != "assistant":
        return ""
    return "\n".join(_block_text(b) for b in _blocks(entry) if b.get("type") == "text")


# --- condensing and chunking --------------------------------------------------


def _after(entries: list[Entry], after: str | None) -> list[Entry]:
    if after is None:
        return entries
    for i, e in enumerate(entries):
        if e.get("uuid") == after:
            return entries[i + 1 :]
    raise ValueError(f"unknown entry: {after}")


def condense_turns(entries: list[Entry], after: str | None = None) -> list[str]:
    """One string per turn: a user prompt and the assistant text and tool-call
    lines that follow it. A tail that starts mid-turn opens with the assistant."""
    turns: list[tuple[str | None, list[str]]] = []
    for e in _after(entries, after):
        prompt = prompt_text(e)
        if prompt is not None:
            turns.append((prompt, []))
            continue
        lines = assistant_lines(e)
        if lines:
            if not turns:
                turns.append((None, []))
            turns[-1][1].extend(lines)
    out: list[str] = []
    for prompt, lines in turns:
        parts = [f"## User\n{prompt}"] if prompt is not None else []
        if lines:
            parts.append("## Assistant\n" + "\n".join(lines))
        out.append("\n\n".join(parts))
    return out


def join_turns(turns: list[str]) -> str:
    return "\n\n".join(turns) + "\n" if turns else ""


def condense(entries: list[Entry], after: str | None = None) -> str:
    return join_turns(condense_turns(entries, after))


def user_turns(entries: list[Entry]) -> int:
    """Entries carrying a prompt."""
    return sum(1 for e in entries if prompt_text(e) is not None)


def size(entries: list[Entry]) -> tuple[int, int]:
    """Condensed characters and user turns."""
    return len(condense(entries)), user_turns(entries)


def _split_turn(turn: str, limit: int) -> list[str]:
    lines: list[str] = []
    for line in turn.split("\n"):
        while len(line) >= limit:
            lines.append(line[: limit - 1])
            line = line[limit - 1 :]
        lines.append(line)
    pieces: list[str] = []
    current = ""
    for line in lines:
        if current and len(current) + len(line) + 1 > limit:
            pieces.append(current)
            current = ""
        current += line + "\n"
    if current:
        pieces.append(current)
    return pieces


def chunk(turns: list[str], budget_tokens: int = CHUNK_TOKEN_BUDGET) -> list[str]:
    """Pack turns into chunks of at most budget_tokens * CHARS_PER_TOKEN
    characters, splitting between turns. A turn over the budget on its own is
    split between lines, and a line over it is cut."""
    if budget_tokens < 1:
        raise ValueError(f"budget must be at least one token: {budget_tokens}")
    limit = int(budget_tokens * CHARS_PER_TOKEN)
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append(join_turns(current))
            current.clear()

    for turn in turns:
        if len(turn) + 1 > limit:
            flush()
            chunks.extend(_split_turn(turn, limit))
        elif current and len(join_turns([*current, turn])) > limit:
            flush()
            current.append(turn)
        else:
            current.append(turn)
    flush()
    return chunks


# --- eligibility --------------------------------------------------------------


@dataclass
class Info:
    path: Path
    session_id: str
    entrypoint: str | None = None
    cwd: str | None = None
    branch: str | None = None
    first_message_at: str | None = None
    last_message_at: str | None = None
    last_message_uuid: str | None = None
    first_prompt: str | None = None


def scan(path: StrPath, entries: Iterable[Entry] | None = None) -> Info:
    """Session metadata from a transcript, read from `entries` when given, else
    from the file. Reading stops at a non-interactive entrypoint, leaving the
    other fields incomplete."""
    path = Path(path)
    info = Info(path=path, session_id=path.stem)
    for e in iter_entries(path) if entries is None else entries:
        entrypoint = _text(e.get("entrypoint"))
        if info.entrypoint is None and entrypoint:
            info.entrypoint = entrypoint
            if not is_interactive(entrypoint):
                return info
        cwd = _text(e.get("cwd"))
        if info.cwd is None and cwd:
            info.cwd = cwd
        timestamp = _text(e.get("timestamp"))
        if e.get("type") not in MESSAGE_TYPES or not timestamp:
            continue
        branch = _text(e.get("gitBranch"))
        if branch:
            info.branch = branch
        info.first_message_at = info.first_message_at or timestamp
        info.last_message_at, info.last_message_uuid = timestamp, _text(e.get("uuid"))
        if info.first_prompt is None:
            info.first_prompt = prompt_text(e)
    return info


def effective_cwd(cwd: str) -> str:
    """A deleted worktree under <repo>/.worktrees/ stands for its parent repo."""
    if WORKTREES_DIR in cwd and not os.path.isdir(cwd):
        return cwd.split(WORKTREES_DIR, 1)[0]
    return cwd


def repo_root(cwd: str) -> str:
    """The repository directory; a worktree under <repo>/.worktrees/ counts
    as its repo."""
    return cwd.split(WORKTREES_DIR, 1)[0].rstrip("/") or "/"


def repo_name(cwd: str) -> str:
    return os.path.basename(repo_root(cwd))


def offline_resolver(session_id: str, cwd: str) -> str | None:
    """A project resolution that needs no service: the repo directory's name."""
    return repo_name(cwd) or None


def is_interactive(entrypoint: str | None) -> bool:
    return entrypoint in INTERACTIVE_ENTRYPOINTS


def static_exclusion(info: Info) -> str | None:
    """The exclusion reasons that need no clock, state or project."""
    if info.entrypoint is None:
        return "no-entrypoint"
    if not is_interactive(info.entrypoint):
        return "non-interactive-entrypoint"
    if info.cwd and SCRATCHPAD_RE.match(info.cwd):
        return "scratchpad-cwd"
    if info.last_message_at is None:
        return "no-messages"
    return None


def classify(
    info: Info,
    now: datetime,
    quiet: timedelta,
    summarized_through: Callable[[str], datetime | None],
    resolve: Resolver,
) -> tuple[str, str | None]:
    reason = static_exclusion(info)
    if reason:
        return reason, None
    project = resolve(info.session_id, effective_cwd(info.cwd or ""))
    if project is None:
        return "unresolved-project", None
    assert info.last_message_at is not None  # static_exclusion ruled out no-messages
    last = parse_time(info.last_message_at)
    if now - last < quiet:
        return "not-quiet", project
    done = summarized_through(info.session_id)
    if done is not None and last <= done:
        return "unchanged", project
    return "eligible", project


def top_level_transcripts(root: StrPath) -> list[Path]:
    """<project>/<session>.jsonl only; subagent transcripts live deeper."""
    return sorted(Path(root).glob("*/*.jsonl"))


def _never_summarized(session_id: str) -> datetime | None:
    return None


def list_transcripts(
    root: StrPath,
    now: datetime,
    quiet: timedelta,
    summarized_through: Callable[[str], datetime | None] = _never_summarized,
    resolve: Resolver = offline_resolver,
) -> list[tuple[Info, str, str | None]]:
    """(info, status, project) for every top-level transcript, oldest last
    message first; status is "eligible" or the exclusion reason."""
    listing: list[tuple[Info, str, str | None]] = []
    for path in top_level_transcripts(root):
        info = scan(path)
        status, project = classify(info, now, quiet, summarized_through, resolve)
        listing.append((info, status, project))
    listing.sort(key=lambda r: (r[0].last_message_at is None, r[0].last_message_at or "", str(r[0].path)))
    return listing


# --- the claude-mem archive ---------------------------------------------------


def open_archive(db_path: StrPath) -> sqlite3.Connection:
    """The claude-mem archive, opened read-only; a missing file is an error,
    never created."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"archive not found: {db_path}")
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def _json_text(value: object) -> str:
    """A string as itself, any other JSON value as compact JSON."""
    return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _fact_lines(facts: str | None) -> list[str]:
    """claude-mem stores facts as a JSON list of strings, rendered as a list;
    any other JSON value is one line, and text that is not JSON is kept as is."""
    if not facts:
        return []
    try:
        parsed: object = json.loads(facts)
    except ValueError:
        return [facts]
    if isinstance(parsed, list):
        return [f"- {_json_text(fact)}" for fact in cast(list[object], parsed)]
    return [_json_text(parsed)]


def archive_turns(db_path: StrPath, session_id: str) -> list[str]:
    """One section per observation of an archive session, oldest first. The ID
    is a memory_session_id or a Claude Code ID joined through sdk_sessions."""
    db = open_archive(db_path)
    try:
        rows: list[tuple[object, ...]] = db.execute(
            """SELECT created_at, type, title, facts, narrative FROM observations
               WHERE memory_session_id = ? OR memory_session_id IN
                   (SELECT memory_session_id FROM sdk_sessions WHERE content_session_id = ?)
               ORDER BY created_at, id""",
            (session_id, session_id),
        ).fetchall()
    finally:
        db.close()
    if not rows:
        raise ValueError(f"unknown archive session: {session_id}")
    sections: list[str] = []
    for created, kind, title, facts, narrative in rows:
        parts = [f"## {created} [{kind}] {title or PLACEHOLDER}"]
        fact_lines = _fact_lines(_text(facts))
        if fact_lines:
            parts.append("\n".join(fact_lines))
        if narrative:
            parts.append(str(narrative))
        sections.append("\n\n".join(parts))
    return sections


# --- private files ------------------------------------------------------------


def private_dir(path: Path) -> Path:
    """A directory only its owner can enter, created 0700 when missing; an
    existing one that others can reach, or that another user owns, is refused."""
    if path.exists():
        if not path.is_dir() or path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid():
            raise PermissionError(f"not a private directory: {path}")
    else:
        path.mkdir(mode=0o700, parents=True)
        os.chmod(path, 0o700)
    return path


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
