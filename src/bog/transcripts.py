"""Claude Code transcripts: reading, prompt detection, condensing, chunking,
eligibility and keyword search.

Transcripts are only ever read.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeGuard, cast

from bog.entrypoints import INTERACTIVE_ENTRYPOINTS
from bog.mask import mask

CHARS_PER_TOKEN = 2.5
# Haiku's window is 200k tokens. The chunk leaves room for the prompt, the
# running summary, the reply, and the character estimate running low on code.
CHUNK_TOKEN_BUDGET = 100_000
DEFAULT_QUIET_MINUTES = 30
TARGET_MAX_CHARS = 200
PROJECTS_ROOT = Path.home() / ".claude" / "projects"
FIRST_PROMPT_MAX_CHARS = 120
PLACEHOLDER = "-"
DATE_CHARS = len("YYYY-MM-DD")  # the date prefix of an ISO timestamp

MESSAGE_TYPES = ("user", "assistant")
SCRATCHPAD_RE = re.compile(r"^(/private)?/tmp/claude-[^/]+/.+/scratchpad(/|$)")
WORKTREES_DIR = "/.worktrees/"
CLAUDE_WORKTREES_DIR = "/.claude/worktrees/"
# <parent>/<repo>-worktrees/<name>: a worktree kept beside its repo.
SIBLING_WORKTREE_RE = re.compile(r"(?P<repo>.*[^/])-worktrees/[^/]+(?:/|\Z)")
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
# An unclosed reminder runs to the end of the text.
REMINDER_RE = re.compile(r"<system-reminder>.*?(?:</system-reminder>|\Z)", re.S)
# Input fields that best name a tool call's target, in order of preference.
TARGET_KEYS = ("file_path", "notebook_path", "command", "pattern", "url", "query", "skill", "description")
# bog's own MCP tools, as a plugin and as a server added by hand.
BOG_TOOLS = ("mcp__plugin_bog_bog__*", "mcp__bog__*")
AGENT_TOOLS = ("Agent", "Task")
# bog's plugin agents, as an Agent call's subagent_type names them.
BOG_AGENT_PREFIX = "bog:"
ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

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


def kept(entries: Iterable[Entry], into: list[Entry]) -> Iterator[Entry]:
    """Yield entries, appending each to `into`, so one pass both scans and keeps."""
    for e in entries:
        into.append(e)
        yield e


def parse_time(value: str) -> datetime:
    """An ISO timestamp; one without an offset is UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def masked_line(text: str, limit: int) -> str:
    """Joined, masked, then cut: a pattern may need its keyword on the value's line,
    and a cut credential no longer matches."""
    return one_line(mask(" ".join(text.split())), limit)


def blocks(entry: Entry) -> list[Entry]:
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
    text = "\n".join(_block_text(b) for b in blocks(entry) if b.get("type") == "text").strip()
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
    target = masked_line(target, TARGET_MAX_CHARS)
    return f"{name}: {target}" if target else str(name)


def assistant_lines(entry: Entry) -> list[str]:
    if entry.get("type") != "assistant":
        return []
    lines: list[str] = []
    for b in blocks(entry):
        if b.get("type") == "text" and _block_text(b).strip():
            lines.append(_block_text(b).strip())
        elif b.get("type") == "tool_use":
            lines.append(tool_line(b))
    return lines


def assistant_text(entry: Entry) -> str:
    if entry.get("type") != "assistant":
        return ""
    return "\n".join(_block_text(b) for b in blocks(entry) if b.get("type") == "text")


def strip_reminders(text: str) -> str:
    """The text without the system reminders Claude Code and hooks add to it."""
    return REMINDER_RE.sub("", text)


def result_text(block: Entry) -> str:
    """A tool result's text; images and other parts are left out."""
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = (_mapping(p) for p in cast(list[object], content))
        return "\n".join(_block_text(p) for p in parts if p.get("type") == "text")
    return ""


def tool_results(entry: Entry) -> Iterator[tuple[str, Entry]]:
    """A user entry's tool_result blocks, each with the id of the call it answers."""
    if entry.get("type") != "user":
        return
    for b in blocks(entry):
        tool_use_id = _text(b.get("tool_use_id"))
        if b.get("type") == "tool_result" and tool_use_id is not None:
            yield tool_use_id, b


def results_by_call(entries: list[Entry]) -> dict[str, tuple[int, Entry, Entry]]:
    """Every tool_result by the id of its call: position, entry and block; the first wins."""
    found: dict[str, tuple[int, Entry, Entry]] = {}
    for i, e in enumerate(entries):
        for tool_use_id, b in tool_results(e):
            found.setdefault(tool_use_id, (i, e, b))
    return found


def runs_bog(command: str) -> bool:
    """Whether a shell command's first word, after any variable assignments, is bog."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    program = next((w for w in words if not ENV_ASSIGNMENT_RE.match(w)), "")
    return program == "bog" or program.endswith("/bog")


def is_bog_tool(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in BOG_TOOLS)


def bog_call(call: Entry) -> bool:
    """A tool call of bog's own: one of its MCP tools, a shell command that
    runs it, or one of its plugin agents."""
    name, fields = str(call.get("name", "")), _mapping(call.get("input"))
    if is_bog_tool(name):
        return True
    command, agent = fields.get("command"), fields.get("subagent_type")
    if name == "Bash" and isinstance(command, str):
        return runs_bog(command)
    return name in AGENT_TOOLS and isinstance(agent, str) and agent.startswith(BOG_AGENT_PREFIX)


def is_boundary(entry: Entry) -> bool:
    return entry.get("type") == "system" and entry.get("subtype") == "compact_boundary"


def preserved(boundary: Entry) -> set[str]:
    """The entries a compaction keeps in context: its preserved segment's
    ends and its preserved messages. The segment's anchor, which it hangs
    from, is the compaction's summary."""
    metadata = _mapping(boundary.get("compactMetadata"))
    segment = _mapping(metadata.get("preservedSegment"))
    found = {u for u in (_text(segment.get("headUuid")), _text(segment.get("tailUuid"))) if u is not None}
    messages = _mapping(metadata.get("preservedMessages"))
    for key in ("uuids", "allUuids"):
        listed = messages.get(key)
        if isinstance(listed, list):
            found.update(u for u in cast(list[object], listed) if isinstance(u, str))
    return found


def _typed(entry: Entry) -> bool:
    """A user entry a person wrote: text, not a tool result, meta or compaction summary."""
    if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isCompactSummary"):
        return False
    kinds = {b.get("type") for b in blocks(entry)}
    return "text" in kinds and "tool_result" not in kinds


def active(entries: list[Entry]) -> list[Entry]:
    """The entries without those a rewind abandoned. A rewind writes the new
    prompt as a sibling of the old one, under the same parent; the sibling on
    the chain from the last entry back is kept and the others' branches are
    dropped. Other side branches stay: Claude Code hangs the next step off
    one of several parallel tool calls' results, leaving the rest beside the
    chain. Entries without parent links are all kept."""
    by_uuid: dict[str, Entry] = {}
    for e in entries:
        uuid = _text(e.get("uuid"))
        if uuid is not None and "parentUuid" in e:
            by_uuid.setdefault(uuid, e)
    if not by_uuid:
        return entries
    chain: set[str] = set()
    uuid: str | None = next(reversed(by_uuid))
    while uuid is not None and uuid in by_uuid and uuid not in chain:
        chain.add(uuid)
        e = by_uuid[uuid]
        uuid = _text(e.get("parentUuid")) or _text(e.get("logicalParentUuid"))
    children: dict[str | None, list[str]] = {}
    for uuid, e in by_uuid.items():
        children.setdefault(_text(e.get("parentUuid")), []).append(uuid)
    dropped: set[str] = set()
    for siblings in children.values():
        prompts = [u for u in siblings if _typed(by_uuid[u])]
        if any(u in chain for u in prompts):
            dropped.update(u for u in prompts if u not in chain)
    stack = list(dropped)
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in dropped:
                dropped.add(child)
                stack.append(child)
    return [e for e in entries if _text(e.get("uuid")) not in dropped]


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
    last_uuid: str | None = None  # the last entry of any type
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
        info.last_uuid = _text(e.get("uuid")) or info.last_uuid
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


def _one_worktree_up(cwd: str) -> str:
    for marker in (WORKTREES_DIR, CLAUDE_WORKTREES_DIR):
        if marker in cwd:
            return cwd.split(marker, 1)[0]
    sibling = SIBLING_WORKTREE_RE.match(cwd)
    return sibling["repo"] if sibling else cwd


def worktree_repo(cwd: str) -> str:
    """The repo a worktree path belongs to, whether or not it exists: one
    under <repo>/.worktrees/ or <repo>/.claude/worktrees/, or one in a
    sibling <repo>-worktrees/, and a worktree made inside another worktree
    the outermost repo. Any other path is its own."""
    while (up := _one_worktree_up(cwd)) != cwd:
        cwd = up
    return cwd


def effective_cwd(cwd: str) -> str:
    """A deleted worktree stands for its repo; an existing directory for itself."""
    return cwd if os.path.isdir(cwd) else worktree_repo(cwd)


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
        try:
            info = scan(path)
        except FileNotFoundError:  # removed since the listing
            continue
        status, project = classify(info, now, quiet, summarized_through, resolve)
        listing.append((info, status, project))
    listing.sort(key=lambda r: (r[0].last_message_at is None, r[0].last_message_at or "", str(r[0].path)))
    return listing


# --- search -------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    session_id: str
    date: str
    branch: str
    first_prompt: str
    hits: int


def format_result(r: Result) -> str:
    first_prompt = one_line(r.first_prompt, FIRST_PROMPT_MAX_CHARS)
    return "\t".join([r.session_id, r.date, r.branch, first_prompt, str(r.hits)])


def _in_range(date: str, since: str | None, until: str | None) -> bool:
    return (since is None or date >= since) and (until is None or date <= until)


def query_terms(query: str) -> list[str]:
    terms = query.split()
    if not terms:
        raise ValueError("empty query")
    return terms


def search_transcripts(
    root: StrPath,
    query: str,
    project: str | None = None,
    since: str | None = None,
    until: str | None = None,
    resolve: Resolver = offline_resolver,
    exclude_session: str | None = None,
) -> list[Result]:
    """Interactive sessions with an entry, a prompt or assistant text, that
    contains every query term, case-insensitive; newest first. Dates are UTC
    YYYY-MM-DD, inclusive, and a result is dated by its first hit in range.
    exclude_session, the asking session, is never a result."""
    terms = query_terms(query.lower())
    results: list[Result] = []
    for path in top_level_transcripts(root):
        entries: list[Entry] = []
        try:
            info = scan(path, kept(iter_entries(path), entries))
        except FileNotFoundError:  # removed since the listing
            continue
        if info.session_id == exclude_session or static_exclusion(info):
            continue
        # A live worktree's sessions belong to its repo too: the project is the repo, wherever the session ran.
        if project is not None and resolve(info.session_id, worktree_repo(info.cwd or "")) != project:
            continue
        hits = 0
        first_hit: str | None = None
        for e in entries:
            text = prompt_text(e) or assistant_text(e)
            date = (_text(e.get("timestamp")) or "")[:DATE_CHARS]
            if text and date and _in_range(date, since, until) and all(term in text.lower() for term in terms):
                hits += 1
                first_hit = first_hit or date
        if first_hit is not None:
            first_prompt = masked_line(info.first_prompt or PLACEHOLDER, FIRST_PROMPT_MAX_CHARS)
            results.append(Result(info.session_id, first_hit, info.branch or PLACEHOLDER, first_prompt, hits))
    return sorted(results, key=lambda r: (r.date, r.session_id), reverse=True)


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


# --- command lines ------------------------------------------------------------


def positive_int(value: str) -> int:
    """An argparse type: a whole number of at least 1."""
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number
