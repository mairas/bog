"""Claude Code transcripts: reading, prompt detection, condensing, chunking,
eligibility and keyword search.

Transcripts are only ever read.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import os
import re
import shlex
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeGuard, cast

from bog.entrypoints import INTERACTIVE_ENTRYPOINTS
from bog.mask import mask, withhold

CHARS_PER_TOKEN = 2.5
# Haiku's window is 200k tokens. The chunk leaves room for the prompt, the
# running summary, the reply, and the character estimate running low on code.
CHUNK_TOKEN_BUDGET = 100_000
DEFAULT_QUIET_MINUTES = 30
TARGET_MAX_CHARS = 200
PROJECTS_ROOT = Path.home() / ".claude" / "projects"
FIRST_PROMPT_MAX_CHARS = 120
# A session is named from its opening lines; the first prompt sits within the first few kilobytes.
HEAD_BYTES = 16 * 1024
HEAD_MAX_BYTES = 1024 * 1024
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
# The tools whose path input is a file the session changed.
EDIT_TOOLS = {"Edit": "file_path", "Write": "file_path", "MultiEdit": "file_path", "NotebookEdit": "notebook_path"}
# Characters that leave a shell word's value to the shell: a variable, a substitution, a glob.
UNRESOLVED_CHARS = frozenset("$`*?[")
# git's global options that take a separate value, before its subcommand.
GIT_VALUE_OPTIONS = ("-c", "--exec-path", "--git-dir", "--work-tree", "--namespace", "--config-env")
# git subcommands that change a repository: working in it, not reading it.
# `checkout`, `stash`, `tag` and `worktree` also have read-only forms (`_git_changes`).
GIT_WRITE_SUBCOMMANDS = frozenset(
    {
        "commit", "add", "rm", "mv", "checkout", "switch", "restore", "merge", "rebase", "reset",
        "stash", "push", "pull", "cherry-pick", "revert", "am", "apply", "tag", "worktree", "init",
    }
)  # fmt: skip
# The words after `git stash` or `git worktree` that change the repository; `git stash` alone pushes.
GIT_STASH_WRITES = frozenset({"push", "pop", "apply", "drop", "clear", "save"})
GIT_WORKTREE_WRITES = frozenset({"add", "remove", "move", "prune"})
# `git tag` options that list or verify tags instead of making or deleting one.
GIT_TAG_READ_OPTIONS = frozenset(
    {"-l", "--list", "-n", "-v", "--verify", "--contains", "--no-contains", "--points-at", "--merged", "--no-merged"}
)
# How the harness marks a shell command that ran and exited non-zero: its error result's text
# starts with this. Every other error result (a person's refusal, a hook's or the permission
# check's denial, whose wording varies) is a command that never ran.
RAN_WITH_EXIT_CODE_RE = re.compile(r"Exit code -?\d+")
ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# The MCP server's prefix on a failed tool's text, and pydantic's argument errors:
# a header, then each field on its own line and its indented message.
TOOL_ERROR_PREFIX_RE = re.compile(r"Error executing tool \w+: ")
VALIDATION_HEADER_RE = re.compile(r"\d+ validation errors? for \w+$")
VALIDATION_DETAIL_RE = re.compile(r"\s*\[type=.*\]$")
VALIDATION_LINK = "For further information"
# The `bog` command's prefix on its own errors. A Bash call's other output may come
# from any command chained with it, so only this line explains a failed bog call;
# a memory line, `bog:<id>`, has no space.
CLI_ERROR_PREFIX = "bog: "
CLI_WARNING_PREFIX = CLI_ERROR_PREFIX + "warning: "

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


def masked(text: str) -> str:
    """Joined and masked, uncut: a pattern may need its keyword on the value's line."""
    return mask(" ".join(text.split()))


def masked_line(text: str, limit: int, never_store: Iterable[re.Pattern[str]] = ()) -> str:
    """Joined, masked, withheld, then cut: a cut credential or never-store
    match no longer matches."""
    return one_line(withhold(masked(text), never_store), limit)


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


def skipped_call(call: Entry, skip: tuple[str, ...]) -> bool:
    """A tool call that is never read, nor its result: bog's own, by its MCP
    tools, a shell command or its plugin agents, and those matching `skip`."""
    name = str(call.get("name", ""))
    return bog_call(call) or any(fnmatch.fnmatchcase(name, pattern) for pattern in skip)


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


def _parsed(data: bytes) -> Iterator[Entry]:
    for line in data.splitlines():
        try:
            entry: object = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if _is_object(entry):
            yield entry


def scan_head(path: StrPath, first: int = HEAD_BYTES, limit: int = HEAD_MAX_BYTES) -> Info:
    """`scan` over a transcript's opening lines: its first `first` bytes,
    read further, doubling, up to `limit` while it is interactive and its
    first prompt has not appeared. Its `last_*` fields describe the lines
    read, not the transcript."""
    path = Path(path)
    data = b""
    size = first
    with path.open("rb") as f:
        while True:
            data += f.read(size - len(data))
            at_end = len(data) < size
            info = scan(path, _parsed(data if at_end else data[: data.rfind(b"\n") + 1]))
            interactive = info.entrypoint is None or is_interactive(info.entrypoint)
            if at_end or size >= limit or info.first_prompt is not None or not interactive:
                return info
            size = min(size * 2, limit)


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


def transcript_of(session: str, projects: Path) -> Path | None:
    """A transcript given by its path, or a session's under the projects directory."""
    given = Path(session)
    if given.suffix == TRANSCRIPT_SUFFIX and given.is_file():
        return given
    return next(iter(sorted(projects.glob(f"*/{glob.escape(session)}{TRANSCRIPT_SUFFIX}"))), None)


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


# --- bog's own calls ------------------------------------------------------------


SEARCH, GET, SAVE, TRANSCRIPTS = "search", "get", "save", "transcripts"
MCP, BASH = "mcp", "bash"
MCP_ACTIONS = (SEARCH, GET, SAVE)
BASH_ACTIONS = (SEARCH, GET, TRANSCRIPTS)
# A memory's line in a search's output: render.line's for the MCP tool, cli.line's for the command.
MCP_LINE_RE = re.compile(r"^- bog:(\d+) ", re.M)
CLI_LINE_RE = re.compile(r"^bog:(\d+)  ", re.M)
# render.written: a save's output opens with the id it wrote.
SAVED_RE = re.compile(r"bog:(\d+)")
# `bog get` prints the memory's file, whose frontmatter names its id.
FILE_ID_RE = re.compile(r"^id: (\d+)$", re.M)
DIGITS_RE = re.compile(r"\d+")
HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
SHELL_OPERATORS = "();<>|&\n"
REDIRECTS = ("<", ">")
# A run or a call still counts as live while its transcript was written this recently.
ACTIVE_WINDOW = timedelta(minutes=5)
SUBAGENTS_DIR = "subagents"
AGENT_PREFIX = "agent-"
TRANSCRIPT_SUFFIX = ".jsonl"
META_SUFFIX = ".meta.json"


def subagent_transcript(parent: Path, agent_id: str) -> Path:
    """Where Claude Code writes a subagent run's transcript, beside its parent's."""
    return parent.with_suffix("") / SUBAGENTS_DIR / f"{AGENT_PREFIX}{agent_id}{TRANSCRIPT_SUFFIX}"


def task_text(path: Path) -> str | None:
    """A subagent's task message, from its transcript's first line; None while
    that line is not written whole, and for a fork, whose first line points
    at its parent's context instead."""
    try:
        with path.open("rb") as f:
            line = f.readline()
    except OSError:
        return None
    if not line.endswith(b"\n"):
        return None
    try:
        entry: object = json.loads(line)
    except ValueError:
        return None
    return prompt_text(entry) if _is_object(entry) else None


@dataclass
class BogCall:
    """A search, get or save through bog's MCP tools, or a search, get or
    transcript lookup through the `bog` command. `ids` are the memories it
    recalled, for a save the one it wrote; a transcript lookup recalls none.
    `argument` is the query, the id, or a lookup's subcommand and argument,
    and `reason` why a failed call failed, in one line; both masked and
    uncut, so a reader withholds before it cuts."""

    tool_use_id: str
    at: str
    action: str
    via: str
    argument: str
    ids: tuple[int, ...] = ()
    pending: bool = True
    error: bool = False
    reason: str = ""


def _without_heredocs(command: str) -> str:
    """The command's lines without the bodies of its heredocs, which are text, not commands."""
    kept: list[str] = []
    ends: list[str] = []
    for line in command.split("\n"):
        if ends:
            if line.strip() == ends[0]:
                ends.pop(0)
            continue
        kept.append(line)
        ends.extend(m.group(2) for m in HEREDOC_RE.finditer(line))
    return "\n".join(kept)


def shell_commands(command: str) -> list[list[str]]:
    """The words of each simple command in a shell command line, split at
    pipes, lists and redirections; none for a line shlex cannot split."""
    lexer = shlex.shlex(_without_heredocs(command), posix=True, punctuation_chars=SHELL_OPERATORS)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    commands: list[list[str]] = [[]]
    try:
        for token in lexer:
            if token.strip(SHELL_OPERATORS):
                commands[-1].append(token)
                continue
            if token.startswith(REDIRECTS) and commands[-1] and commands[-1][-1].isdigit():
                commands[-1].pop()  # the descriptor of 2>&1
            commands.append([])
    except ValueError:
        return []
    return [words for words in commands if words]


def _positionals(words: list[str]) -> list[str]:
    """The arguments that are not options; every `--option` of bog's takes a value."""
    found: list[str] = []
    skip = False
    for word in words:
        if skip:
            skip = False
        elif word.startswith("--"):
            skip = "=" not in word
        elif not word.startswith("-"):
            found.append(word)
    return found


def bog_commands(command: str) -> list[tuple[str, str]]:
    """Each search, get or transcript lookup the command line runs bog for,
    wherever in the line: its action and argument."""
    found: list[tuple[str, str]] = []
    for words in shell_commands(command):
        at = next((i for i, w in enumerate(words) if not ENV_ASSIGNMENT_RE.match(w)), len(words))
        if at == len(words) or not (words[at] == "bog" or words[at].endswith("/bog")):
            continue
        args = _positionals(words[at + 1 :])
        if len(args) < 2 or args[0] not in BASH_ACTIONS:
            continue
        action, rest = args[0], args[1:]
        argument = rest[0] if action == GET else " ".join(rest[:2] if action == TRANSCRIPTS else rest)
        found.append((action, argument))
    return found


def _mcp_argument(action: str, fields: Entry) -> str:
    value = fields.get("query" if action == SEARCH else "id")
    return str(value) if action != SAVE and isinstance(value, str | int) else ""


def _calls_in(block: Entry, at: str) -> list[BogCall]:
    tool_use_id, name, fields = _text(block.get("id")) or "", str(block.get("name", "")), _mapping(block.get("input"))
    if is_bog_tool(name):
        action = name.rsplit("__", 1)[-1]
        found = [(action, MCP, _mcp_argument(action, fields))] if action in MCP_ACTIONS else []
    elif name == "Bash" and isinstance(command := fields.get("command"), str):
        found = [(action, BASH, argument) for action, argument in bog_commands(command)]
    else:
        found = []
    return [BogCall(tool_use_id, at, action, via, masked(argument)) for action, via, argument in found]


def _recalled(call: BogCall, text: str) -> tuple[int, ...]:
    if call.action == SEARCH:
        lines = MCP_LINE_RE if call.via == MCP else CLI_LINE_RE
        return tuple(dict.fromkeys(int(found) for found in lines.findall(text)))
    if call.action == SAVE:
        saved = SAVED_RE.match(text.strip())
        return (int(saved.group(1)),) if saved else ()
    asked = DIGITS_RE.search(call.argument)
    if call.action != GET or asked is None:
        return ()
    # A piped `bog get` can fail without failing the call; only a printed file was a recall.
    printed = call.via == MCP or asked.group() in FILE_ID_RE.findall(text)
    return (int(asked.group()),) if printed else ()


def _validation_errors(lines: list[str]) -> list[str]:
    """`field: message` for each of pydantic's errors, without the input it
    repeats; none unless the lines start with its header."""
    if not lines or not VALIDATION_HEADER_RE.match(lines[0]):
        return []
    found: list[str] = []
    field = ""
    for line in lines[1:]:
        if not line[0].isspace():
            field = line.strip()
        elif field and not line.strip().startswith(VALIDATION_LINK):
            found.append(f"{field}: {VALIDATION_DETAIL_RE.sub('', line.strip())}")
            field = ""
    return found


def failure_reason(text: str, via: str) -> str:
    """Why a failed call failed, in one line. Through Bash, the `bog`
    command's own error, without its prefix, or none: its last `bog: ` line
    that is not a warning, since the CLI prints it just before it exits,
    after any memory it printed; through MCP,
    pydantic's errors as `field: message; ...`, else the first line that is
    not an exit code."""
    lines = [line for line in mask(text).splitlines() if line.strip()]
    if via == BASH:
        errors = [
            line.removeprefix(CLI_ERROR_PREFIX)
            for line in lines
            if line.startswith(CLI_ERROR_PREFIX) and not line.startswith(CLI_WARNING_PREFIX)
        ]
        return masked(errors[-1].strip()) if errors else ""
    if lines and RAN_WITH_EXIT_CODE_RE.fullmatch(lines[0].strip()):
        lines = lines[1:]
    if not lines:
        return ""
    lines[0] = TOOL_ERROR_PREFIX_RE.sub("", lines[0].strip(), count=1)
    return masked("; ".join(_validation_errors(lines)) or lines[0])


def _settle(call: BogCall, block: Entry, alone: bool) -> None:
    """`alone` is false when the tool call holds other bog calls: its one
    result cannot say which of them failed, so none gets a reason."""
    call.pending = False
    call.error = block.get("is_error") is True
    text = result_text(block)
    call.reason = failure_reason(text, call.via) if call.error and alone else ""
    call.ids = () if call.error else _recalled(call, text)


class TranscriptCalls:
    """bog's own calls in one transcript, read incrementally: each read
    starts at `offset`, after the last complete line, and a line still being
    written is left for the next. An entry is read once by its uuid, and one
    whose uuid is in `known`, the parent's entries a fork repeats, not at
    all. `launches` are the Agent and Task calls' times by call id; the
    first and last timestamped entries give the transcript's span."""

    def __init__(self, path: Path, known: Collection[str] = ()) -> None:
        self.path = path
        self.known = known
        self.offset = 0
        self.seen: set[str] = set()
        self.launches: dict[str, str] = {}
        self.first_at: str | None = None
        self.last_at: str | None = None
        self.written_at: datetime | None = None
        self._calls: dict[str, list[BogCall]] = {}

    @property
    def calls(self) -> list[BogCall]:
        return [call for calls in self._calls.values() for call in calls]

    def update(self) -> None:
        """Read what was appended since the last read; FileNotFoundError when the file is gone."""
        stat = self.path.stat()
        self.written_at = datetime.fromtimestamp(stat.st_mtime, UTC)
        if stat.st_size <= self.offset:
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            self.feed(f.read())

    def feed(self, data: bytes) -> int:
        """Parse the complete lines of `data`, the bytes after `offset`, and
        move `offset` past them; the bytes consumed."""
        end = data.rfind(b"\n") + 1
        for entry in _parsed(data[:end]):
            self._read(entry)
        self.offset += end
        return end

    def _read(self, entry: Entry) -> None:
        uuid = _text(entry.get("uuid"))
        if uuid is not None:
            if uuid in self.seen or uuid in self.known:
                return
            self.seen.add(uuid)
        at = _text(entry.get("timestamp")) or ""
        if at:
            self.first_at = self.first_at or at
            self.last_at = at
        for b in blocks(entry) if entry.get("type") == "assistant" else ():
            tool_use_id = _text(b.get("id"))
            if b.get("type") != "tool_use" or tool_use_id is None or tool_use_id in self._calls:
                continue
            if b.get("name") in AGENT_TOOLS:
                self.launches.setdefault(tool_use_id, at)
            if calls := _calls_in(b, at):
                self._calls[tool_use_id] = calls
        for tool_use_id, b in tool_results(entry):
            calls = self._calls.get(tool_use_id, [])
            for call in calls:
                if call.pending:
                    _settle(call, b, len(calls) == 1)


@dataclass
class Run:
    """A subagent run: its agent type and description from its meta file,
    None without one; its calls; and its span, from its launch when the
    Agent call is known, else its first entry, to its last entry."""

    agent_id: str
    calls: TranscriptCalls
    agent_type: str | None = None
    description: str | None = None
    tool_use_id: str | None = None
    finished: bool = False
    launched_at: str | None = None
    meta_stamp: tuple[int, int] | None = None

    @property
    def started(self) -> str | None:
        return self.launched_at or self.calls.first_at

    @property
    def ended(self) -> str | None:
        return self.calls.last_at

    def running(self, now: datetime) -> bool:
        """Not finished, and written to lately: a killed run stops counting."""
        written = self.calls.written_at
        return not self.finished and written is not None and now - written < ACTIVE_WINDOW

    def read_meta(self, path: Path) -> None:
        try:
            stat = path.stat()
            if (stat.st_mtime_ns, stat.st_size) == self.meta_stamp:
                return
            meta = _mapping(json.loads(path.read_text(encoding="utf-8", errors="replace")))
        except (OSError, ValueError):
            return
        self.meta_stamp = (stat.st_mtime_ns, stat.st_size)
        description = _text(meta.get("description"))
        self.agent_type = _text(meta.get("agentType"))
        self.description = None if description is None else masked(description)
        self.tool_use_id = _text(meta.get("toolUseId"))
        self.finished = meta.get("finished") is True


class SessionCalls:
    """A session's own bog calls and its subagent runs, nested ones
    included, from `<session>/subagents/`; each `update` reads what was
    appended and the runs that appeared since the last."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.main = TranscriptCalls(path)
        self._runs: dict[str, Run] = {}

    @property
    def runs(self) -> list[Run]:
        return sorted(self._runs.values(), key=lambda r: (r.started or "", r.agent_id))

    def update(self) -> None:
        self.main.update()
        directory = self.path.with_suffix("") / SUBAGENTS_DIR
        for path in sorted(directory.rglob(f"{AGENT_PREFIX}*{TRANSCRIPT_SUFFIX}")):
            agent_id = path.name.removeprefix(AGENT_PREFIX).removesuffix(TRANSCRIPT_SUFFIX)
            run = self._runs.get(agent_id) or Run(agent_id, TranscriptCalls(path, self.main.seen))
            try:
                run.calls.update()
            except FileNotFoundError:  # removed since the listing
                continue
            self._runs[agent_id] = run
            run.read_meta(path.with_name(AGENT_PREFIX + agent_id + META_SUFFIX))
        launches = dict(self.main.launches)
        for run in self._runs.values():
            launches.update(run.calls.launches)
        for run in self._runs.values():
            run.launched_at = launches.get(run.tool_use_id) if run.tool_use_id else None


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


def touched_dirs(
    entries: Iterable[Entry], skip: tuple[str, ...], transcript: Iterable[Entry] | None = None
) -> list[str]:
    """The directories the entries show the session working in, in the order
    first seen: each entry's working directory as the harness recorded it,
    the directory of each file an edit tool changed, by a result that is not
    an error, and in shell commands that ran the target of a `cd` and of a
    `git -C` whose subcommand changes the repository. A call counts where
    its call or its result is among the entries; both are looked up in
    `transcript`, the whole transcript read so far, else the entries
    themselves. What a call only read is not counted, nor a denied call, nor
    the calls the extractor never reads (`skipped_call`)."""
    entries = list(entries)
    whole = entries if transcript is None else list(transcript)
    results = results_by_call(whole)
    calls = {str(b.get("id", "")): (b, e) for e in whole for b in _tool_uses(e)}
    found: dict[str, None] = {}
    counted: set[str] = set()
    for e in entries:
        cwd = e.get("cwd")
        if isinstance(cwd, str) and os.path.isabs(cwd):
            found[os.path.normpath(cwd)] = None
        ids = [str(b.get("id", "")) for b in _tool_uses(e)] + [tool_use_id for tool_use_id, _ in tool_results(e)]
        for tool_use_id in ids:
            if tool_use_id in counted or tool_use_id not in calls:
                continue
            counted.add(tool_use_id)
            call, at = calls[tool_use_id]
            result = results.get(tool_use_id)
            found.update(dict.fromkeys(_call_dirs(call, at, None if result is None else result[2], skip)))
    return list(found)


def _tool_uses(entry: Entry) -> Iterator[Entry]:
    """An assistant entry's tool_use blocks."""
    if entry.get("type") == "assistant":
        yield from (b for b in blocks(entry) if b.get("type") == "tool_use")


def _call_dirs(call: Entry, at: Entry, result: Entry | None, skip: tuple[str, ...]) -> Iterator[str]:
    """The directories one call worked in, given its entry and its result:
    an edit counts only by a result that is not an error, since a denied
    edit has an error result; a shell command counts by a result that is
    not an error or that ran and exited non-zero, since failing tests in a
    repository are work there."""
    if result is None or skipped_call(call, skip):
        return
    cwd = at.get("cwd")
    base = cwd if isinstance(cwd, str) and os.path.isabs(cwd) else None
    name, fields = str(call.get("name", "")), _mapping(call.get("input"))
    path, command = fields.get(EDIT_TOOLS.get(name, "")), fields.get("command")
    failed = result.get("is_error") is True
    if isinstance(path, str):
        if not failed and (target := _resolved(path, base)) is not None:
            yield os.path.dirname(target)
    elif (
        name == "Bash" and isinstance(command, str) and (not failed or RAN_WITH_EXIT_CODE_RE.match(result_text(result)))
    ):
        yield from _shell_dirs(command, base)


def _shell_word(word: str, base: str | None) -> str | None:
    """A shell word naming a directory, made absolute as `_resolved` does;
    None when the shell would decide its value: a variable, a substitution,
    a glob, or another user's home."""
    if UNRESOLVED_CHARS & set(word) or (word.startswith("~") and word != "~" and not word.startswith("~/")):
        return None
    return _resolved(os.path.expanduser(word), base)


def _resolved(path: str, base: str | None) -> str | None:
    """The path made absolute: a leading `~/` is home, a relative path is
    under `base`; None when it is empty or there is no base."""
    if not path:
        return None
    if path.startswith("~/"):
        path = os.path.expanduser(path)
    if not os.path.isabs(path):
        if base is None:
            return None
        path = os.path.join(base, path)
    return os.path.normpath(path)


def _shell_dirs(command: str, base: str | None) -> Iterator[str]:
    """The `cd` and `git -C` targets of a command line, each resolved against
    the directory the line is in by then."""
    for words in shell_commands(command):
        at = next((i for i, w in enumerate(words) if not ENV_ASSIGNMENT_RE.match(w)), len(words))
        program, args = (words[at], words[at + 1 :]) if at < len(words) else ("", [])
        if program == "cd":
            targets = [w for w in args if not w.startswith("-")]
            base = _shell_word(targets[0], base) if targets else None
            if base is not None:
                yield base
        elif program == "git" and (target := _git_directory(args, base)) is not None:
            yield target


def _git_directory(args: list[str], base: str | None) -> str | None:
    """The directory a git command given `-C` runs in, when its subcommand
    changes the repository; None otherwise."""
    directory: str | None = None
    given = False
    words = iter(args)
    for word in words:
        if not word.startswith("-"):
            return directory if given and _git_changes(word, list(words)) else None
        if word == "-C":
            given = True
            directory = _shell_word(next(words, ""), directory or base)
            if directory is None:
                return None
        elif word in GIT_VALUE_OPTIONS:
            next(words, None)
    return None


def _git_changes(subcommand: str, rest: list[str]) -> bool:
    """Whether a git subcommand with these words after it changes the repository."""
    first = next((w for w in rest if not w.startswith("-")), None)
    if subcommand == "checkout":
        return bool(rest)
    if subcommand == "stash":
        return not rest or rest[0].startswith("-") or rest[0] in GIT_STASH_WRITES
    if subcommand == "worktree":
        return first in GIT_WORKTREE_WRITES
    if subcommand == "tag":
        listing = any(w.split("=", 1)[0] in GIT_TAG_READ_OPTIONS or re.fullmatch(r"-n\d+", w) for w in rest)
        return first is not None and not listing
    return subcommand in GIT_WRITE_SUBCOMMANDS
