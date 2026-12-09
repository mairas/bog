"""bog's MCP server, run by Claude Code over stdio as `bog mcp`: `search`,
`get` and `save`. None of them calls a model; the bog-recall agent does the
rephrasing and retrying.

The session's directory, whose scopes rank search hits and scope saves, is
the project directory Claude Code names in CLAUDE_PROJECT_DIR when it starts
an MCP server. The server's own working directory is only a fallback:
Claude Code leaves it at its own in a terminal session, but starts servers
elsewhere in other modes.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from bog import config, recall, render
from bog.context import Context, detect
from bog.store.store import Changes, Draft, Store, StoreError, StoreWarning

SERVER_NAME = "bog"
PROJECT_DIR_ENV = "CLAUDE_PROJECT_DIR"
NO_MATCH = "No memories match."
ID_PREFIX = "bog:"
# Session summaries come from the sweep, not from a session's own save.
SaveKind = Literal["learning", "decision", "preference", "checkpoint", "note"]
INSTRUCTIONS = (
    "bog is the user's memory store: lessons, decisions, preferences and checkpoints from earlier sessions."
    " Search it before work that earlier sessions may have learned about, and save what a later session"
    " should know. A memory is named by its id, bog:<id>; to update one, save the new version with"
    " `supersedes` set to its id. A checkpoint records unfinished work with status open; close it by saving"
    " it again with status done and `supersedes` set to its id."
)


def session_dir() -> Path:
    return Path(os.environ.get(PROJECT_DIR_ENV) or os.getcwd())


def memory_id(value: int | str) -> int:
    text = str(value).removeprefix(ID_PREFIX)
    if not text.isascii() or not text.isdigit():
        raise ToolError(f"not a memory id: {value}")
    return int(text)


def build(root: Path, directory: Path, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> MCPServer:
    settings = config.load(root / config.CONFIG_FILE)
    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @cache
    def context() -> Context:
        return detect(directory, settings)

    # Tools run in worker threads, and a SQLite connection stays in the thread
    # that opened it: each call opens the store.
    def store() -> Store:
        return Store(root, settings.never_store)

    @server.tool(structured_output=False)
    def search(query: str) -> str:
        """Search bog's current memories by keywords, ranked for the session's repo, language and tools. Each
        result line is bog:<id>, kind, age in days and summary; `get` gives a memory in full."""
        with store() as s:
            memories = recall.search(s, query, context(), settings.recall)
        return render.recall_block(memories, clock()) or NO_MATCH

    @server.tool(structured_output=False)
    def get(id: int | str) -> str:
        """A memory in full by its id (bog:<id> or the number), with the id that replaced it if it is no
        longer current."""
        wanted = memory_id(id)
        with store() as s:
            memory = s.get(wanted)
            if memory is None:
                raise ToolError(f"no memory {ID_PREFIX}{wanted}")
            successor = memory.superseded_by
            if successor is None:
                successor = s.index.superseder(memory.id)
        return render.detail(memory, clock(), successor)

    @server.tool(structured_output=False)
    def save(
        kind: SaveKind,
        title: str,
        summary: str = "",
        body: str = "",
        status: str = "",
        scope: list[str] | str | None = None,
        tags: list[str] | None = None,
        supersedes: int | str | None = None,
    ) -> str:
        """Save a memory: a lesson (learning), a decision, a preference, a checkpoint of unfinished work
        (status open or done) or a note. The summary is the one line later sessions see. `scope` is a list
        of scopes or one scope; a scope is repo:<owner>/<name>, dir:~/<path>, umbrella:<name>, lang:<name>,
        tool:<name> or everywhere. With `supersedes` set to a memory's id, the save replaces the current
        version of that memory and keeps its scope unless one is given; without it, the save is a new memory
        with the session's scope unless one is given. Returns the new memory's id."""
        given = None if scope is None else (scope,) if isinstance(scope, str) else tuple(scope)
        target = None if supersedes is None else memory_id(supersedes)
        with warnings.catch_warnings(record=True) as caught, store() as s:
            warnings.simplefilter("always", StoreWarning)
            try:
                if target is None:
                    scopes = context().scopes if given is None else given
                    draft = Draft(kind, title, summary, body, scopes, tuple(tags or ()), status)
                    memory = s.save(draft, clock())
                else:
                    changes = Changes(kind, title, summary, body, given, tuple(tags or ()), status)
                    memory = s.revise(target, changes, clock())
            except StoreError as e:
                raise ToolError(str(e)) from None
        return "\n".join([render.written(memory), *(f"warning: {w.message}" for w in caught)])

    return server


def serve(root: Path) -> None:
    build(root, session_dir()).run("stdio")
