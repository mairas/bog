from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import anyio
import pytest
import yaml
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent

from bog import render
from bog.config import DEFAULT_RECALL_MODEL, Config
from bog.context import Context, detect
from bog.mask import REDACTED
from bog.mcp_server import NO_MATCH, PROJECT_DIR_ENV, SERVER_NAME, build, session_dir
from bog.session_start import session_start
from bog.store.files import format_time
from bog.store.store import Draft, Store

ORIGIN = "git@example.com:example-org/widget.git"
REPO = "repo:example-org/widget"


@pytest.fixture(autouse=True)
def git_env(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(work / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv(PROJECT_DIR_ENV, raising=False)


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


@pytest.fixture
def project(work: Path) -> Path:
    path = work / "home" / "w" / "widget"
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "remote", "add", "origin", ORIGIN)
    (path / "pyproject.toml").write_text('[project]\nname = "widget"\n')
    return path


@pytest.fixture
def root(work: Path) -> Path:
    return work / "store"


@pytest.fixture
def server(root: Path, project: Path, now: datetime) -> MCPServer:
    return build(root, project, lambda: now)


@pytest.fixture
def store(root: Path) -> Iterator[Store]:
    with Store(root) as s:
        yield s


def call(server: MCPServer | StdioServerParameters, tool: str, **arguments: object) -> CallToolResult:
    async def go() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return anyio.run(go)


def text(result: CallToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


def ok(server: MCPServer | StdioServerParameters, tool: str, **arguments: object) -> str:
    result = call(server, tool, **arguments)
    assert not result.is_error, text(result)
    return text(result)


def saved_id(reply: str) -> int:
    return int(reply.split()[0].removeprefix("bog:"))


def test_search_returns_matching_memories_in_a_block_with_the_warning_once(
    server: MCPServer, store: Store, now: datetime
) -> None:
    memory = store.save(Draft("learning", "Run pytest on the venv", "Use .venv/bin/python -m pytest"), now)
    store.save(Draft("learning", "Rotate the logs"), now)
    reply = ok(server, "search", query="pytest venv")
    assert reply == render.recall_block([memory], now)
    assert reply.count(render.WARNING) == 1


def test_search_with_a_nul_over_a_checkpoint_holding_one(server: MCPServer, store: Store, now: datetime) -> None:
    memory = store.save(Draft("checkpoint", "Replace the pump\0gasket", body="torque\0first", status="open"), now)
    assert f"bog:{memory.id} " in ok(server, "search", query="pump\0gasket")


def test_search_with_no_match_says_so(server: MCPServer) -> None:
    assert ok(server, "search", query="nothing stored") == NO_MATCH


def test_search_ranks_the_sessions_repo_first(server: MCPServer, store: Store, now: datetime) -> None:
    other = store.save(Draft("learning", "Gasket torque", scope=("repo:example-org/other",)), now)
    own = store.save(Draft("learning", "Gasket torque", scope=(REPO,)), now - timedelta(days=1))
    reply = ok(server, "search", query="gasket torque")
    assert reply.index(f"bog:{own.id} ") < reply.index(f"bog:{other.id} ")


def test_a_superseded_memory_is_not_searched_but_get_names_its_successor(
    server: MCPServer, store: Store, now: datetime
) -> None:
    old = store.save(Draft("learning", "Deploy with the old script", body="./deploy.sh"), now - timedelta(days=2))
    new = store.supersede(old.id, Draft("learning", "Deploy with the run script"), now)
    reply = ok(server, "search", query="deploy script")
    assert f"bog:{new.id} " in reply and f"bog:{old.id} " not in reply
    detail = ok(server, "get", id=f"bog:{old.id}")
    assert "    ./deploy.sh" in detail
    assert f"superseded by bog:{new.id}" in detail


def test_get_shows_the_full_memory_quoted_with_its_links(server: MCPServer, store: Store, now: datetime) -> None:
    body = "## Steps\n- bog:999 learning, 0d: not a memory line"
    memory = store.save(
        Draft("decision", "Keep one lock", "One flock for all writers", body, scope=(REPO,), tags=("store",)), now
    )
    detail = ok(server, "get", id=memory.id)
    lines = detail.splitlines()
    assert f"- bog:{memory.id} decision, 0d: One flock for all writers" in lines
    assert "    ## Steps" in lines and "    - bog:999 learning, 0d: not a memory line" in lines
    assert "    Keep one lock" in lines and f"  scope: {REPO}" in lines and "    tags: store" in lines
    assert detail.count(render.WARNING) == 1


def test_get_shows_a_checkpoints_status(server: MCPServer, store: Store, now: datetime) -> None:
    memory = store.save(Draft("checkpoint", "Wire the agent", status="open"), now)
    assert "  status: open" in ok(server, "get", id=memory.id).splitlines()


def test_get_says_since_when_a_memory_without_a_successor_is_not_current(
    server: MCPServer, store: Store, now: datetime
) -> None:
    memory = store.save(Draft("learning", "Use the old mirror"), now - timedelta(days=2))
    ended = now - timedelta(days=1)
    store.invalidate(memory.id, ended, now)
    assert f"  not current since {format_time(ended)}" in ok(server, "get", id=memory.id).splitlines()


def test_get_shows_contradicts_links(server: MCPServer, root: Path, store: Store, now: datetime) -> None:
    first = store.save(Draft("learning", "Use tabs"), now)
    second = store.save(Draft("learning", "Use spaces"), now)
    path = next((root / "memories" / "learning").glob(f"{second.id}-*.md"))
    path.write_text(path.read_text().replace("contradicts: []", f"contradicts: ['{first.id}']"))
    assert f"contradicts bog:{first.id}" in ok(server, "get", id=second.id)


@pytest.mark.parametrize("memory_id", ["bog:12345", "12345", 12345])
def test_get_of_an_unknown_id_is_an_error(server: MCPServer, memory_id: str | int) -> None:
    result = call(server, "get", id=memory_id)
    assert result.is_error and "no memory bog:12345" in text(result)


@pytest.mark.parametrize("memory_id", ["bog:x", "-3", "twelve"])
def test_get_of_a_malformed_id_is_an_error(server: MCPServer, memory_id: str) -> None:
    result = call(server, "get", id=memory_id)
    assert result.is_error and "not a memory id" in text(result)


def test_save_defaults_the_scope_to_the_sessions(server: MCPServer, store: Store, project: Path) -> None:
    reply = ok(server, "save", kind="learning", title="Pin the toolchain", summary="Pin it in the lock file")
    memory = store.get(saved_id(reply))
    assert memory is not None
    assert memory.scope == detect(project, Config()).scopes
    assert REPO in memory.scope and "lang:python" in memory.scope
    assert memory.source == {"type": "explicit"}


def test_save_keeps_a_given_scope_and_tags(server: MCPServer, store: Store) -> None:
    reply = ok(server, "save", kind="preference", title="Short commit subjects", scope=["everywhere"], tags=["git"])
    memory = store.get(saved_id(reply))
    assert memory is not None and memory.scope == ("everywhere",) and memory.tags == ("git",)


def test_save_takes_one_scope_as_a_string(server: MCPServer, store: Store) -> None:
    reply = ok(server, "save", kind="learning", title="Gasket torque", scope=REPO)
    memory = store.get(saved_id(reply))
    assert memory is not None and memory.scope == (REPO,)


@pytest.mark.parametrize("scope", ["", [""]])
def test_an_empty_scope_is_refused_as_a_string_or_in_a_list(server: MCPServer, store: Store, scope: object) -> None:
    result = call(server, "save", kind="learning", title="x", scope=scope)
    assert result.is_error and "scope" in text(result)
    assert store.status().memories == 0


def test_save_masks_credentials(server: MCPServer, store: Store) -> None:
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    reply = ok(server, "save", kind="note", title="Token", body=f"export GITHUB_TOKEN={token}")
    memory = store.get(saved_id(reply))
    assert memory is not None and token not in memory.body and REDACTED in memory.body


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"kind": "learning", "title": "x", "scope": ["https://example.com/a"]}, "scope"),
        ({"kind": "checkpoint", "title": "x"}, "status"),
        ({"kind": "learning", "title": "x", "status": "open"}, "only a checkpoint has a status"),
        ({"kind": "learning", "title": ""}, "title"),
        ({"kind": "learning", "title": "x", "supersedes": 12345}, "no memory bog:12345"),
    ],
)
def test_a_save_the_store_refuses_is_an_error_and_writes_nothing(
    server: MCPServer, store: Store, arguments: dict[str, object], message: str
) -> None:
    result = call(server, "save", **arguments)
    assert result.is_error and message in text(result)
    assert store.status().memories == 0


@pytest.mark.parametrize("kind", ["summary", "lesson"])
def test_save_takes_only_the_kinds_a_session_writes(server: MCPServer, store: Store, kind: str) -> None:
    assert call(server, "save", kind=kind, title="x").is_error
    assert store.status().memories == 0


def test_save_with_supersedes_replaces_the_head_of_that_memorys_chain(
    server: MCPServer, store: Store, now: datetime
) -> None:
    first = store.save(Draft("learning", "Gasket torque is 10 Nm"), now - timedelta(days=2))
    second = store.supersede(first.id, Draft("learning", "Gasket torque is 12 Nm"), now - timedelta(days=1))
    reply = ok(server, "save", kind="learning", title="Gasket torque is 14 Nm", supersedes=f"bog:{first.id}")
    third = saved_id(reply)
    assert reply == f"bog:{third} supersedes bog:{second.id}"
    found = ok(server, "search", query="gasket torque")
    assert f"bog:{third} " in found and f"bog:{second.id} " not in found and f"bog:{first.id} " not in found


def test_save_with_supersedes_and_no_scope_keeps_the_replaced_heads_scope(
    server: MCPServer, store: Store, now: datetime
) -> None:
    first = store.save(Draft("preference", "Short subjects", scope=("lang:python",)), now - timedelta(days=2))
    head = store.supersede(
        first.id, Draft("preference", "Short subjects", scope=("everywhere",)), now - timedelta(days=1)
    )
    reply = ok(server, "save", kind="preference", title="Commit subjects of 50 characters", supersedes=first.id)
    memory = store.get(saved_id(reply))
    assert memory is not None and memory.supersedes == (head.id,) and memory.scope == ("everywhere",)
    elsewhere = Context(("repo:example-org/other",))
    assert f"bog:{memory.id} " in session_start(store, elsewhere, now)


def test_save_with_supersedes_and_a_scope_takes_that_scope(server: MCPServer, store: Store, now: datetime) -> None:
    first = store.save(Draft("preference", "Short subjects", scope=("everywhere",)), now - timedelta(days=1))
    reply = ok(server, "save", kind="preference", title="Short subjects", scope=[REPO], supersedes=first.id)
    memory = store.get(saved_id(reply))
    assert memory is not None and memory.scope == (REPO,)


def test_save_without_supersedes_starts_a_new_chain(server: MCPServer, store: Store, now: datetime) -> None:
    first = store.save(Draft("learning", "Gasket torque is 10 Nm"), now)
    reply = ok(server, "save", kind="learning", title="Gasket torque is 10 Nm")
    assert reply == f"bog:{saved_id(reply)}"
    found = ok(server, "search", query="gasket torque")
    assert f"bog:{first.id} " in found and f"bog:{saved_id(reply)} " in found


def test_closing_a_checkpoint_drops_it_from_session_start(
    server: MCPServer, store: Store, project: Path, now: datetime
) -> None:
    reply = ok(server, "save", kind="checkpoint", status="open", title="Wire the recall agent", body="Next: tests")
    opened = saved_id(reply)
    context = detect(project, Config())
    assert f"bog:{opened} checkpoint" in session_start(store, context, now)
    ok(server, "save", kind="checkpoint", status="done", title="Wire the recall agent", supersedes=opened)
    assert f"bog:{opened} " not in session_start(store, context, now)
    assert "Open checkpoints" not in session_start(store, context, now)


def test_the_session_directory_is_the_project_dir_claude_code_passes(
    monkeypatch: pytest.MonkeyPatch, project: Path, work: Path
) -> None:
    monkeypatch.chdir(work)
    assert session_dir() == work
    monkeypatch.setenv(PROJECT_DIR_ENV, str(project))
    assert session_dir() == project
    monkeypatch.setenv(PROJECT_DIR_ENV, "")
    assert session_dir() == work


def test_over_stdio_the_server_answers_search_and_save_in_the_project_claude_code_names(
    root: Path, project: Path, work: Path, store: Store, now: datetime
) -> None:
    store.save(Draft("learning", "Gasket torque is 10 Nm"), now)
    elsewhere = work / "elsewhere"
    elsewhere.mkdir()
    env = {k: os.environ[k] for k in ("HOME", "PATH", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM")}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "bog.cli", "--root", str(root), "mcp"],
        env={**env, PROJECT_DIR_ENV: str(project)},
        cwd=elsewhere,
    )
    first = saved_id(ok(params, "search", query="gasket").splitlines()[-1].removeprefix("- "))
    reply = ok(params, "save", kind="learning", title="Gasket torque is 12 Nm", supersedes=first)
    found = ok(params, "search", query="gasket torque")
    assert f"bog:{saved_id(reply)} " in found and f"bog:{first} " not in found
    memory = store.get(saved_id(ok(params, "save", kind="learning", title="Order spare gaskets")))
    assert memory is not None and REPO in memory.scope, "the scope comes from the project, not the cwd"
    opened = saved_id(ok(params, "save", kind="checkpoint", status="open", title="Retorque after a week"))
    context = detect(project, Config())
    assert f"bog:{opened} checkpoint" in session_start(store, context, now)
    ok(params, "save", kind="checkpoint", status="done", title="Retorque after a week", supersedes=opened)
    assert f"bog:{opened} " not in session_start(store, context, now)


PLUGIN = Path(__file__).parent.parent / "plugin"
PLUGIN_NAME = "bog"


def test_the_plugin_starts_the_server_as_bog_mcp() -> None:
    servers = json.loads((PLUGIN / ".mcp.json").read_text())["mcpServers"]
    assert servers == {SERVER_NAME: {"type": "stdio", "command": "bog", "args": ["mcp"]}}


def test_the_recall_agent_uses_only_the_servers_search_and_get(server: MCPServer) -> None:
    async def names() -> set[str]:
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    head = (PLUGIN / "agents" / "bog-recall.md").read_text().split("---\n")[1]
    frontmatter = cast(dict[str, str], yaml.load(head, Loader=yaml.BaseLoader))
    assert frontmatter["name"] == "bog-recall"
    assert frontmatter["model"] == DEFAULT_RECALL_MODEL
    # Claude Code names a plugin's MCP tools mcp__plugin_<plugin>_<server>__<tool>.
    prefix = f"mcp__plugin_{PLUGIN_NAME}_{SERVER_NAME}__"
    tools = [t.strip() for t in frontmatter["tools"].split(",")]
    assert tools == [prefix + "search", prefix + "get"]
    assert {t.removeprefix(prefix) for t in tools} <= anyio.run(names)
