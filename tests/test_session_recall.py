"""The plugin's session-recall skill and its transcript-reader agent, held to
the bog command and the MCP server they name."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import cast

import yaml

from bog.cli import parser
from bog.mcp_server import SERVER_NAME

PLUGIN = Path(__file__).resolve().parent.parent / "plugin"
SKILL = PLUGIN / "skills" / "session-recall" / "SKILL.md"
PLUGIN_NAME = "bog"
OPTIONAL_RE = re.compile(r"\s*\[[^]]*\]")
PLACEHOLDER_RE = re.compile(r"<[^>]*>")


def frontmatter(path: Path) -> dict[str, str]:
    return cast(dict[str, str], yaml.load(path.read_text().split("---\n")[1], Loader=yaml.BaseLoader))


def test_the_transcript_reader_runs_on_haiku_with_only_read() -> None:
    # These two fields keep it cheap and keep a recalled session from making it act.
    reader = frontmatter(PLUGIN / "agents" / "transcript-reader.md")
    assert (reader["name"], reader["model"], reader["tools"]) == ("transcript-reader", "haiku", "Read")


def test_the_skill_dispatches_the_plugins_transcript_reader() -> None:
    assert frontmatter(SKILL)["name"] == "session-recall"
    # Claude Code names a plugin's agents <plugin>:<agent>.
    assert f'subagent_type: "{PLUGIN_NAME}:transcript-reader"' in SKILL.read_text()


def test_the_skill_names_the_servers_search_and_get() -> None:
    text = SKILL.read_text()
    tools = set(re.findall(r"mcp__plugin_\w+?__\w+", text))
    prefix = f"mcp__plugin_{PLUGIN_NAME}_{SERVER_NAME}__"
    assert tools == {prefix + "search", prefix + "get"}


def test_every_command_in_the_skill_parses_as_a_bog_command() -> None:
    commands = [line.strip() for line in SKILL.read_text().splitlines() if line.strip().startswith("bog ")]
    assert {shlex.split(c)[2] for c in commands} == {"search", "condense"}
    for command in commands:
        # Placeholders become a value; the optional flags, in brackets, are dropped and then each tried.
        filled = PLACEHOLDER_RE.sub("x", command.replace("<YYYY-MM-DD>", "2026-01-01"))
        required = OPTIONAL_RE.sub("", filled)
        parser().parse_args(shlex.split(required)[1:])
        for optional in OPTIONAL_RE.findall(filled):
            parser().parse_args([*shlex.split(required)[1:], *shlex.split(optional.strip()[1:-1])])
