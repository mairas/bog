from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import pytest

from bog.prompts import PromptChanged, bundled, freeze, load_prompt


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_file(work: Path, text: str, name: str = "recall-queries.md") -> Path:
    path = work / name
    path.write_text(text)
    return path


def test_a_version_line_a_blank_line_then_the_text(work: Path) -> None:
    prompt = load_prompt("queries", prompt_file(work, "version: queries-7\n\nDo the thing.\n"))
    assert (prompt.name, prompt.version, prompt.text) == ("queries", "queries-7", "Do the thing.\n")
    assert prompt.sha256 == sha("Do the thing.\n"), "the hash is of the text, without the version line"


@pytest.mark.parametrize("text", ["Do the thing.\n", "version: x-1\nDo the thing.\n", "version:\n\nDo it.\n"])
def test_a_prompt_file_without_a_version_line_is_refused(work: Path, text: str) -> None:
    with pytest.raises(ValueError, match="version: <name>"):
        load_prompt("queries", prompt_file(work, text))


def registry_lines(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_new_version_is_frozen_once(work: Path) -> None:
    registry = work / "state" / "prompts.jsonl"
    prompt = load_prompt("queries", prompt_file(work, "version: q-1\n\nAsk.\n"))
    freeze(prompt, registry)
    freeze(prompt, registry)
    assert registry_lines(registry) == [{"name": "queries", "version": "q-1", "sha256": sha("Ask.\n")}]
    assert stat.S_IMODE(registry.stat().st_mode) == 0o600
    assert stat.S_IMODE(registry.parent.stat().st_mode) == 0o700


def test_a_changed_text_under_a_frozen_version_is_refused(work: Path) -> None:
    registry = work / "prompts.jsonl"
    path = prompt_file(work, "version: q-1\n\nAsk.\n")
    freeze(load_prompt("queries", path), registry)
    path.write_text("version: q-1\n\nAsk differently.\n")
    with pytest.raises(PromptChanged, match="queries prompt's text changed under version q-1"):
        freeze(load_prompt("queries", path), registry)
    assert len(registry_lines(registry)) == 1, "the refused text is not recorded"


def test_a_changed_text_under_a_new_version_is_frozen(work: Path) -> None:
    registry = work / "prompts.jsonl"
    freeze(load_prompt("queries", prompt_file(work, "version: q-1\n\nAsk.\n")), registry)
    freeze(load_prompt("queries", prompt_file(work, "version: q-2\n\nAsk differently.\n")), registry)
    freeze(load_prompt("pick", prompt_file(work, "version: q-1\n\nPick.\n")), registry)
    assert [(r["name"], r["version"]) for r in registry_lines(registry)] == [
        ("queries", "q-1"),
        ("queries", "q-2"),
        ("pick", "q-1"),
    ], "versions are per prompt name"


def test_a_torn_last_line_is_ignored_and_the_next_record_starts_its_own(work: Path) -> None:
    registry = work / "prompts.jsonl"
    registry.write_text(json.dumps({"name": "pick", "version": "p-1", "sha256": "abc"}) + '\n{"name": "qu')
    freeze(load_prompt("queries", prompt_file(work, "version: q-1\n\nAsk.\n")), registry)
    lines = registry.read_text().splitlines()
    assert json.loads(lines[-1]) == {"name": "queries", "version": "q-1", "sha256": sha("Ask.\n")}
    assert lines[1] == '{"name": "qu'


@pytest.mark.parametrize(
    "name",
    [
        "recall-queries",
        "recall-pick",
        "judge-screen",
        "judge-grade",
        "extract-draft",
        "extract-reconcile",
        "extract-grade",
    ],
)
def test_a_bundled_prompt_is_frozen_when_used(work: Path, name: str) -> None:
    registry = work / "prompts.jsonl"
    prompt = bundled(name, registry)
    assert prompt.name == name and prompt.version.startswith(name) and prompt.text.strip()
    assert registry_lines(registry) == [{"name": name, "version": prompt.version, "sha256": prompt.sha256}]
