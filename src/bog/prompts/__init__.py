"""Frozen prompts. A prompt file starts with "version: <name>" and a blank
line; the text after them is the prompt. A version names one text for
good: the registry records each prompt version's hash when it is first
used, and refuses the same version with another text, so whatever a model
call produced under a version was produced by one text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

VERSION_RE = re.compile(r"\Aversion: (\S+)\n\n")
PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600
REGISTRY_FILE = "prompts.jsonl"
BUNDLED_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str
    sha256: str  # of the text


class PromptChanged(ValueError):
    """A prompt whose text changed under a version already used."""


def load_prompt(name: str, path: Path) -> Prompt:
    raw = path.read_text(encoding="utf-8")
    found = VERSION_RE.match(raw)
    if not found:
        raise ValueError(f"{path}: the first line must be 'version: <name>', then a blank line")
    text = raw[found.end() :]
    return Prompt(name, found.group(1), text, hashlib.sha256(text.encode()).hexdigest())


def _frozen(registry: Path) -> dict[tuple[str, str], str]:
    """The first hash recorded for each prompt name and version. A torn last
    line, left by a killed writer, is ignored."""
    try:
        lines = registry.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    hashes: dict[tuple[str, str], str] = {}
    for line in lines:
        try:
            record: object = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        fields = cast(dict[str, object], record)
        name, version, sha = fields.get("name"), fields.get("version"), fields.get("sha256")
        if isinstance(name, str) and isinstance(version, str) and isinstance(sha, str):
            hashes.setdefault((name, version), sha)
    return hashes


def _append(registry: Path, line: str) -> None:
    if not registry.parent.exists():
        registry.parent.mkdir(parents=True, mode=PRIVATE_DIR)
    data = (line + "\n").encode()
    fd = os.open(registry, os.O_RDWR | os.O_CREAT | os.O_APPEND, PRIVATE_FILE)
    try:
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            data = b"\n" + data
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)


def freeze(prompt: Prompt, registry: Path) -> None:
    """Refuse a prompt whose text changed under a version the registry
    holds; record a version it does not."""
    known = _frozen(registry).get((prompt.name, prompt.version))
    if known is None:
        _append(registry, json.dumps({"name": prompt.name, "version": prompt.version, "sha256": prompt.sha256}))
    elif known != prompt.sha256:
        raise PromptChanged(
            f"the {prompt.name} prompt's text changed under version {prompt.version}, "
            f"which {registry} already holds: give it a new version"
        )


def bundled(name: str, registry: Path) -> Prompt:
    """One of bog's own prompts, from `<name>.md` beside this module, frozen
    in the registry."""
    prompt = load_prompt(name, BUNDLED_DIR / f"{name}.md")
    freeze(prompt, registry)
    return prompt
