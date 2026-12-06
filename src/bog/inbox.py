"""A session's inbox: what background recall found, waiting for a hook to
deliver it.

A worker writes an item tagged with its turn's prompt id, rendered already,
so delivering needs no store. A hook claims an item by renaming it out of
`ready/`, which only one claimant can do, then reads and removes it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from bog.state import private_dir, read_json, write_json

READY_DIR = "ready"
CLAIMED_DIR = "claimed"
SUFFIX = ".json"


@dataclass(frozen=True)
class Item:
    prompt_id: str
    created: float  # epoch seconds
    memories: tuple[tuple[int, str], ...]  # id and rendered line, best first


def put(directory: Path, item: Item) -> Path:
    ready = private_dir(directory / READY_DIR)
    path = ready / f"{item.prompt_id}.{os.getpid()}.{int(item.created * 1e9)}{SUFFIX}"
    # Written beside the inbox and moved in whole, so no claimant sees half an item.
    staging = private_dir(directory / CLAIMED_DIR) / f".{path.name}"
    # A cancelled worker exits mid-write by SystemExit; its staging file goes with it.
    try:
        write_json(staging, {"prompt_id": item.prompt_id, "created": item.created, "memories": item.memories})
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    return path


def ready(directory: Path) -> list[Path]:
    try:
        names = os.listdir(directory / READY_DIR)
    except FileNotFoundError:
        return []
    return sorted(directory / READY_DIR / n for n in names if n.endswith(SUFFIX) and not n.startswith("."))


def prompt_of(path: Path) -> str:
    return path.name.split(".", 1)[0]


def claim(path: Path) -> Item | None:
    """The item, if this caller won it; None when another did or it does not parse."""
    claimed = private_dir(path.parent.parent / CLAIMED_DIR) / path.name
    try:
        os.replace(path, claimed)
    except FileNotFoundError:
        return None
    data = read_json(claimed)
    claimed.unlink(missing_ok=True)
    if data is None:
        return None
    prompt_id, created, memories = data.get("prompt_id"), data.get("created"), data.get("memories")
    if not isinstance(prompt_id, str) or not isinstance(created, (int, float)) or not isinstance(memories, list):
        return None
    found: list[tuple[int, str]] = []
    for pair in cast(list[object], memories):
        if isinstance(pair, list) and len(cast(list[object], pair)) == 2:
            memory_id, line = cast(list[object], pair)
            if isinstance(memory_id, int) and isinstance(line, str):
                found.append((memory_id, line))
    return Item(prompt_id, float(created), tuple(found))
