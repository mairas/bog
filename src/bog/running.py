"""Which sessions have a running interactive Claude Code instance, and whether
it is mid-turn.

Claude Code writes `<pid>.json` under `~/.claude/sessions` for each instance
it runs, naming the session it holds now (the name follows `/clear` and a
resume), its entrypoint, the process's start time in UTC and its status. That is
Claude Code's internal format, not a documented interface: a file missing a
field, or one that cannot be read, counts as nothing running, so a change to
the format leaves only the running markers gone.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import cast

from bog.transcripts import is_interactive

SESSIONS_ROOT = Path.home() / ".claude" / "sessions"
BUSY, IDLE = "busy", "idle"
PS_TIMEOUT_S = 5

Starts = Callable[[Collection[int]], Mapping[int, str]]


class ProcessTableUnreadable(Exception):
    """`ps` could not run or timed out: which processes live is unknown."""


def process_starts(pids: Collection[int]) -> dict[int, str]:
    """As `checked_process_starts`, but a process table that cannot be read
    is no process alive, so a reader that only shows markers shows none."""
    try:
        return checked_process_starts(pids)
    except ProcessTableUnreadable:
        return {}


def checked_process_starts(pids: Collection[int]) -> dict[int, str]:
    """Each live pid's start time as `ps -o lstart` prints it; a pid that is
    not alive is absent. One `ps` for every pid; the C locale and UTC give
    the format and zone Claude Code writes `procStart` in. Raises
    ProcessTableUnreadable when `ps` cannot run or times out."""
    if not pids:
        return {}
    try:
        result = subprocess.run(
            ["ps", "-o", "pid=,lstart=", "-p", ",".join(str(pid) for pid in sorted(pids))],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT_S,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC0"},
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ProcessTableUnreadable(f"ps: {type(e).__name__}: {e}") from None
    # ps exits 1 when a pid is gone; the live ones are still listed.
    starts: dict[int, str] = {}
    for line in result.stdout.splitlines():
        pid, _, start = line.strip().partition(" ")
        if pid.isdigit() and start.strip():
            starts[int(pid)] = start.strip()
    return starts


def running(directory: Path = SESSIONS_ROOT, starts: Starts = process_starts) -> dict[str, str]:
    """Sessions with a live interactive instance, each `busy` while any of its
    instances runs a turn, else `idle`. A file whose pid is gone, or now names
    a process started at another time, is stale. Whatever `starts` raises
    reaches the caller."""
    try:
        paths = [Path(entry.path) for entry in os.scandir(directory) if entry.name.endswith(".json")]
    except OSError:
        return {}
    candidates: list[tuple[int, str, str, str]] = []
    for path in paths:
        try:
            data: object = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if (instance := _instance(data)) is not None:
            candidates.append(instance)
    if not candidates:
        return {}
    alive = starts({pid for pid, *_ in candidates})
    found: dict[str, str] = {}
    for pid, session, started, status in candidates:
        if _collapsed(alive.get(pid, "")) == started and found.get(session) != BUSY:
            found[session] = BUSY if status == BUSY else IDLE
    return found


def _instance(data: object) -> tuple[int, str, str, str] | None:
    if not isinstance(data, dict):
        return None
    fields = cast(dict[str, object], data)
    pid, session, started, status = (fields.get(k) for k in ("pid", "sessionId", "procStart", "status"))
    entrypoint = fields.get("entrypoint")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if not isinstance(session, str) or not session or not isinstance(started, str) or not isinstance(status, str):
        return None
    if not isinstance(entrypoint, str) or not is_interactive(entrypoint):
        return None
    return pid, session, _collapsed(started), status


def _collapsed(text: str) -> str:
    return " ".join(text.split())
