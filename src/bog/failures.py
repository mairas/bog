"""Failures the user should see, and the pause after a run-stopping one.

A failure is keyed by its job and its unit (a session, a span, or a kind of
turn) and stays outstanding until the same job succeeds for the same unit
or the user runs `bog failures clear`. Every failure is also appended to
`log/failures.jsonl`. Details pass through the write-path filters.

A quota, auth, unavailable or timeout abort pauses the background workers
until the reset time the error names, else for an hour. Injection at
session start needs no model and goes on.
"""

from __future__ import annotations

import fcntl
import os
import re
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bog.mask import scrub
from bog.state import (
    FAILURES_FILE,
    LOG_DIR,
    PRIVATE_FILE,
    STATE_DIR,
    append_json_line,
    private_dir,
    read_json,
    write_json,
)

FAILURES_LOCK = "failures.lock"
FAILURE_LOG = "failures.jsonl"
PAUSE_FILE = "pause.json"
DEFAULT_PAUSE = timedelta(hours=1)
NOON = 12
# How the CLI names when a usage limit resets: "resets 3pm (Europe/Helsinki)".
RESET_RE = re.compile(r"\bresets\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap]m)?(?:\s*\(([^)\s]+)\))?", re.I)


@dataclass(frozen=True)
class Failure:
    job: str
    unit: str
    detail: str
    first: datetime
    last: datetime
    count: int


def _key(job: str, unit: str) -> str:
    return f"{job}\t{unit}"


@contextmanager
def _locked(root: Path) -> Generator[Path]:
    """The failures file, with the lock held: hooks and workers update it concurrently."""
    state = private_dir(root / STATE_DIR)
    fd = os.open(state / FAILURES_LOCK, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield state / FAILURES_FILE
    finally:
        os.close(fd)


def _entries(path: Path) -> dict[str, dict[str, object]]:
    data = read_json(path) or {}
    return {k: cast(dict[str, object], v) for k, v in data.items() if isinstance(v, dict)}


def _failure(entry: dict[str, object]) -> Failure | None:
    job, unit, detail = entry.get("job"), entry.get("unit"), entry.get("detail")
    first, last, count = entry.get("first"), entry.get("last"), entry.get("count")
    if not (isinstance(job, str) and isinstance(unit, str) and isinstance(detail, str)):
        return None
    if not (isinstance(first, str) and isinstance(last, str) and isinstance(count, int)):
        return None
    try:
        return Failure(job, unit, detail, datetime.fromisoformat(first), datetime.fromisoformat(last), count)
    except ValueError:
        return None


def record(
    root: Path, job: str, unit: str, detail: str, now: datetime, never_store: Iterable[re.Pattern[str]] = ()
) -> None:
    detail = scrub(detail, never_store)
    append_json_line(root / LOG_DIR / FAILURE_LOG, {"at": now.isoformat(), "job": job, "unit": unit, "detail": detail})
    with _locked(root) as path:
        entries = _entries(path)
        previous = _failure(entries.get(_key(job, unit), {}))
        entries[_key(job, unit)] = {
            "job": job,
            "unit": unit,
            "detail": detail,
            "first": (previous.first if previous else now).isoformat(),
            "last": now.isoformat(),
            "count": (previous.count if previous else 0) + 1,
        }
        write_json(path, entries)


def succeed(root: Path, job: str, unit: str) -> None:
    """End the failure for job and unit. Every hook calls this, so with none
    outstanding for the key it neither takes the lock nor writes."""
    # Unlocked is safe: write_json replaces the file whole, and a failure
    # recorded after this read is one this success did not end.
    if _key(job, unit) not in _entries(root / STATE_DIR / FAILURES_FILE):
        return
    with _locked(root) as path:
        entries = _entries(path)
        if entries.pop(_key(job, unit), None) is not None:
            write_json(path, entries)


def outstanding(root: Path) -> list[Failure]:
    found = (_failure(e) for e in _entries(root / STATE_DIR / FAILURES_FILE).values())
    return sorted((f for f in found if f is not None), key=lambda f: f.last)


def clear(root: Path) -> int:
    if not (root / STATE_DIR / FAILURES_FILE).exists():
        return 0
    with _locked(root) as path:
        count = len(_entries(path))
        write_json(path, {})
    return count


def notice(found: list[Failure]) -> str:
    """The one message a session is shown at its start while failures are outstanding."""
    latest = found[-1]
    plural = "failure" if len(found) == 1 else "failures"
    return (
        f"bog: {len(found)} {plural} outstanding; the latest, {latest.job} ({latest.unit}): {latest.detail}."
        " Run `bog failures` to see them and `bog failures clear` to dismiss them."
    )


def reset_time(detail: str, now: datetime) -> datetime | None:
    """The next time after now that the error says its limit resets, in the
    time zone it names; None when it names no time or an unknown zone."""
    found = RESET_RE.search(detail)
    if found is None:
        return None
    hour, minute, meridiem, zone = int(found[1]), int(found[2] or 0), (found[3] or "").lower(), found[4]
    if meridiem:
        if not 1 <= hour <= NOON:
            return None
        hour = hour % NOON + (NOON if meridiem == "pm" else 0)
    try:
        local = now.astimezone(ZoneInfo(zone)) if zone else now.astimezone()
        reset = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return reset if reset > now else reset + timedelta(days=1)


def pause(root: Path, now: datetime, detail: str) -> datetime:
    until = reset_time(detail, now) or now + DEFAULT_PAUSE
    write_json(root / STATE_DIR / PAUSE_FILE, {"until": until.isoformat()})
    return until


def paused_until(root: Path, now: datetime) -> datetime | None:
    until = (read_json(root / STATE_DIR / PAUSE_FILE) or {}).get("until")
    if not isinstance(until, str):
        return None
    try:
        when = datetime.fromisoformat(until)
    except ValueError:
        return None
    return when if when > now else None
