"""Retention: closed sessions' state is pruned once it has been idle for a
while, and bog's logs are trimmed.

A session's state is pruned `retention.session_hours` after its last
activity, the newest modification time of anything in its directory,
subagent runs included, once no running Claude Code instance of any
entrypoint has it open (`bog.running.open_sessions`, over the instance files
beside the transcripts). When the running instances cannot be checked, nothing
is pruned: the instance directory exists but cannot be read, one of its
instance files does not parse as an instance, or the process table cannot
be read; the sweep records that as a retention failure. A session whose
claim is held is skipped, and the claim is held while it is pruned.

Pruning keeps the span state, the extractor's watermark, so that a resumed
session or a history run does not send spans already extracted to the
model again; everything else goes. A resumed session rebuilds its ledger
from its transcript.

A JSON log loses its lines whose `at` time is older than
`retention.log_days`; a line with no readable time, a naive one included,
is kept. The trim holds the log directory's append lock exclusively and
replaces the file atomically. A plain-text worker log, which holds no
times, is cut to its last `TEXT_LOG_BYTES` at a line boundary when it grows
past that, in place, so a worker still writing to it keeps its file.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

from bog import running
from bog.failures import FAILURE_LOG
from bog.hooks import EXTRACT_WORKER_LOG, SWEEP_WORKER_LOG, WORKER_LOG
from bog.injection_log import INJECTION_LOG
from bog.state import LOG_DIR, PRIVATE_FILE, SESSIONS_DIR, SPAN_FILE, STATE_DIR, append_lock, claim, safe_name

TEXT_LOG_BYTES = 1024 * 1024
TEXT_LOGS = (WORKER_LOG, SWEEP_WORKER_LOG, EXTRACT_WORKER_LOG)


def prune_sessions(
    root: Path,
    instances: Path,
    now: datetime,
    keep: timedelta,
    starts: running.Starts = running.checked_process_starts,
) -> int:
    """The number of sessions pruned. Raises InstancesUnreadable or
    ProcessTableUnreadable, having pruned nothing, when whether they are open
    cannot be told."""
    base = root / STATE_DIR / SESSIONS_DIR
    try:
        entries = sorted(base.iterdir())
    except FileNotFoundError:
        return 0
    idle = [
        d
        for d in entries
        if safe_name(d.name) is not None
        and d.is_dir()
        and not d.is_symlink()
        and _prunable(d)
        and now.timestamp() - last_activity(d) >= keep.total_seconds()
    ]
    if not idle:
        return 0
    open_sessions = running.open_sessions(instances, starts)
    pruned = 0
    for directory in idle:
        if directory.name in open_sessions:
            continue
        with claim(root, directory.name) as held:
            if not held:
                continue
            _prune(directory)
        pruned += 1
    return pruned


def last_activity(directory: Path) -> float:
    """The newest modification time, in epoch seconds, of the directory or anything under it."""
    newest = directory.lstat().st_mtime
    for current, dirs, files in os.walk(directory):
        for name in (*dirs, *files):
            try:
                newest = max(newest, (Path(current) / name).lstat().st_mtime)
            except FileNotFoundError:
                continue
    return newest


def _prunable(directory: Path) -> bool:
    return {p.name for p in directory.iterdir()} != {SPAN_FILE}


def _prune(directory: Path) -> None:
    if not (directory / SPAN_FILE).is_file():
        shutil.rmtree(directory)
        return
    for path in directory.iterdir():
        if path.name == SPAN_FILE:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def trim_logs(root: Path, now: datetime, keep: timedelta) -> None:
    """Trim every JSON log bog appends to and cut every worker log."""
    from bog.sweep import SWEEP_LOG

    logs = root / LOG_DIR
    for name in (INJECTION_LOG, SWEEP_LOG, FAILURE_LOG):
        trim_json_log(logs / name, now - keep)
    for name in TEXT_LOGS:
        cut_text_log(logs / name)


def trim_json_log(path: Path, before: datetime) -> int:
    """Drop the lines whose time is earlier than `before`; how many went."""
    if not path.exists():
        return 0
    removed = 0
    with append_lock(path.parent, exclusive=True):
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
        try:
            with os.fdopen(fd, "wb") as out, path.open("rb") as log:
                for line in log:
                    if _earlier(line, before):
                        removed += 1
                    else:
                        out.write(line)
            if removed:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return removed


def _earlier(line: bytes, before: datetime) -> bool:
    try:
        value: object = json.loads(line)
    except ValueError:
        return False
    when = cast(dict[str, object], value).get("at") if isinstance(value, dict) else None
    if not isinstance(when, str):
        return False
    try:
        at = datetime.fromisoformat(when)
    except ValueError:
        return False
    return at.tzinfo is not None and at < before


def cut_text_log(path: Path, limit: int = TEXT_LOG_BYTES) -> bool:
    """Keep the log's whole lines within its last `limit` bytes; whether it was cut."""
    try:
        f = path.open("r+b")
    except FileNotFoundError:
        return False
    with f:
        size = os.fstat(f.fileno()).st_size
        if size <= limit:
            return False
        # One byte more than the window tells whether it starts at a line's start.
        f.seek(size - limit - 1)
        window = f.read(limit + 1)
        tail = window[window.find(b"\n") + 1 :] if b"\n" in window else b""
        f.seek(0)
        f.write(tail)
        f.truncate()
    return True
