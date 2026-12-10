"""Retention: closed sessions' state is pruned once it has been idle for a
while.

A session's state is pruned `retention.session_hours` after its last
activity, the newest modification time of anything in its directory,
subagent runs included, once no running Claude Code instance has it open
(`bog.running`, over the instance files beside the transcripts). When
instance files exist but the process table cannot be read, nothing is
pruned. A session whose claim is held is skipped, and the claim is held
while it is pruned.

Pruning keeps the span state, the extractor's watermark, so that a resumed
session or a history run does not send spans already extracted to the
model again; everything else goes. A resumed session rebuilds its ledger
from its transcript.
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from bog import running
from bog.state import SESSIONS_DIR, SPAN_FILE, STATE_DIR, claim, safe_name


def prune_sessions(
    root: Path,
    instances: Path,
    now: datetime,
    keep: timedelta,
    starts: running.Starts = running.checked_process_starts,
) -> int | None:
    """The number of sessions pruned; None when whether they are open could not be told."""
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
    try:
        open_sessions = running.running(instances, starts)
    except running.ProcessTableUnreadable:
        return None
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
