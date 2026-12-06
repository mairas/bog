"""Detached background workers, and cancelling a session's older ones.

A worker runs in a session of its own with none of the hook's stdio, so
neither Claude Code waiting on the hook's output nor it killing the hook's
process group touches it, and the hook returns as soon as the worker has
started. Its stderr is appended to a log, since a worker still running may
hold it. Each worker is registered under the session's state by pid, with
the prompt it works for; cancelling kills its whole process group, its own
model calls included.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from bog.state import PRIVATE_FILE, private_dir

WORKERS_DIR = "workers"
# Longer than any worker runs: a registration this old belongs to a worker
# that died without removing it, and its pid may since name another process.
WORKER_MAX_AGE_S = 15 * 60


def detach(argv: Sequence[str], cwd: Path, log: Path) -> int:
    """Start the process detached, its stderr appended to the log; its pid."""
    private_dir(log.parent)
    err = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, PRIVATE_FILE)
    try:
        process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err,
            cwd=cwd,
            start_new_session=True,
        )
    finally:
        os.close(err)
    return process.pid


def start(directory: Path, argv: Sequence[str], cwd: Path, log: Path, tag: str) -> int:
    """Start the worker detached and register it under the directory with its tag."""
    pid = detach(argv, cwd, log)
    entry = private_dir(directory / WORKERS_DIR) / str(pid)
    fd = os.open(entry, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(tag)
    return pid


def registered(directory: Path, pid: int) -> bool:
    return (directory / WORKERS_DIR / str(pid)).exists()


def unregister(directory: Path, pid: int) -> None:
    (directory / WORKERS_DIR / str(pid)).unlink(missing_ok=True)


def cancel(directory: Path, keep: str) -> list[int]:
    """Kill every registered worker whose tag is not `keep`; the pids signalled."""
    workers = directory / WORKERS_DIR
    try:
        entries = list(workers.iterdir())
    except FileNotFoundError:
        return []
    killed: list[int] = []
    for entry in entries:
        try:
            tag = entry.read_text(encoding="utf-8")
            age = time.time() - entry.stat().st_mtime
        except OSError:
            continue
        if tag == keep:
            continue
        entry.unlink(missing_ok=True)
        if not entry.name.isdigit() or age > WORKER_MAX_AGE_S:
            continue
        try:
            # The worker leads its own process group: its model calls die with it.
            os.killpg(int(entry.name), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue
        killed.append(int(entry.name))
    return killed
