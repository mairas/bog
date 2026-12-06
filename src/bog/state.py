"""bog's own files beside the store: state under `state/`, logs under `log/`,
directories 0700 and files 0600.

This module stays light, standard library only and nothing that imports
PyYAML or SQLite, because hooks run it on every tool batch.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import cast

STATE_DIR = "state"
LOG_DIR = "log"
SESSIONS_DIR = "sessions"
# Outstanding failures, under state/: hooks look for it before importing bog.failures.
FAILURES_FILE = "failures.json"
PRIVATE_DIR, PRIVATE_FILE = 0o700, 0o600
# Session and prompt ids become file names: Claude Code's are UUIDs.
SAFE_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def private_dir(path: Path) -> Path:
    """The directory, with every missing ancestor created 0700: mkdir's
    parents option would create them under the caller's umask."""
    missing: list[Path] = []
    p = path
    while not p.is_dir():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir(mode=PRIVATE_DIR, exist_ok=True)
    return path


def write_json(path: Path, value: object) -> None:
    """Replace the file atomically: a reader sees the old or the new text."""
    private_dir(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, object] | None:
    """The file's JSON object; None when it is missing, unreadable or not an object."""
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def append_json_line(path: Path, value: object) -> None:
    """One line, appended in a single write, so concurrent writers' lines do not interleave."""
    private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, PRIVATE_FILE)
    try:
        os.write(fd, (json.dumps(value) + "\n").encode("utf-8"))
    finally:
        os.close(fd)


def safe_name(value: object) -> str | None:
    return value if isinstance(value, str) and SAFE_NAME_RE.fullmatch(value) else None


def session_dir(root: Path, session_id: str) -> Path:
    return root / STATE_DIR / SESSIONS_DIR / session_id
