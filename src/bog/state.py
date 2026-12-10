"""bog's own files beside the store: state under `state/`, logs under `log/`,
directories 0700 and files 0600; and the extractor's span state.

A line is appended to a JSON log holding a shared lock on the log
directory's append lock, which a trim holds exclusively while it replaces
the file, so no line appended during a trim is lost.

A span is a session's entries after the last one extracted. It is due for
extraction when the session compacted during it, when its condensed text
reaches a size, when its first entry reaches an age, or when the session
has been quiet for a while. One worker at a time extracts a session: it
holds the session's claim, a non-blocking flock that a killed worker does
not leave behind. The span state, under the session's directory, holds the
watermark (the last entry extracted), the attempts that failed since, and
the timeouts on the span's current end.

The extracted layer's generation is stamped on every extracted memory. A
rebuild marks itself in progress with the raised generation, its start
time and the older sessions it was given, then records the raised generation; the mark stays until the
rebuild finishes, and while it stays every history run continues the
rebuild at the marked generation. A readable mark's generation counts as
the generation, so a crash between the two writes leaves a rebuild at the
raised generation, and finishing records it before removing the mark.
Starting a rebuild holds the rebuild lock exclusively, and a span that
checks for a rebuild and then writes holds it shared, so no span written
under an earlier generation lands after the mark.

This module stays light, standard library only and nothing that imports
PyYAML or SQLite, because hooks run it on every tool batch.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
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
# Under a session's directory. The claim has a file of its own: the span
# state is replaced on every write, and a flock held on the old file would
# not stop a worker that opened the new one.
SPAN_FILE = "extract.json"
CLAIM_FILE = "extract.lock"
# Under state/: the extracted layer's generation, which a rebuild raises.
GENERATION_FILE = "extract-generation.json"
FIRST_GENERATION = 1
# Under state/: present while a rebuild of the extracted layer is in progress.
REBUILD_FILE = "extract-rebuild.json"
# Under state/: held exclusively to start a rebuild, shared by a span's last check and its write.
REBUILD_LOCK_FILE = "extract-rebuild.lock"
COMPACTION, SIZE, AGE, QUIET = "compaction", "size", "age", "quiet"
# Beside JSON logs: shared by each append, exclusive while a trim replaces a log.
APPEND_LOCK_FILE = "append.lock"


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


@contextmanager
def append_lock(directory: Path, *, exclusive: bool) -> Generator[None]:
    fd = os.open(private_dir(directory) / APPEND_LOCK_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def append_json_line(path: Path, value: object) -> None:
    """One line, appended in a single write, so concurrent writers' lines do
    not interleave. The file is opened under the append lock, so a line
    waiting on a trim lands in the file the trim leaves."""
    with append_lock(path.parent, exclusive=False):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, PRIVATE_FILE)
        try:
            os.write(fd, (json.dumps(value) + "\n").encode("utf-8"))
        finally:
            os.close(fd)


def safe_name(value: object) -> str | None:
    return value if isinstance(value, str) and SAFE_NAME_RE.fullmatch(value) else None


def session_dir(root: Path, session_id: str) -> Path:
    return root / STATE_DIR / SESSIONS_DIR / session_id


def span_due(
    *,
    compacted: bool,
    chars: int,
    first: datetime,
    last: datetime,
    now: datetime,
    quiet: timedelta,
    max_chars: int,
    max_age: timedelta,
) -> str | None:
    """Why the span is due for extraction, or None while it is not."""
    if compacted:
        return COMPACTION
    if chars >= max_chars:
        return SIZE
    if now - first >= max_age:
        return AGE
    if now - last >= quiet:
        return QUIET
    return None


@dataclass
class SpanState:
    through: str | None = None  # the last entry extracted
    attempts: int = 0  # failed since the watermark last moved
    failed_through: str | None = None  # the span's last entry when it last failed
    parked: bool = False
    error: str | None = None
    timeouts: int = 0  # model calls that timed out on the span ending at failed_through
    parked_at: str | None = None  # the transcript's last entry when the session was parked


def load_span(root: Path, session_id: str) -> SpanState:
    """The session's span state; a missing or unusable file is no state, so
    the session is read from its start and the memories already written
    from it keep a rerun from writing them again."""
    data = read_json(session_dir(root, session_id) / SPAN_FILE)
    if data is None:
        return SpanState()
    through, failed, error, parked_at = (data.get(k) for k in ("through", "failed_through", "error", "parked_at"))
    attempts, parked, timeouts = data.get("attempts", 0), data.get("parked", False), data.get("timeouts", 0)
    if not all(isinstance(v, str | None) for v in (through, failed, error, parked_at)):
        return SpanState()
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (attempts, timeouts)):
        return SpanState()
    if not isinstance(parked, bool):
        return SpanState()
    return SpanState(
        cast(str | None, through),
        cast(int, attempts),
        cast(str | None, failed),
        parked,
        cast(str | None, error),
        cast(int, timeouts),
        cast(str | None, parked_at),
    )


def save_span(root: Path, session_id: str, span: SpanState) -> None:
    write_json(session_dir(root, session_id) / SPAN_FILE, asdict(span))


@contextmanager
def claim(root: Path, session_id: str) -> Generator[bool]:
    """Whether this worker holds the session's claim: False while another does."""
    directory = private_dir(session_dir(root, session_id))
    fd = os.open(directory / CLAIM_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


def _recorded(path: Path) -> int | None:
    value = (read_json(path) or {}).get("generation")
    if isinstance(value, int) and not isinstance(value, bool) and value >= FIRST_GENERATION:
        return value
    return None


def generation(root: Path) -> int:
    """The recorded generation, or the rebuild's marked one when that is higher."""
    recorded = _recorded(root / STATE_DIR / GENERATION_FILE) or FIRST_GENERATION
    return max(recorded, _recorded(root / STATE_DIR / REBUILD_FILE) or FIRST_GENERATION)


@dataclass(frozen=True)
class Rebuild:
    generation: int
    started: datetime | None  # None when the mark cannot be read
    older: tuple[str, ...] = ()  # the older sessions given at the start, which a resume needs


@contextmanager
def rebuild_lock(root: Path, *, exclusive: bool) -> Generator[None]:
    directory = private_dir(root / STATE_DIR)
    fd = os.open(directory / REBUILD_LOCK_FILE, os.O_RDWR | os.O_CREAT, PRIVATE_FILE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def rebuilding(root: Path) -> Rebuild | None:
    """The rebuild in progress: an unreadable mark is still one, at the recorded generation."""
    path = root / STATE_DIR / REBUILD_FILE
    if not path.exists():
        return None
    mark = read_json(path) or {}
    started, older = mark.get("started"), mark.get("older")
    try:
        at = datetime.fromisoformat(started) if isinstance(started, str) else None
    except ValueError:
        at = None
    ids = cast(list[object], older) if isinstance(older, list) else []
    return Rebuild(generation(root), at, tuple(i for i in ids if isinstance(i, str)))


def start_rebuild(root: Path, now: datetime, older: tuple[str, ...] = ()) -> Rebuild:
    with rebuild_lock(root, exclusive=True):
        raised = generation(root) + 1
        mark = {"generation": raised, "started": now.isoformat(), "older": list(older)}
        write_json(root / STATE_DIR / REBUILD_FILE, mark)
        write_json(root / STATE_DIR / GENERATION_FILE, {"generation": raised})
    return Rebuild(raised, now, older)


def finish_rebuild(root: Path) -> None:
    path = root / STATE_DIR / REBUILD_FILE
    if path.exists():
        write_json(root / STATE_DIR / GENERATION_FILE, {"generation": generation(root)})
    path.unlink(missing_ok=True)
