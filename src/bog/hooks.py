"""`bog hook <event>`: Claude Code's SessionStart, UserPromptSubmit,
PostToolBatch, Stop, PreCompact and SessionEnd hooks.

- SessionStart injects what the session starts with, except in a fork
  whose transcript is not written yet, sets the ledger up (new at startup,
  rebuilt from the transcript on resume and fork, reset on compact and
  clear), checks the plugin's version against bog's, and shows outstanding
  failures once per session.
- UserPromptSubmit delivers what earlier turns' recall left undelivered, and
  in sync mode recalls for the prompt itself, model-free; in worker mode it
  cancels the session's older workers and starts one for this prompt.
- PostToolBatch, in the main agent, delivers what this turn's worker has
  found, and starts a mid-turn re-query every N batches unless re-query is off. In a
  subagent whose type is on `recall.subagents`, in worker mode, the first
  batch starts one worker on the subagent's task and later batches deliver
  what it found, from the subagent's own state; any other subagent's batch
  does nothing.
- SessionStart and Stop start the summary sweep, detached, when the one
  stamp they share says it is due: at most once per `sweep.every_minutes`.
- Live capture, when `extract.live` is on: Stop and the main agent's
  PostToolBatch start a detached `bog extract --live --due` for the session
  once its transcript has grown by `extract.span_chars` since the last one
  started, or the growth first seen since then is `extract.span_minutes`
  old; PreCompact and SessionEnd start one whatever the growth, for every
  span left. None starts while the session's claim is held, during a
  rebuild of the extracted layer, while background work is paused, or under
  an entrypoint no person runs. The prompt hook keeps the switch and the
  span rules in the turn, so neither Stop nor a batch reads the config.

Every delivery skips what the ledger holds and keeps to the cap per
injection and the turn's budget. A hook never fails a session: an error
becomes a recorded failure and the hook exits 0 with no output. Every hook
exits at once in a worker (BOG_WORKER=1) or under an SDK entrypoint
(sdk-*). Imports are deferred to the paths that need them, so a tool
batch with nothing to deliver or extract, or a Stop with no sweep or
extraction due, costs little more than starting Python.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

from bog import inbox, injection_log, ledger
from bog.entrypoints import ENTRYPOINT_ENV, INTERACTIVE_ENTRYPOINTS, inert_hook
from bog.state import (
    FAILURES_FILE,
    LOG_DIR,
    STATE_DIR,
    claim,
    private_dir,
    read_json,
    rebuilding,
    safe_name,
    session_dir,
    write_json,
)

if TYPE_CHECKING:
    import re

    from bog.config import Config, Extract, Recall
    from bog.context import Context

SESSION_START, USER_PROMPT_SUBMIT, POST_TOOL_BATCH = "SessionStart", "UserPromptSubmit", "PostToolBatch"
STOP, PRE_COMPACT, SESSION_END = "Stop", "PreCompact", "SessionEnd"
EVENTS = (SESSION_START, USER_PROMPT_SUBMIT, POST_TOOL_BATCH, STOP, PRE_COMPACT, SESSION_END)
PRIVATE_UMASK = 0o077
TURN_FILE = "turn.json"
REQUEST_FILE = "request.json"
# Under a session's directory: one directory per subagent run with recall,
# holding its own turn, request, inbox, workers and ledger.
AGENTS_DIR = "agents"
SCOPES_FILE = "scopes.json"
NOTICE_FILE = "notice"
WORKER_LOG = "worker.log"
SWEEP_WORKER_LOG = "sweep.log"
EXTRACT_WORKER_LOG = "extract.log"
# Under a session's directory: the transcript's size when the last extractor
# started, and when growth past it was first seen.
CAPTURE_FILE = "capture.json"
# The hook failure unit of live capture that Stop or a batch could not run; a later run ends it.
CAPTURE = "capture"
# Under state/: the earliest time, in epoch seconds, the next sweep may start.
SWEEP_STAMP = "sweep-next.json"
# The hook failure unit of a sweep that SessionStart could not start; a later start ends it.
SWEEP_START = "sweep-start"
S_PER_MINUTE = 60
PLUGIN_MANIFEST = Path(".claude-plugin") / "plugin.json"
# Within a hook's latency budget: context detection runs git, which can hang,
# and scans directories, which can stall on a mount; past this the session
# gets no scope rather than a late answer.
DETECT_DEADLINE_S = 1.0
# The sync search's budget before the prompt goes to the model, after
# detection's own deadline, so a hung detection still leaves the search its time.
SYNC_RECALL_BUDGET_S = 1.0
MS_PER_S = 1000

T = TypeVar("T")
Payload = dict[str, object]


@dataclass
class Turn:
    """The current turn, as UserPromptSubmit set it up: the recall and
    capture settings are kept here so that PostToolBatch and Stop need not
    read the config."""

    prompt_id: str
    submitted: float  # epoch seconds
    cap: int
    budget_chars: int
    requery_every: int | None
    requery_max: int
    batches: int = 0
    requeries: int = 0
    used_chars: int = 0
    live: bool = False
    span_chars: int = 0
    span_minutes: int = 0
    # The agent types whose runs get recall; empty unless in worker mode.
    subagents: tuple[str, ...] = ()


def _turn(directory: Path) -> Turn | None:
    data = read_json(directory / TURN_FILE) or {}
    prompt_id, submitted, every = data.get("prompt_id"), data.get("submitted"), data.get("requery_every")
    counts = [data.get(k) for k in ("cap", "budget_chars", "requery_max", "batches", "requeries", "used_chars")]
    ints = [c for c in counts if isinstance(c, int)]
    if not isinstance(prompt_id, str) or not isinstance(submitted, (int, float)) or len(ints) != len(counts):
        return None
    if every is not None and not isinstance(every, int):
        return None
    cap, budget, most, batches, requeries, used = ints
    turn = Turn(prompt_id, float(submitted), cap, budget, every, most, batches, requeries, used)
    live, chars, minutes = data.get("live"), data.get("span_chars"), data.get("span_minutes")
    # A turn file without them, or with them unusable, captures nothing.
    if live is True and isinstance(chars, int) and isinstance(minutes, int) and chars > 0 and minutes > 0:
        turn.live, turn.span_chars, turn.span_minutes = True, chars, minutes
    listed = data.get("subagents")
    if isinstance(listed, list):
        turn.subagents = tuple(t for t in cast(list[object], listed) if isinstance(t, str))
    return turn


def _save_turn(directory: Path, turn: Turn) -> None:
    write_json(directory / TURN_FILE, asdict(turn))


def _text(payload: Payload, key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def _ms(started: float) -> int:
    return round((time.monotonic() - started) * MS_PER_S)


def _within(work: Callable[[], T], seconds: float) -> tuple[bool, T | None]:
    """Run work in a thread for at most `seconds`: whether it finished, and its
    result. A late thread is left behind as a daemon, so it cannot hold the
    hook open."""
    import threading

    box: list[T] = []
    errors: list[BaseException] = []

    def target() -> None:
        try:
            box.append(work())
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return False, None
    if errors:
        raise errors[0]
    return True, box[0]


def context_for(directory: Path, cwd: str, settings: Config, deadline: float | None) -> Context:
    """The session's context for its directory, detected once per session and
    directory; past the deadline, no scope, and nothing cached."""
    from bog.context import Context, detect

    cached = read_json(directory / SCOPES_FILE) or {}
    scopes = cached.get("scopes")
    if cached.get("cwd") == cwd and isinstance(scopes, list):
        return Context(tuple(s for s in cast(list[object], scopes) if isinstance(s, str)))
    if deadline is None:
        found: Context | None = detect(cwd, settings)
    else:
        _, found = _within(lambda: detect(cwd, settings), deadline)
    if found is None:
        return Context(())
    write_json(directory / SCOPES_FILE, {"cwd": cwd, "scopes": list(found.scopes)})
    return found


def _transcript(payload: Payload) -> Path | None:
    path = _text(payload, "transcript_path")
    return Path(path) if path else None


def _output(event: str, context: str | None, message: str | None = None) -> dict[str, object] | None:
    out: dict[str, object] = {}
    if context:
        out["hookSpecificOutput"] = {"hookEventName": event, "additionalContext": context}
    if message:
        out["systemMessage"] = message
    return out or None


def _deliver(
    root: Path,
    directory: Path,
    payload: Payload,
    event: str,
    turn: Turn,
    candidates: Sequence[tuple[int, str]],
    started: float,
    batch: int | None = None,
    *,
    transcript: Path | None,
    log_nothing: bool = True,
) -> str | None:
    """The block of candidates the ledger does not hold, within the cap and
    what is left of the turn's budget, recorded in the ledger, the turn and
    the injection log; a block that showed nothing is logged only when
    `log_nothing` is set."""
    from bog import render

    book = ledger.load(directory)
    book.scan(transcript)
    held = book.held()
    block = render.Block((None,), max(0, turn.budget_chars - turn.used_chars))
    shown: list[int] = []
    for memory_id, line in candidates:
        if len(shown) == turn.cap:
            break
        if memory_id not in held and memory_id not in shown and block.add(None, line):
            shown.append(memory_id)
    text = block.text() if shown else ""
    if shown:
        book.deliver(shown, ledger.size(transcript))
        turn.used_chars += len(text)
        _save_turn(directory, turn)
    ledger.save(directory, book)
    if shown or log_nothing:
        _log(root, payload, event, turn, shown, started, batch)
    return text or None


def _log(
    root: Path,
    payload: Payload,
    event: str,
    turn: Turn,
    shown: Sequence[int],
    started: float,
    batch: int | None = None,
) -> None:
    """An injection-log line for a recall hook's run; one that showed nothing
    has no ids, so a run that delivered nothing differs from one that never ran.
    A subagent's line names the agent and has no time since the parent's prompt."""
    agent = _text(payload, "agent_id")
    since = None if agent else round((time.time() - turn.submitted) * MS_PER_S)
    session = cast(str, payload["session_id"])
    injection_log.append(
        root,
        datetime.now(UTC),
        session,
        turn.prompt_id,
        event,
        shown,
        _ms(started),
        since,
        batch,
        agent=agent,
        agent_type=_text(payload, "agent_type"),
    )


def _load_settings(root: Path) -> Config:
    from bog import config

    return config.load(root / config.CONFIG_FILE)


def never_store(root: Path) -> tuple[re.Pattern[str], ...]:
    """The config's never-store patterns, for recording an error; none when
    the config cannot be read, since the error may be the config's own."""
    from bog.config import ConfigError

    try:
        return _load_settings(root).never_store
    except ConfigError:
        return ()


def _new_turn(prompt_id: str, recall: Recall, rules: Extract) -> Turn:
    from bog.transcripts import CHARS_PER_TOKEN

    return Turn(
        prompt_id=prompt_id,
        submitted=time.time(),
        cap=recall.cap,
        budget_chars=int(recall.budget_tokens * CHARS_PER_TOKEN),
        requery_every=recall.requery_every,
        requery_max=recall.requery_max,
        live=rules.live,
        span_chars=rules.span_chars,
        span_minutes=rules.span_minutes,
        # Sync mode recalls inline, which a subagent's tool round would wait on.
        subagents=recall.subagents if recall.mode == "worker" else (),
    )


def _start_worker(root: Path, directory: Path, session: str, prompt_id: str, requery: bool) -> None:
    argv = ["--prompt-id", prompt_id, *(["--requery"] if requery else [])]
    _spawn_worker(root, directory, session, argv, prompt_id)


def _spawn_worker(root: Path, directory: Path, session: str, args: Sequence[str], tag: str) -> None:
    from bog import spawn

    argv = [sys.executable, "-m", "bog.recall_worker", "--root", str(root), "--session", session, *args]
    spawn.start(directory, argv, root / STATE_DIR, root / LOG_DIR / WORKER_LOG, tag)


def agent_dir(root: Path, session: str, agent_id: str) -> Path:
    return session_dir(root, session) / AGENTS_DIR / agent_id


def _paused(root: Path) -> bool:
    from bog import failures

    return failures.paused_until(root, datetime.now(UTC)) is not None


# --- the sweep ----------------------------------------------------------------


def start_sweep(root: Path, transcripts: Path) -> None:
    from bog import spawn

    argv = [sys.executable, "-m", "bog.sweep", "--root", str(root), "--transcripts", str(transcripts)]
    spawn.detach(argv, private_dir(root / STATE_DIR), root / LOG_DIR / SWEEP_WORKER_LOG)


def sweep_if_due(root: Path, payload: Payload, settings: Config | None) -> None:
    """Start the sweep when the stamp says one is due, and push the stamp on
    by the configured interval. The transcripts are
    those beside the session's own, so a sweep reads the root this Claude
    Code writes to."""
    stamp = root / STATE_DIR / SWEEP_STAMP
    due = (read_json(stamp) or {}).get("next")
    now = time.time()
    if isinstance(due, (int, float)) and now < due:
        return
    transcript = _transcript(payload)
    if transcript is None:
        return
    every = (settings or _load_settings(root)).sweep.every_minutes
    # Before the start: a sweep that fails to start is tried again after the interval, not on every Stop.
    write_json(stamp, {"next": now + every * S_PER_MINUTE})
    start_sweep(root, transcript.parent.parent)
    if (root / STATE_DIR / FAILURES_FILE).exists():
        from bog import failures

        failures.succeed(root, "hook", SWEEP_START)


# --- live capture -------------------------------------------------------------


def _claimed(root: Path, session: str) -> bool:
    with claim(root, session) as held:
        return not held


def start_extractor(root: Path, session: str, transcript: Path, size: int, *, complete: bool, due: bool) -> bool:
    """Start a detached extractor for the session unless one holds its claim,
    a rebuild is in progress, background work is paused or no person runs
    the session; whether one started. The transcript's size is recorded first,
    so one that fails to start is tried again after the next span's growth."""
    entrypoint = os.environ.get(ENTRYPOINT_ENV)
    if entrypoint and entrypoint not in INTERACTIVE_ENTRYPOINTS:
        return False
    if rebuilding(root) is not None or _paused(root) or _claimed(root, session):
        return False
    from bog import spawn

    write_json(session_dir(root, session) / CAPTURE_FILE, {"size": size, "since": None})
    argv = [sys.executable, "-m", "bog.cli", "--root", str(root), "extract", str(transcript), "--live"]
    argv += [*(["--complete"] if complete else []), *(["--due"] if due else [])]
    spawn.detach(argv, private_dir(root / STATE_DIR), root / LOG_DIR / EXTRACT_WORKER_LOG)
    return True


def _size(transcript: Path | None) -> int | None:
    try:
        return transcript.stat().st_size if transcript is not None else None
    except OSError:
        return None


def capture_if_due(root: Path, payload: Payload, turn: Turn, *, complete: bool) -> bool:
    """Start an extractor when the transcript has grown by a span's characters
    since the last one started, or the growth first seen since is a span's age;
    whether one started."""
    session = cast(str, payload["session_id"])
    transcript = _transcript(payload)
    size = _size(transcript)
    if not turn.live or transcript is None or size is None:
        return False
    path = session_dir(root, session) / CAPTURE_FILE
    record = read_json(path) or {}
    base, since = record.get("size"), record.get("since")
    base = base if isinstance(base, int) else 0
    if size <= base:
        return False
    now = time.time()
    if not isinstance(since, (int, float)):
        since = now
        write_json(path, {"size": base, "since": since})
    if size - base < turn.span_chars and now - since < turn.span_minutes * S_PER_MINUTE:
        return False
    return start_extractor(root, session, transcript, size, complete=complete, due=True)


def _capture(root: Path, payload: Payload, turn: Turn, *, complete: bool) -> None:
    """Live capture for Stop and a batch: an error is recorded, never lost
    with the hook's other work. The next capture that starts an extractor
    ends it, so one that starts none leaves the failures alone; with live
    capture switched off, the next prompt ends it."""
    try:
        started = capture_if_due(root, payload, turn, complete=complete)
    except Exception as e:
        _record_error(root, CAPTURE, e)
        return
    if started and (root / STATE_DIR / FAILURES_FILE).exists():
        from bog import failures

        failures.succeed(root, "hook", CAPTURE)


def _end_capture_failure(root: Path) -> None:
    """With live capture switched off, no capture will end its failure: the prompt hook does."""
    if not (root / STATE_DIR / FAILURES_FILE).exists():
        return
    from bog import failures

    failures.succeed(root, "hook", CAPTURE)


def capture_span_end(root: Path, payload: Payload, *, complete: bool) -> None:
    """PreCompact and SessionEnd: an extractor for every span left, whatever the growth."""
    transcript = _transcript(payload)
    size = _size(transcript)
    if transcript is None or size is None or not _load_settings(root).extract.live:
        return
    start_extractor(root, cast(str, payload["session_id"]), transcript, size, complete=complete, due=False)


# --- SessionStart -------------------------------------------------------------


def _plugin_version(plugin_root: Path) -> str | None:
    version = (read_json(plugin_root / PLUGIN_MANIFEST) or {}).get("version")
    return version if isinstance(version, str) else None


def _check_version(root: Path, plugin_root: Path, now: datetime) -> None:
    from importlib.metadata import version

    from bog import failures

    plugin, cli = _plugin_version(plugin_root), version("bog")
    if plugin == cli:
        failures.succeed(root, "version", "plugin")
    else:
        failures.record(root, "version", "plugin", f"the plugin is version {plugin}, the bog CLI {cli}", now)


def session_start(root: Path, payload: Payload, plugin_root: Path | None) -> dict[str, object] | None:
    from bog import failures
    from bog.session_start import session_start as starting
    from bog.store.store import Store

    started = time.monotonic()
    now = datetime.now(UTC)
    session = cast(str, payload["session_id"])
    directory = session_dir(root, session)
    transcript = _transcript(payload)
    source = _text(payload, "source") or "startup"
    book = ledger.Ledger(context_started=now.isoformat()) if source == "startup" else ledger.load(directory)
    if source in ("resume", "fork"):
        book.rebuild(transcript)
    elif source == "compact":
        if not book.scan(transcript):
            book.reset(ledger.size(transcript))
        book.context_started = now.isoformat()
    elif source == "clear":
        book.reset(ledger.size(transcript))
        book.context_started = now.isoformat()
    else:
        book.scan(transcript)
    ledger.save(directory, book)

    settings = _load_settings(root)
    cwd = _text(payload, "cwd") or os.getcwd()
    context = context_for(directory, cwd, settings, DETECT_DEADLINE_S)
    # A fork's context holds its parent's block. Its transcript, which the
    # ledger rebuilds from, is written only at its first message.
    unwritten_fork = source == "fork" and (transcript is None or not transcript.exists())
    text = ""
    if not unwritten_fork:
        with Store(root, settings.never_store) as store:
            text = starting(store, context, now, held=book.held())
    ids = [int(m) for m in ledger.ID_RE.findall(text.encode())]
    if ids:
        book.deliver(ids, ledger.size(transcript))
        ledger.save(directory, book)
    injection_log.append(root, now, session, _text(payload, "prompt_id"), SESSION_START, ids, _ms(started))

    if plugin_root is not None:
        # The ledger already records the delivery, so a failed write must not cost the output.
        with contextlib.suppress(OSError):
            _check_version(root, plugin_root, now)
    message = None
    found = failures.outstanding(root)
    if found and not (directory / NOTICE_FILE).exists():
        message = failures.notice(found)
        (directory / NOTICE_FILE).touch(mode=0o600)
    # Like the version check: the ledger already records the delivery.
    try:
        sweep_if_due(root, payload, settings)
    except Exception as e:
        _record_error(root, SWEEP_START, e)
    return _output(SESSION_START, text or None, message)


# --- UserPromptSubmit ---------------------------------------------------------


def _sync_recall(root: Path, directory: Path, payload: Payload, settings: Config, prompt: str) -> list[tuple[int, str]]:
    from bog import failures, recall, render
    from bog.store.store import Store

    book = ledger.load(directory)
    book.scan(_transcript(payload))
    started = book.context_started
    held = recall.Held(book.held(), cast(str, payload["session_id"]), _time(started))
    context = context_for(directory, _text(payload, "cwd") or os.getcwd(), settings, DETECT_DEADLINE_S)

    def run() -> list[tuple[int, str]]:
        now = datetime.now(UTC)
        with Store(root, settings.never_store) as store:
            return [(m.id, render.line(m, now)) for m in recall.search(store, prompt, context, settings.recall, held)]

    finished, found = _within(run, SYNC_RECALL_BUDGET_S)
    if not finished:
        detail = f"sync recall took longer than {SYNC_RECALL_BUDGET_S} s"
        failures.record(root, "recall", "turn", detail, datetime.now(UTC), settings.never_store)
        return []
    failures.succeed(root, "recall", "turn")
    return found or []


def _time(text: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


def user_prompt_submit(root: Path, payload: Payload) -> dict[str, object] | None:
    from bog import spawn

    started = time.monotonic()
    session = cast(str, payload["session_id"])
    prompt_id = safe_name(payload.get("prompt_id"))
    prompt = _text(payload, "prompt") or ""
    if prompt_id is None:
        return None
    directory = session_dir(root, session)
    settings = _load_settings(root)
    turn = _new_turn(prompt_id, settings.recall, settings.extract)
    _save_turn(directory, turn)
    if not turn.live:
        _end_capture_failure(root)
    spawn.cancel(directory, keep=prompt_id)

    candidates: list[tuple[int, str]] = []
    if settings.recall.mode == "sync":
        candidates += _sync_recall(root, directory, payload, settings, prompt)
    elif prompt.strip() and not _paused(root):
        write_json(
            directory / REQUEST_FILE,
            {"prompt_id": prompt_id, "prompt": prompt, "cwd": _text(payload, "cwd") or os.getcwd(),
             "transcript_path": _text(payload, "transcript_path")},
        )  # fmt: skip
        _start_worker(root, directory, session, prompt_id, requery=False)
    # What earlier turns' workers found after their turn ended.
    for path in inbox.ready(directory):
        if inbox.prompt_of(path) != prompt_id:
            item = inbox.claim(path)
            if item is not None:
                candidates += item.memories
    if not candidates:
        _log(root, payload, USER_PROMPT_SUBMIT, turn, (), started)
        return None
    text = _deliver(
        root, directory, payload, USER_PROMPT_SUBMIT, turn, candidates, started, transcript=_transcript(payload)
    )
    return _output(USER_PROMPT_SUBMIT, text)


# --- PostToolBatch ------------------------------------------------------------


def post_tool_batch(root: Path, payload: Payload) -> dict[str, object] | None:
    started = time.monotonic()
    if payload.get("agent_id") is not None:
        return _subagent_batch(root, payload, started)
    prompt_id = safe_name(payload.get("prompt_id"))
    if prompt_id is None:
        return None
    session = cast(str, payload["session_id"])
    directory = session_dir(root, session)
    turn = _turn(directory)
    if turn is not None:
        _capture(root, payload, turn, complete=False)
    if turn is None or turn.prompt_id != prompt_id:
        return None
    if turn.requery_every is not None:
        turn.batches += 1
        due = turn.batches % turn.requery_every == 0 and turn.requeries < turn.requery_max
        if due and (directory / REQUEST_FILE).exists() and not _paused(root):
            turn.requeries += 1
            _start_worker(root, directory, session, prompt_id, requery=True)
        _save_turn(directory, turn)
    mine = [p for p in inbox.ready(directory) if inbox.prompt_of(p) == prompt_id]
    if not mine:
        return None
    candidates: list[tuple[int, str]] = []
    for path in mine:
        item = inbox.claim(path)
        if item is not None:
            candidates += item.memories
    if not candidates:
        return None
    batch = turn.batches if turn.requery_every is not None else None
    text = _deliver(
        root, directory, payload, POST_TOOL_BATCH, turn, candidates, started, batch, transcript=_transcript(payload)
    )
    return _output(POST_TOOL_BATCH, text)


def _subagent_batch(root: Path, payload: Payload, started: float) -> dict[str, object] | None:
    """A subagent's batch: its first on the allowlist starts its one worker,
    and later ones deliver what that worker found. Its turn file is the mark
    that the worker started; until it exists every batch tries again. Live
    capture and the parent's turn are left alone."""
    agent_id = safe_name(payload.get("agent_id"))
    if agent_id is None:
        return None
    session = cast(str, payload["session_id"])
    directory = agent_dir(root, session, agent_id)
    turn = _turn(directory)
    if turn is None:
        _start_subagent(root, payload, session, agent_id)
        return None
    candidates: list[tuple[int, str]] = []
    for path in inbox.ready(directory):
        item = inbox.claim(path)
        if item is not None:
            candidates += item.memories
    if not candidates:
        return None
    transcript = _subagent_transcript(payload, agent_id)
    text = _deliver(
        root, directory, payload, POST_TOOL_BATCH, turn, candidates, started, transcript=transcript, log_nothing=False
    )
    return _output(POST_TOOL_BATCH, text)


def _subagent_transcript(payload: Payload, agent_id: str) -> Path | None:
    from bog.transcripts import subagent_transcript

    parent = _transcript(payload)
    return subagent_transcript(parent, agent_id) if parent is not None else None


def _start_subagent(root: Path, payload: Payload, session: str, agent_id: str) -> None:
    parent = _turn(session_dir(root, session))
    if parent is None or _text(payload, "agent_type") not in parent.subagents or _paused(root):
        return
    from bog.transcripts import task_text

    transcript = _subagent_transcript(payload, agent_id)
    task = task_text(transcript) if transcript is not None else None
    if task is None:
        return
    request = agent_dir(root, session, agent_id) / REQUEST_FILE
    write_json(
        request,
        {"agent_id": agent_id, "prompt": task, "cwd": _text(payload, "cwd") or os.getcwd(),
         "transcript_path": str(transcript)},
    )  # fmt: skip
    try:
        _spawn_worker(root, request.parent, session, ["--agent", agent_id], agent_id)
    except BaseException:
        # The worker deletes the task once read; with no worker, nothing would.
        request.unlink(missing_ok=True)
        raise
    # Last: a run whose worker did not start has no turn, and its next batch tries again.
    turn = Turn(parent.prompt_id, time.time(), parent.cap, parent.budget_chars, requery_every=None, requery_max=0)
    _save_turn(request.parent, turn)


# --- entry --------------------------------------------------------------------


def run(event: str, payload: Payload, root: Path, plugin_root: Path | None = None) -> dict[str, object] | None:
    if safe_name(payload.get("session_id")) is None:
        return None
    if event == SESSION_START:
        return session_start(root, payload, plugin_root)
    if event == USER_PROMPT_SUBMIT:
        return user_prompt_submit(root, payload)
    if event == STOP:
        sweep_if_due(root, payload, None)
        turn = _turn(session_dir(root, cast(str, payload["session_id"])))
        if turn is not None:
            _capture(root, payload, turn, complete=True)
        return None
    if event == PRE_COMPACT:
        # A manual compaction runs between turns; an automatic one can come in the middle of one.
        capture_span_end(root, payload, complete=payload.get("trigger") == "manual")
        return None
    if event == SESSION_END:
        capture_span_end(root, payload, complete=True)
        return None
    return post_tool_batch(root, payload)


def _record_error(root: Path, event: str, error: Exception) -> None:
    # Recording can fail too, on a store it cannot write; the hook still exits cleanly.
    with contextlib.suppress(Exception):
        from bog import failures

        detail = f"{type(error).__name__}: {error}"
        failures.record(root, "hook", event, detail, datetime.now(UTC), never_store(root))


def main(argv: Sequence[str]) -> int:
    """Always 0: a hook never blocks or fails a session."""
    raw = sys.stdin.read()
    if inert_hook() or not argv or argv[0] not in EVENTS:
        return 0
    event = argv[0]
    root = Path.home() / ".bog"
    plugin_root: Path | None = None
    rest = list(argv[1:])
    while len(rest) >= 2 and rest[0] in ("--root", "--plugin-root"):
        if rest[0] == "--root":
            root = Path(rest[1])
        else:
            plugin_root = Path(rest[1])
        rest = rest[2:]
    os.umask(PRIVATE_UMASK)
    try:
        payload: object = json.loads(raw)
        if not isinstance(payload, dict):
            return 0
        out = run(event, cast(Payload, payload), root, plugin_root)
        if (root / STATE_DIR / FAILURES_FILE).exists():
            from bog import failures

            failures.succeed(root, "hook", event)
    except Exception as e:
        _record_error(root, event, e)
        return 0
    if out is not None:
        sys.stdout.write(json.dumps(out))
    return 0
