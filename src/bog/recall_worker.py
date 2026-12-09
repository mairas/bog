"""The background recall worker, started detached by UserPromptSubmit (and
by PostToolBatch for a mid-turn re-query): `python -m bog.recall_worker`.

It runs the recall pipeline, model calls included, for the turn's prompt and
the last few turns of the session's transcript, skips what the session's
ledger holds, and writes what it found to the session's inbox, tagged with
the turn's prompt id. A worker that a newer prompt cancelled, or whose
prompt is no longer the session's latest, writes nothing. Cancellation's
SIGTERM becomes an exit that runs its cleanup, so a model call's temp
directory, which holds the prompt and recent turns, does not outlive it.

With `--agent`, it runs once for a subagent's run instead, from the run's
own directory: the task message alone is the request, removed once read,
and the held set is the run's own ledger, without the parent session's own
memories, which the run's context never saw. Its failures are its own unit,
so a subagent's success never ends a failure of the parent's recall.

A call that stops the run (quota, auth, unavailable, timeout) records a
failure and pauses every worker; it leaves no inbox item, and the turn goes
on without it. A run with no failed call ends an outstanding recall failure
of its unit.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

from bog import claude, config, failures, inbox, ledger, recall, render, spawn
from bog.hooks import PRIVATE_UMASK, REQUEST_FILE, agent_dir, context_for, never_store
from bog.state import read_json, safe_name, session_dir
from bog.store.store import Store
from bog.transcripts import Entry, condense_turns, read_entries

JOB, UNIT, SUBAGENT_UNIT = "recall", "turn", "subagent"
# Between a long task's first and last halves.
ELISION = "\n[...]\n"
USER_HEADING = "## User\n"
# A process killed by a signal exits with this plus the signal's number.
SIGNAL_EXIT_BASE = 128


def recent(entries: list[Entry], prompt: str, requery: bool) -> list[str]:
    """The condensed turns before the prompt; on a re-query the current turn
    so far too, since what the turn has done since is why it runs again."""
    turns = condense_turns(entries)
    if turns and turns[-1].startswith(USER_HEADING + prompt) and not requery:
        turns.pop()
    return turns


def recent_turns(transcript: Path | None, prompt: str, requery: bool) -> list[str]:
    if transcript is None or not transcript.exists():
        return []
    return recent(read_entries(transcript), prompt, requery)


def head_and_tail(text: str, limit: int = recall.PROMPT_CHARS) -> str:
    """The text within the limit, its first and last halves kept: a brief's
    specific ending survives the preamble it shares with its siblings."""
    if len(text) <= limit:
        return text
    half = (limit - len(ELISION)) // 2
    return text[:half] + ELISION + text[-half:]


def _transcript(path: object) -> Path | None:
    return Path(path) if isinstance(path, str) and path else None


def run(root: Path, session: str, prompt_id: str, requery: bool, now: datetime) -> None:
    directory = session_dir(root, session)
    request = read_json(directory / REQUEST_FILE) or {}
    prompt, cwd = request.get("prompt"), request.get("cwd")
    if request.get("prompt_id") != prompt_id or not isinstance(prompt, str) or not isinstance(cwd, str):
        return
    if failures.paused_until(root, now) is not None:
        return
    transcript = _transcript(request.get("transcript_path"))
    book = ledger.load(directory)
    book.scan(transcript)
    started = datetime.fromisoformat(book.context_started) if book.context_started else None
    held = recall.Held(book.held(), session, started)
    request_ = recall.Request(prompt, recent_turns(transcript, prompt, requery))
    _find(root, directory, cwd, request_, held, prompt_id, UNIT, now)


def run_agent(root: Path, session: str, agent: str, now: datetime) -> None:
    directory = agent_dir(root, session, agent)
    request = read_json(directory / REQUEST_FILE) or {}
    (directory / REQUEST_FILE).unlink(missing_ok=True)
    task, cwd = request.get("prompt"), request.get("cwd")
    if request.get("agent_id") != agent or not isinstance(task, str) or not isinstance(cwd, str):
        return
    if failures.paused_until(root, now) is not None:
        return
    book = ledger.load(directory)
    book.scan(_transcript(request.get("transcript_path")))
    request_ = recall.Request(head_and_tail(task))
    _find(root, directory, cwd, request_, recall.Held(book.held()), agent, SUBAGENT_UNIT, now)


def _find(
    root: Path,
    directory: Path,
    cwd: str,
    request: recall.Request,
    held: recall.Held,
    tag: str,
    unit: str,
    now: datetime,
) -> None:
    """Recall for the request, its failures recorded under the unit, and what
    it found put in the directory's inbox under the tag, unless cancelled."""
    settings = config.load(root / config.CONFIG_FILE)
    context = context_for(directory, cwd, settings, deadline=None)
    with Store(root, settings.never_store) as store:
        try:
            found = recall.recall(store, request, context, settings.recall, settings.models.recall, held)
        except claude.Abort as e:
            failures.record(root, JOB, unit, f"{e.status}: {e.detail}", now, settings.never_store)
            failures.pause(root, now, e.detail)
            return
    if found.failures:
        failures.record(root, JOB, unit, "; ".join(found.failures), now, settings.never_store)
    else:
        failures.succeed(root, JOB, unit)
    if found.memories and spawn.registered(directory, os.getpid()):
        lines = tuple((m.id, render.line(m, now)) for m in found.memories)
        inbox.put(directory, inbox.Item(tag, time.time(), lines))


def main(argv: Sequence[str] | None = None) -> int:
    os.umask(PRIVATE_UMASK)
    p = argparse.ArgumentParser(prog="bog.recall_worker")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--prompt-id")
    p.add_argument("--agent")
    p.add_argument("--requery", action="store_true")
    args = p.parse_args(argv)
    root: Path = args.root
    session = safe_name(args.session)
    prompt_id: str | None = args.prompt_id
    agent: str | None = args.agent
    given = [v for v in (prompt_id, agent) if v is not None]
    if session is None or len(given) != 1 or safe_name(given[0]) is None:
        return 1
    directory = agent_dir(root, session, agent) if agent else session_dir(root, session)
    try:
        if agent:
            run_agent(root, session, agent, datetime.now(UTC))
        else:
            run(root, session, given[0], args.requery, datetime.now(UTC))
    except Exception as e:
        detail = f"worker error: {type(e).__name__}: {e}"
        failures.record(root, JOB, SUBAGENT_UNIT if agent else UNIT, detail, datetime.now(UTC), never_store(root))
        return 1
    finally:
        spawn.unregister(directory, os.getpid())
    return 0


def _terminate(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(SIGNAL_EXIT_BASE + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    sys.exit(main())
