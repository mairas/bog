"""The background recall worker, started detached by UserPromptSubmit (and
by PostToolBatch for a mid-turn re-query): `python -m bog.recall_worker`.

It runs the recall pipeline, model calls included, for the turn's prompt and
the last few turns of the session's transcript, skips what the session's
ledger holds, and writes what it found to the session's inbox, tagged with
the turn's prompt id. A worker that a newer prompt cancelled, or whose
prompt is no longer the session's latest, writes nothing. Cancellation's
SIGTERM becomes an exit that runs its cleanup, so a model call's temp
directory, which holds the prompt and recent turns, does not outlive it.

A call that stops the run (quota, auth, unavailable, timeout) records a
failure and pauses the workers; it leaves no inbox item, and the turn goes
on without it. A run with no failed call ends an outstanding recall failure.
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
from bog.hooks import PRIVATE_UMASK, REQUEST_FILE, context_for, never_store
from bog.state import read_json, safe_name, session_dir
from bog.store.store import Store
from bog.transcripts import Entry, condense_turns, read_entries

JOB, UNIT = "recall", "turn"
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


def run(root: Path, session: str, prompt_id: str, requery: bool, now: datetime) -> None:
    directory = session_dir(root, session)
    request = read_json(directory / REQUEST_FILE) or {}
    prompt, cwd, path = request.get("prompt"), request.get("cwd"), request.get("transcript_path")
    if request.get("prompt_id") != prompt_id or not isinstance(prompt, str) or not isinstance(cwd, str):
        return
    if failures.paused_until(root, now) is not None:
        return
    settings = config.load(root / config.CONFIG_FILE)
    transcript = Path(path) if isinstance(path, str) and path else None
    book = ledger.load(directory)
    book.scan(transcript)
    started = datetime.fromisoformat(book.context_started) if book.context_started else None
    held = recall.Held(book.held(), session, started)
    context = context_for(directory, cwd, settings, deadline=None)
    request_ = recall.Request(prompt, recent_turns(transcript, prompt, requery))
    with Store(root, settings.never_store) as store:
        try:
            found = recall.recall(store, request_, context, settings.recall, settings.models.recall, held)
        except claude.Abort as e:
            failures.record(root, JOB, UNIT, f"{e.status}: {e.detail}", now, settings.never_store)
            failures.pause(root, now, e.detail)
            return
    if found.failures:
        failures.record(root, JOB, UNIT, "; ".join(found.failures), now, settings.never_store)
    else:
        failures.succeed(root, JOB, UNIT)
    if found.memories and spawn.registered(directory, os.getpid()):
        lines = tuple((m.id, render.line(m, now)) for m in found.memories)
        inbox.put(directory, inbox.Item(prompt_id, time.time(), lines))


def main(argv: Sequence[str] | None = None) -> int:
    os.umask(PRIVATE_UMASK)
    p = argparse.ArgumentParser(prog="bog.recall_worker")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--prompt-id", required=True)
    p.add_argument("--requery", action="store_true")
    args = p.parse_args(argv)
    root: Path = args.root
    session, prompt_id = safe_name(args.session), safe_name(args.prompt_id)
    if session is None or prompt_id is None:
        return 1
    try:
        run(root, session, prompt_id, args.requery, datetime.now(UTC))
    except Exception as e:
        detail = f"worker error: {type(e).__name__}: {e}"
        failures.record(root, JOB, UNIT, detail, datetime.now(UTC), never_store(root))
        return 1
    finally:
        spawn.unregister(session_dir(root, session), os.getpid())
    return 0


def _terminate(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(SIGNAL_EXIT_BASE + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    sys.exit(main())
