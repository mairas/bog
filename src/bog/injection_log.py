"""The injection log, `log/injections.jsonl`: one line per block of memories
a hook gave a session, for the harness and for reading live recall's
behaviour back. A session start or prompt that showed nothing, and a batch
whose ready memories the session already held, log a line with no ids, so a
hook that ran and delivered nothing differs from one that never ran; a batch
with nothing ready logs nothing.

Each line holds the time, the session, the turn's prompt id, the position
(the hook event, and for PostToolBatch the turn's batch number), the ids
shown, how long the hook ran and, for recall, how long after the prompt the
memories arrived. A delivery to a subagent also holds `agent`, its agent id,
and `agent_type`, and no time since the prompt, which was the parent's.

The log is a record, not the delivery: a line that cannot be written is
dropped, since the session's ledger already holds what the block showed.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from bog.state import LOG_DIR, append_json_line

INJECTION_LOG = "injections.jsonl"


def append(
    root: Path,
    at: datetime,
    session: str,
    prompt_id: str | None,
    event: str,
    ids: Sequence[int],
    hook_ms: int,
    since_prompt_ms: int | None = None,
    batch: int | None = None,
    *,
    agent: str | None = None,
    agent_type: str | None = None,
) -> None:
    line: dict[str, object] = {
        "at": at.isoformat(),
        "session": session,
        "prompt_id": prompt_id,
        "event": event,
        "batch": batch,
        "ids": list(ids),
        "hook_ms": hook_ms,
        "since_prompt_ms": since_prompt_ms,
    }
    if agent is not None:
        line |= {"agent": agent, "agent_type": agent_type}
    with contextlib.suppress(OSError):
        append_json_line(root / LOG_DIR / INJECTION_LOG, line)
