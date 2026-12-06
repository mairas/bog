"""Which runs bog serves: the worker marker and Claude Code's entrypoints.

Kept apart from the modules that use them so that a hook can tell it has
nothing to do before importing anything else.
"""

from __future__ import annotations

import os

WORKER_ENV = "BOG_WORKER"
ENTRYPOINT_ENV = "CLAUDE_CODE_ENTRYPOINT"
# A session a person ran, as a transcript source; sdk-* and every other
# entrypoint, or none, is not one.
INTERACTIVE_ENTRYPOINTS = ("cli", "claude-desktop")
# Programs built on the Agent SDK, which no person watches.
SDK_ENTRYPOINT_PREFIX = "sdk-"


def inert_hook() -> bool:
    """A hook in a worker's own model call, or in an SDK run, does nothing.
    Every other entrypoint, or none, gets injection: injecting into a run
    no person watches is harmless, while an interactive client missing from
    a list, such as an IDE extension, would lose its recall."""
    if os.environ.get(WORKER_ENV) == "1":
        return True
    return os.environ.get(ENTRYPOINT_ENV, "").startswith(SDK_ENTRYPOINT_PREFIX)
