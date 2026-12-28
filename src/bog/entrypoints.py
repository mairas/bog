"""Which runs bog serves: the worker marker and Claude Code's entrypoints.

Kept apart from the modules that use them so that a hook can tell it has
nothing to do before importing anything else.
"""

from __future__ import annotations

import os

WORKER_ENV = "BOG_WORKER"
ENTRYPOINT_ENV = "CLAUDE_CODE_ENTRYPOINT"
# Programs built on the Agent SDK, which no person watches.
SDK_ENTRYPOINT_PREFIX = "sdk-"
# Claude Code serving its own tools to another program.
MCP_ENTRYPOINT = "mcp"


def is_interactive(entrypoint: str | None) -> bool:
    """Whether a person ran the session, as a transcript source. The
    unattended entrypoints are the ones named: an unknown one is a client
    such as an IDE, whose sessions would otherwise be left out unnoticed."""
    return bool(entrypoint) and entrypoint != MCP_ENTRYPOINT and not entrypoint.startswith(SDK_ENTRYPOINT_PREFIX)


def inert_hook() -> bool:
    """A hook in a worker's own model call, or in an SDK run, does nothing.
    Every other entrypoint, or none, gets injection: injecting into a run
    no person watches is harmless, while a client left out would lose its
    recall."""
    if os.environ.get(WORKER_ENV) == "1":
        return True
    return os.environ.get(ENTRYPOINT_ENV, "").startswith(SDK_ENTRYPOINT_PREFIX)
