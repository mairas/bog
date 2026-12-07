"""Where an extracted lesson comes from, derived from the entries it cites
rather than from the model's word for it.

The least trusted entry a lesson cites decides: one citing any tool result
is the tools', recorded with their names; else one citing the main agent's
own text is the session's; else, citing only prompts, it is the user's.
Tool output is the one place text written outside the session enters it (a
fetched page, an issue body), and a prompt cited beside it does not vouch for
it, so a tool lesson cannot apply everywhere: its `everywhere` scope becomes
the session's repo. It may supersede an older extracted memory like any
lesson, since tool output is often the best evidence a correction has.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bog.scopes import EVERYWHERE

USER, SESSION, TOOL = "user", "session", "tool"


@dataclass(frozen=True)
class Cited:
    """A span entry as a source: USER, SESSION or TOOL, with the tools whose results it holds."""

    role: str
    tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class Provenance:
    kind: str
    tools: tuple[str, ...] = ()


def derive(cited: Sequence[Cited]) -> Provenance | None:
    """None when nothing is cited."""
    if not cited:
        return None
    roles = {c.role for c in cited}
    if TOOL in roles:
        return Provenance(TOOL, tuple(sorted({tool for c in cited for tool in c.tools})))
    if SESSION in roles:
        return Provenance(SESSION)
    return Provenance(USER)


def narrow(scope: tuple[str, ...], provenance: Provenance, session_scope: tuple[str, ...]) -> tuple[str, ...]:
    if provenance.kind != TOOL or EVERYWHERE not in scope:
        return scope
    kept = [s for s in scope if s != EVERYWHERE]
    return tuple(kept + [s for s in session_scope if s not in kept])
