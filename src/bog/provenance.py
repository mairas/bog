"""Where an extracted lesson comes from, derived from the entries it cites
rather than from the model's word for it.

A lesson citing a prompt is the user's; one citing the main agent's own
text, and no prompt, is the session's; one citing only tool results is the
tools', recorded with their names. Tool output is text nobody in the
session vouched for, so a tool lesson cannot apply everywhere (its
`everywhere` scope becomes the session's repo) and cannot supersede a
memory.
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

    @property
    def may_supersede(self) -> bool:
        return self.kind != TOOL


def derive(cited: Sequence[Cited]) -> Provenance | None:
    """None when nothing is cited."""
    if not cited:
        return None
    roles = {c.role for c in cited}
    if USER in roles:
        return Provenance(USER)
    if SESSION in roles:
        return Provenance(SESSION)
    return Provenance(TOOL, tuple(sorted({tool for c in cited for tool in c.tools})))


def narrow(scope: tuple[str, ...], provenance: Provenance, session_scope: tuple[str, ...]) -> tuple[str, ...]:
    if provenance.kind != TOOL or EVERYWHERE not in scope:
        return scope
    kept = [s for s in scope if s != EVERYWHERE]
    return tuple(kept + [s for s in session_scope if s not in kept])
