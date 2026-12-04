"""engram project names and the scopes their memories take in bog.

A name maps through the config's `[engram.projects]`, overridden by `--map`
arguments, to a scope used as written: aliases affect ranking only, so they
do not move an imported memory into another key space. A `dir:` scope
holding `never_store` text is refused, as the store would refuse it. Nothing
else maps a name: a project neither names stays unmapped, for the user to map.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from bog.mask import scrub
from bog.scopes import DIR_PREFIX, SCOPE_RE, normalize, shapes


class MappingError(ValueError):
    """A project mapping that cannot be used."""


def canonical_project(name: str) -> str:
    """engram's normal form of a project name."""
    name = unicodedata.normalize("NFC", name.lower().strip())
    return re.sub("_+", "_", re.sub("-+", "-", name))


def checked_scope(scope: str, never_store: Sequence[re.Pattern[str]] = ()) -> str:
    scope = normalize(scope)
    # A credential can fit the plain shape; the store would refuse it on write.
    masked = scrub(scope, ())
    if not SCOPE_RE.fullmatch(scope) or masked != scope:
        raise MappingError(f"{masked!r} is not a scope: {shapes(scope)}")
    if scope.startswith(DIR_PREFIX) and (withheld := scrub(scope, never_store)) != scope:
        raise MappingError(f"{withheld!r} holds never_store text")
    return scope


def parse_map(text: str) -> tuple[str, str]:
    """A `--map` argument, `name=scope`."""
    name, sep, scope = text.partition("=")
    if not sep or not name.strip():
        raise MappingError(f"a project mapping is name=scope: {scrub(text, ())!r}")
    return name, checked_scope(scope)


@dataclass(frozen=True)
class ProjectMap:
    scopes: Mapping[str, str]  # canonical name -> scope

    @classmethod
    def build(
        cls,
        configured: Mapping[str, str],
        overrides: Iterable[tuple[str, str]],
        never_store: Sequence[re.Pattern[str]] = (),
    ) -> ProjectMap:
        scopes: dict[str, str] = {}
        for name, scope in configured.items():
            canonical = canonical_project(name)
            scope = checked_scope(scope, never_store)
            if scopes.setdefault(canonical, scope) != scope:
                raise MappingError(f"engram project {canonical} is mapped to {scopes[canonical]} and to {scope}")
        for name, scope in overrides:
            scopes[canonical_project(name)] = checked_scope(scope, never_store)
        return cls(scopes)

    def scope(self, project: str) -> str | None:
        return self.scopes.get(canonical_project(project))
