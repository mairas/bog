"""engram project names and the scopes their memories take in bog.

A name maps through the config's `[engram.projects]`, overridden by `--map`
arguments, or, when it names a repo identity the config aliases, to that
repo. A repo scope goes through the aliases, so imported memories share a
key space with the repo's later saves. Nothing else maps a name: a project
neither names stays unmapped, for the user to map.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from bog.mask import scrub
from bog.store.files import REPO_PREFIX, SCOPE_RE, SCOPE_SHAPES


class MappingError(ValueError):
    """A project mapping that cannot be used."""


def canonical_project(name: str) -> str:
    """engram's normal form of a project name."""
    name = unicodedata.normalize("NFC", name.lower().strip())
    return re.sub("_+", "_", re.sub("-+", "-", name))


def checked_scope(scope: str) -> str:
    # A credential can fit the plain shape; the store would refuse it on write.
    masked = scrub(scope, ())
    if not SCOPE_RE.fullmatch(scope) or masked != scope:
        raise MappingError(f"{masked!r} is not a scope: {SCOPE_SHAPES}")
    return scope


def parse_map(text: str) -> tuple[str, str]:
    """A `--map` argument, `name=scope`."""
    name, sep, scope = text.partition("=")
    if not sep or not name.strip():
        raise MappingError(f"a project mapping is name=scope: {scrub(text, ())!r}")
    return name, checked_scope(scope)


@dataclass(frozen=True)
class ProjectMap:
    scopes: Mapping[str, str]  # canonical name -> scope, aliases not yet applied
    aliases: Mapping[str, str]  # casefolded old repo identity -> current

    @classmethod
    def build(
        cls, configured: Mapping[str, str], overrides: Iterable[tuple[str, str]], aliases: Mapping[str, str]
    ) -> ProjectMap:
        scopes: dict[str, str] = {}
        for name, scope in configured.items():
            canonical = canonical_project(name)
            scope = checked_scope(scope)
            if scopes.setdefault(canonical, scope) != scope:
                raise MappingError(f"engram project {canonical} is mapped to {scopes[canonical]} and to {scope}")
        for name, scope in overrides:
            scopes[canonical_project(name)] = checked_scope(scope)
        return cls(scopes, aliases)

    def scope(self, project: str) -> str | None:
        name = canonical_project(project)
        scope = self.scopes.get(name)
        if scope is None:
            if name.casefold() not in self.aliases:
                return None
            scope = REPO_PREFIX + name
        if not scope.startswith(REPO_PREFIX):
            return scope
        identity = scope.removeprefix(REPO_PREFIX)
        return REPO_PREFIX + self.aliases.get(identity.casefold(), identity)
