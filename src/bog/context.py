"""A session's context: the scopes its working directory implies.

A repo is named by the main worktree's path under home as `dir:~/<path>`, and
also by its remote as `repo:owner/name` when it has one whose URL fits a
scope. Every worktree of a repo shares its remotes and main worktree, so all
of them name the same repo. A directory outside git is named by its own path
under home; one that does not exist is named by nothing. Paths are resolved
through symlinks before they are made relative to the resolved home, so one
folder reached two ways has one scope; a path outside home has none.
Umbrellas come from config rules, languages and tools from build files. Git
is read through its CLI, never over the network; when git cannot run, there
is no repo or dir scope.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import tomllib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from bog.config import Config
from bog.mask import scrub
from bog.scopes import DIR_PREFIX, DIR_RE, EVERYWHERE, REPO_IDENTITY_RE, REPO_PREFIX, fold, normalize
from bog.store.files import Memory
from bog.store.index import SEARCH_LIMIT, Hit
from bog.store.store import Store
from bog.transcripts import effective_cwd

GIT_TIMEOUT_S = 5.0
# Variables that would point git at another repository than the directory's:
# the ones git itself clears when it switches repository, as listed by
# `git rev-parse --local-env-vars` (git 2.56).
GIT_LOCAL_ENV_VARS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)
# A file at a project's top, in one of its immediate subdirectories, or in a
# directory between the top and the session's directory names these scopes.
BUILD_FILES: dict[str, tuple[str, ...]] = {
    "pyproject.toml": ("lang:python",),
    "uv.lock": ("lang:python", "tool:uv"),
    "package.json": ("lang:javascript",),
    "platformio.ini": ("lang:cpp", "tool:platformio"),
    "Cargo.toml": ("lang:rust", "tool:cargo"),
    "go.mod": ("lang:go",),
}
KICAD_PROJECT_SUFFIX = ".kicad_pro"
KICAD_SCOPES = ("tool:kicad",)
# host:path, as git reads it: a colon with no slash before it.
SCP_URL_RE = re.compile(r"(?:[^@/]+@)?[^/:]+:(.+)")
# Multipliers on the bm25 score by a memory's best-matching scope; starting
# values that the harness tunes. Bounded, so a strong text match outranks a
# weak match in the session's own repo.
REPO_BOOST = 2.0
UMBRELLA_BOOST = 1.6
LANG_TOOL_BOOST = 1.3
EVERYWHERE_BOOST = 1.15
NO_MATCH_BOOST = 1.0
# Unboosted hits fetched per wanted hit, so that a boosted memory can rise
# from below the cut.
CANDIDATES_PER_HIT = 5


@dataclass(frozen=True)
class Context:
    scopes: tuple[str, ...]
    git_unavailable: bool = False  # so whether the directory is in a repo is unknown

    def boost(self, scope: Iterable[str]) -> float:
        """The multiplier for a memory's scope: its best match with the session."""
        own = {fold(s) for s in self.scopes}
        best = NO_MATCH_BOOST
        for s in scope:
            if s == EVERYWHERE:
                best = max(best, EVERYWHERE_BOOST)
            elif fold(s) in own:
                if s.startswith((REPO_PREFIX, DIR_PREFIX)):
                    best = max(best, REPO_BOOST)
                else:
                    best = max(best, UMBRELLA_BOOST if s.startswith("umbrella:") else LANG_TOOL_BOOST)
        return best


def search(
    store: Store,
    query: str,
    context: Context,
    at: datetime | None = None,
    limit: int = SEARCH_LIMIT,
    floor: float | None = None,
    exclude: Callable[[Memory], bool] | None = None,
) -> list[Hit]:
    """Store search reordered by scope match. No memory is dropped for its
    scope; each hit keeps its bm25 rank. With a relevance floor, a hit passes
    when its unboosted rank is at or below the floor (bm25 is negative, lower
    is better); the rest are dropped before the cut to `limit`, so that weak
    hits in the session's own repo cannot push strong ones out. Memories
    `exclude` holds are dropped before the cut too."""
    hits = store.search(query, at, limit * CANDIDATES_PER_HIT)
    if floor is not None:
        hits = [h for h in hits if h.rank <= floor]
    if exclude is not None:
        hits = [h for h in hits if not exclude(h.memory)]
    # bm25 is negative, lower is better: a boost above 1 moves a hit up.
    ranked = sorted(hits, key=lambda h: h.rank * context.boost(h.memory.scope))
    return ranked[:limit]


def detect(cwd: str | os.PathLike[str], config: Config) -> Context:
    directory = Path(effective_cwd(os.fspath(cwd)))
    toplevel: str | None = None
    main: Path | None = None
    projects: list[str] = []
    git_unavailable = False
    try:
        toplevel = _git(directory, "rev-parse", "--show-toplevel")
        main, projects = _projects(directory, config)
    except _GitUnavailable:
        git_unavailable = True
    top = Path(toplevel.strip()) if toplevel else None

    scopes = list(projects)
    scopes.extend(f"umbrella:{name}" for name in _umbrellas(config, projects, [directory, *([main] if main else [])]))
    built = _build_scopes(_scan_dirs(directory, top))
    scopes.extend(sorted(s for s in built if s.startswith("lang:")))
    scopes.extend(sorted(s for s in built if s.startswith("tool:")))
    return Context(tuple(scopes), git_unavailable)


class ProjectScopes:
    """The repo and dir scopes of directories a session touched, by detect's
    rules and refusals, each directory resolved once and each repository's
    scopes found once. `known` holds what was resolved, for a later run to
    start from; a directory git could not run for is left out of it."""

    def __init__(self, config: Config, known: dict[str, tuple[str, ...]] | None = None) -> None:
        self.config = config
        self.known: dict[str, tuple[str, ...]] = dict(known or {})
        self._repos: dict[str, tuple[str, ...]] = {}
        self._unknown: set[str] = set()

    def scopes(self, directory: str) -> tuple[str, ...] | None:
        """The directory's scopes; None when git could not run to tell."""
        if directory in self.known:
            return self.known[directory]
        if directory in self._unknown:
            return None
        path = Path(effective_cwd(directory))
        try:
            toplevel = _git(path, "rev-parse", "--show-toplevel")
            # Every directory of a worktree names the same repo.
            found = self._repos.get(toplevel or "")
            if found is None:
                found = tuple(_projects(path, self.config)[1])
                if toplevel:
                    self._repos[toplevel] = found
        except _GitUnavailable:
            self._unknown.add(directory)
            return None
        self.known[directory] = found
        return found

    def union(self, directories: Iterable[str]) -> tuple[str, ...]:
        """The scopes of every directory, in order, each once."""
        found: dict[str, None] = {}
        for d in directories:
            found.update(dict.fromkeys(self.scopes(d) or ()))
        return tuple(found)


def remote_identity(url: str) -> str | None:
    """`owner/name` of a hosted remote's URL; None for a local path, a URL
    that does not parse, or one whose last two path segments do not fit a
    scope."""
    if "://" in url:
        # git accepts, or stores unchecked, hosts that urlsplit refuses.
        try:
            parts = urlsplit(url)
            if parts.scheme == "file" or not parts.hostname:
                return None
        except ValueError:
            return None
        path = parts.path
    else:
        match = SCP_URL_RE.fullmatch(url)
        if match is None:
            return None
        path = match.group(1)
    segments = [s for s in path.split("/") if s]
    if not segments:
        return None
    segments[-1] = segments[-1].removesuffix(".git")
    identity = normalize("/".join(segments[-2:]))
    return identity if REPO_IDENTITY_RE.fullmatch(identity) else None


class _GitUnavailable(Exception):
    """Git did not run, so whether the directory is in a repo is unknown."""


def _git(directory: Path, *args: str) -> str | None:
    """Git's output; None when git ran and failed, as outside a repo."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_LOCAL_ENV_VARS}
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            env=env,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise _GitUnavailable from None
    return result.stdout if result.returncode == 0 else None


def _projects(directory: Path, config: Config) -> tuple[Path | None, list[str]]:
    """The main worktree of the directory's repo, and its repo and dir scopes."""
    listing = _git(directory, "worktree", "list", "--porcelain")
    if listing is None:
        found = [_dir_scope(directory, config.never_store)]
        main = None
    else:
        first = listing.split("\n", 1)[0]
        main = Path(first.removeprefix("worktree ")) if first.startswith("worktree ") else None
        found = [_repo(directory, config), _dir_scope(main or directory, config.never_store)]
    return main, [s for s in found if s is not None]


def _remotes(directory: Path) -> dict[str, str]:
    """Each remote's first URL, as configured: no insteadOf rewriting, which
    leaves owner and name where they are."""
    output = _git(directory, "config", "--null", "--get-regexp", r"^remote\..*\.url$")
    remotes: dict[str, str] = {}
    for record in (output or "").split("\0"):
        key, _, url = record.partition("\n")
        if key:
            remotes.setdefault(key.removeprefix("remote.").removesuffix(".url"), url)
    return remotes


def _repo(directory: Path, config: Config) -> str | None:
    remotes = _remotes(directory)
    if not remotes:
        return None
    name = config.remote if config.remote in remotes else min(remotes)
    identity = remote_identity(remotes[name])
    return None if identity is None else REPO_PREFIX + identity


def _dir_scope(path: Path, never_store: Iterable[re.Pattern[str]]) -> str | None:
    """The directory's home scope; None for one that does not exist, which a scope would outlive."""
    return home_scope(path, never_store) if path.is_dir() else None


def home_scope(path: Path, never_store: Iterable[re.Pattern[str]]) -> str | None:
    """`dir:~/<path>` of the resolved path under the resolved home; None
    outside home, at home itself, or for a path that fits no scope or holds
    never_store text."""
    try:
        home = Path(os.path.realpath(Path.home()))
    except RuntimeError:
        return None
    try:
        relative = Path(os.path.realpath(path)).relative_to(home)
    except ValueError:
        return None
    scope = normalize(DIR_PREFIX + relative.as_posix())
    return scope if DIR_RE.fullmatch(scope) and scrub(scope, never_store) == scope else None


def _forms(path: Path) -> set[Path]:
    return {path, Path(os.path.realpath(path))}


def _umbrellas(config: Config, projects: Iterable[str], dirs: Iterable[Path]) -> Iterator[str]:
    identity = next((p.removeprefix(REPO_PREFIX) for p in projects if p.startswith(REPO_PREFIX)), "")
    owner = fold(identity.split("/")[0]) if "/" in identity else None
    places = {form for d in dirs for form in _forms(d)}
    for umbrella in config.umbrellas:
        roots = {form for p in umbrella.paths for form in _forms(p)}
        by_path = any(p == r or r in p.parents for p in places for r in roots)
        by_owner = owner is not None and owner in (fold(o) for o in umbrella.owners)
        if by_path or by_owner:
            yield umbrella.name


def _scan_dirs(directory: Path, top: Path | None) -> list[Path]:
    if top is None:
        return [directory]
    dirs = [top]
    with contextlib.suppress(OSError), os.scandir(top) as entries:
        dirs.extend(Path(e.path) for e in entries if e.is_dir(follow_symlinks=False) and not e.name.startswith("."))
    try:
        below = Path(os.path.realpath(directory)).relative_to(top)
    except ValueError:
        return dirs
    current = top
    for part in below.parts:
        current = current / part
        dirs.append(current)
    return dirs


def _build_scopes(dirs: Iterable[Path]) -> set[str]:
    scopes: set[str] = set()
    for d in dirs:
        try:
            with os.scandir(d) as found:
                entries = [e for e in found if e.is_file()]
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            if entry.name.endswith(KICAD_PROJECT_SUFFIX):
                scopes.update(KICAD_SCOPES)
            scopes.update(BUILD_FILES.get(entry.name, ()))
            if entry.name == "pyproject.toml" and _uses_uv(path):
                scopes.add("tool:uv")
            elif entry.name == "package.json" and _uses_typescript(path):
                scopes.add("lang:typescript")
    return scopes


# Both parsers recurse, so a deeply nested file exhausts the stack; tomllib also
# raises a plain ValueError for an integer past Python's digit limit.
def _uses_uv(pyproject: Path) -> bool:
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, RecursionError, ValueError):
        return False
    tool = data.get("tool")
    return isinstance(tool, dict) and "uv" in tool


def _uses_typescript(package: Path) -> bool:
    try:
        data: object = json.loads(package.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, RecursionError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    manifest = cast(dict[str, object], data)
    for key in ("dependencies", "devDependencies"):
        deps = manifest.get(key)
        if isinstance(deps, dict) and "typescript" in deps:
            return True
    return False
