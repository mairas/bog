"""The user's settings, in ~/.bog/config.toml.

A missing file, table or key takes its default. An unknown key, or a value
of the wrong shape, is refused with the file and the key named.

    never_store = ['(?i)acme corp']   # regexes, single-quoted; matching text is withheld
    remote = "origin"                 # the remote that names a repo with several

    [models]                          # the model each background job runs on
    summary = "haiku"
    recall = "haiku"
    extract = "sonnet"

    [umbrellas.acme]                  # scope umbrella:acme
    paths = ["~/work/acme"]           # repos under these directories
    owners = ["acme-corp"]            # repos whose remote these owners hold

    [aliases]                         # an old repo identity and the current one,
    "old-name" = "owner/new-name"     # each [<owner>/]<name>, in any letter case;
                                      # chains are followed, a cycle is refused

    [engram.projects]                 # each engram project's scope in an import
    "widget" = "repo:owner/widget"    # a repo scope, through the aliases above,
    "portal" = "umbrella:acme"        # or any other scope

    [recall]
    mode = "worker"                   # worker or sync
    queries = true                    # the queries call
    pick = false                      # the pick call
    requery_every = 3                 # tool batches; unset: no mid-turn re-query
    requery_max = 2                   # mid-turn re-queries per turn
    cap = 5                           # memories per injection
    budget_tokens = 500               # injected tokens per turn
    floor = -1.5                      # relevance floor on the bm25 score; unset: none
"""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, cast

from bog.store.files import SCOPE_RE, SCOPE_SHAPES

CONFIG_FILE = "config.toml"
RecallMode = Literal["worker", "sync"]
RECALL_MODES: tuple[RecallMode, ...] = ("worker", "sync")
# An umbrella's name becomes the scope umbrella:<name>.
UMBRELLA_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# An alias's identities become scopes repo:[<owner>/]<name>.
REPO_IDENTITY_RE = re.compile(rf"(?:{UMBRELLA_NAME_RE.pattern}/)?{UMBRELLA_NAME_RE.pattern}")


@dataclass(frozen=True)
class Models:
    summary: str = "haiku"
    recall: str = "haiku"
    extract: str = "sonnet"


@dataclass(frozen=True)
class Umbrella:
    name: str
    paths: tuple[Path, ...] = ()
    owners: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recall:
    """Starting values; the harness's figures replace them."""

    mode: RecallMode = "worker"
    queries: bool = True
    pick: bool = False
    requery_every: int | None = None
    requery_max: int = 2
    cap: int = 5
    budget_tokens: int = 500
    floor: float | None = None


@dataclass(frozen=True)
class Config:
    models: Models = Models()
    never_store: tuple[re.Pattern[str], ...] = ()
    umbrellas: tuple[Umbrella, ...] = ()
    aliases: Mapping[str, str] = field(default_factory=dict[str, str])
    remote: str = "origin"
    recall: Recall = Recall()
    # engram project names, as written, and the scope each one's memories take.
    engram_projects: Mapping[str, str] = field(default_factory=dict[str, str])


class ConfigError(ValueError):
    """A config file that cannot be used."""


def default_path() -> Path:
    return Path.home() / ".bog" / CONFIG_FILE


def load(path: Path) -> Config:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        # A dangling symlink is a config the user meant to have, such as one
        # from a dotfiles checkout not yet on this machine: running on the
        # defaults would drop every never-store pattern without a word.
        if path.is_symlink():
            raise ConfigError(f"{path}: cannot read: the symlink's target is missing") from None
        return Config()
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path}: cannot read: {e}") from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None
    try:
        return _config(data)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def _config(data: dict[str, object]) -> Config:
    _known(data, ("never_store", "models", "umbrellas", "aliases", "remote", "recall", "engram"), "")
    return Config(
        models=_models(data.get("models", {})),
        never_store=_patterns(data.get("never_store", [])),
        umbrellas=_umbrellas(data.get("umbrellas", {})),
        aliases=_aliases(data.get("aliases", {})),
        remote=_string(data.get("remote", "origin"), "remote"),
        recall=_recall(data.get("recall", {})),
        engram_projects=_engram_projects(data.get("engram", {})),
    )


def _known(table: dict[str, object], allowed: Iterable[str], prefix: str) -> None:
    allowed = tuple(allowed)
    for key in table:
        if key not in allowed:
            raise ConfigError(f"unknown key {prefix}{key}")


def _table(value: object, key: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ConfigError(f"{key} must be a table")
    return cast(dict[str, object], value)


def _string(value: object, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key} must be a non-empty string")
    return value


def _strings(value: object, key: str) -> tuple[str, ...]:
    message = f"{key} must be a list of non-empty strings"
    if not isinstance(value, list):
        raise ConfigError(message)
    items: list[str] = []
    for item in cast(list[object], value):
        if not isinstance(item, str) or not item:
            raise ConfigError(message)
        items.append(item)
    return tuple(items)


def _positive_int(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{key} must be a positive integer")
    return value


def _models(value: object) -> Models:
    table = _table(value, "models")
    _known(table, (f.name for f in fields(Models)), "models.")
    return Models(**{k: _string(v, f"models.{k}") for k, v in table.items()})


def _patterns(value: object) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = []
    for i, source in enumerate(_strings(value, "never_store")):
        # A double-quoted TOML string turns \b into a backspace, so a word
        # boundary would arrive as a character no ordinary text holds.
        if "\x08" in source:
            raise ConfigError(
                f"never_store[{i}] contains a backspace, which is what \\b becomes in a double-quoted"
                " TOML string: write the pattern as a single-quoted TOML literal string"
            )
        try:
            pattern = re.compile(source)
        except re.error as e:
            raise ConfigError(f"never_store[{i}] is not a valid pattern: {e}") from None
        # A pattern that matches empty text would put [withheld] between every character.
        if pattern.search("") is not None:
            raise ConfigError(f"never_store[{i}] matches empty text: {source}")
        patterns.append(pattern)
    return tuple(patterns)


def _path(text: str, key: str) -> Path:
    try:
        path = Path(text).expanduser()
    except RuntimeError as e:
        raise ConfigError(f"{key} cannot expand {text}: {e}") from None
    if not path.is_absolute():
        raise ConfigError(f"{key} must be absolute: {text}")
    return path


def _umbrellas(value: object) -> tuple[Umbrella, ...]:
    umbrellas: list[Umbrella] = []
    for name, rules in _table(value, "umbrellas").items():
        if not UMBRELLA_NAME_RE.fullmatch(name):
            raise ConfigError(f"umbrella name {name!r} must be letters, digits, '.', '_' or '-'")
        key = f"umbrellas.{name}"
        table = _table(rules, key)
        _known(table, ("paths", "owners"), f"{key}.")
        paths = tuple(_path(p, f"{key}.paths") for p in _strings(table.get("paths", []), f"{key}.paths"))
        owners = _strings(table.get("owners", []), f"{key}.owners")
        if not paths and not owners:
            raise ConfigError(f"{key} needs paths or owners")
        umbrellas.append(Umbrella(name, paths, owners))
    return tuple(umbrellas)


def _aliases(value: object) -> dict[str, str]:
    """Casefolded old identities, each mapped to the end of its chain, so that
    one lookup reaches the current identity of a repo renamed several times."""
    aliases: dict[str, str] = {}
    for old, new in _table(value, "aliases").items():
        if not REPO_IDENTITY_RE.fullmatch(old):
            raise ConfigError(f"alias {old!r} must be [<owner>/]<name>")
        new = _string(new, f"aliases.{old}")
        if not REPO_IDENTITY_RE.fullmatch(new):
            raise ConfigError(f"aliases.{old} must be [<owner>/]<name>")
        if old.casefold() in aliases:
            raise ConfigError(f"alias {old.casefold()!r} is given twice")
        aliases[old.casefold()] = new
    return {old: _alias_target(aliases, old) for old in aliases}


def _alias_target(aliases: Mapping[str, str], old: str) -> str:
    chain = [old]
    target = aliases[old]
    while (key := target.casefold()) in aliases:
        if key in chain:
            cycle = [*chain[chain.index(key) :], key]
            raise ConfigError(f"aliases form a cycle: {' -> '.join(cycle)}")
        chain.append(key)
        target = aliases[key]
    return target


def _recall(value: object) -> Recall:
    table = _table(value, "recall")
    _known(table, (f.name for f in fields(Recall)), "recall.")
    default = Recall()
    mode = table.get("mode", default.mode)
    if mode not in RECALL_MODES:
        raise ConfigError(f"recall.mode must be one of {', '.join(RECALL_MODES)}")
    flags: dict[str, bool] = {}
    for key in ("queries", "pick"):
        flag = table.get(key, getattr(default, key))
        if not isinstance(flag, bool):
            raise ConfigError(f"recall.{key} must be true or false")
        flags[key] = flag
    floor = table.get("floor")
    if floor is not None and (
        not isinstance(floor, (int, float)) or isinstance(floor, bool) or not math.isfinite(floor)
    ):
        raise ConfigError("recall.floor must be a number")
    every = table.get("requery_every")
    return Recall(
        mode=mode,
        queries=flags["queries"],
        pick=flags["pick"],
        requery_every=None if every is None else _positive_int(every, "recall.requery_every"),
        requery_max=_positive_int(table.get("requery_max", default.requery_max), "recall.requery_max"),
        cap=_positive_int(table.get("cap", default.cap), "recall.cap"),
        budget_tokens=_positive_int(table.get("budget_tokens", default.budget_tokens), "recall.budget_tokens"),
        floor=None if floor is None else float(floor),
    )


def _engram_projects(value: object) -> dict[str, str]:
    table = _table(value, "engram")
    _known(table, ("projects",), "engram.")
    projects: dict[str, str] = {}
    for name, scope in _table(table.get("projects", {}), "engram.projects").items():
        key = f"engram.projects.{name}"
        scope = _string(scope, key)
        if not SCOPE_RE.fullmatch(scope):
            raise ConfigError(f"{key} must be a scope: {SCOPE_SHAPES}")
        projects[name] = scope
    return projects
