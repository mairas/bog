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

    [aliases]                         # an old scope and the current one, each
                                      # repo:[<owner>/]<name> or dir:~/<path>,
                                      # in any letter case; chains are followed,
                                      # a cycle is refused
    "repo:old-name" = "repo:owner/new-name"
    "dir:~/w/widget" = "repo:owner/widget"

    [recall]
    mode = "worker"                   # worker or sync
    queries = true                    # the queries call
    pick = true                       # the pick call
    requery_every = 3                 # tool batches; unset: no mid-turn re-query
    requery_max = 2                   # mid-turn re-queries per turn
    cap = 5                           # memories per injection
    budget_tokens = 500               # injected tokens per turn
    floor = -1.5                      # relevance floor on the bm25 score; unset: none

    [sweep]                           # session summaries
    since = 2026-03-01T09:00:00Z      # sessions whose last message is earlier are
                                      # left alone; unset: the sweep's first run
    quiet_minutes = 30                # since a session's last message
    every_minutes = 15                # at most one sweep started per this long
    cap = 20                          # sessions summarized per sweep

    [extract]                         # lessons drafted from transcript spans
    skip_tools = ["mcp__notes__*"]    # glob patterns: these tools' calls and results
                                      # are never read; bog's own always are not
    quiet_minutes = 30                # a span is due once the session is this quiet,
    span_chars = 200000               # or its text is this long, at which turn
                                      # boundary it also ends,
    span_minutes = 240                # or its first entry is this old
"""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from bog.mask import scrub
from bog.scopes import (
    DIR_RE,
    DIR_SHAPE,
    NAME_RE,
    REPO_IDENTITY_RE,
    REPO_PREFIX,
    fold,
    normalize,
)
from bog.transcripts import DEFAULT_QUIET_MINUTES

CONFIG_FILE = "config.toml"
RecallMode = Literal["worker", "sync"]
RECALL_MODES: tuple[RecallMode, ...] = ("worker", "sync")
ALIAS_RE = re.compile(rf"repo:{REPO_IDENTITY_RE.pattern}|{DIR_RE.pattern}")
ALIAS_SHAPES = "repo:[<owner>/]<name> or dir:~/<path>"
# Starting values for recall, kept conservative: few memories, no pick call
# and no floor until the harness measures what the store's bm25 scores mean.
# The harness's figures replace them.
DEFAULT_RECALL_MODEL = "haiku"
DEFAULT_RECALL_MODE: RecallMode = "worker"
DEFAULT_QUERIES = True
DEFAULT_PICK = True
DEFAULT_REQUERY_MAX = 2
DEFAULT_CAP = 5
DEFAULT_BUDGET_TOKENS = 500
DEFAULT_FLOOR: float | None = None
DEFAULT_SWEEP_EVERY_MINUTES = 15
# Sessions per sweep, so that a backlog drains over several sweeps.
DEFAULT_SWEEP_CAP = 20
# Starting values for when a span is due; the extraction pilot tunes them.
DEFAULT_SPAN_CHARS = 200_000
DEFAULT_SPAN_MINUTES = 240


@dataclass(frozen=True)
class Models:
    summary: str = "haiku"
    recall: str = DEFAULT_RECALL_MODEL
    extract: str = "sonnet"


@dataclass(frozen=True)
class Umbrella:
    name: str
    paths: tuple[Path, ...] = ()
    owners: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recall:
    mode: RecallMode = DEFAULT_RECALL_MODE
    queries: bool = DEFAULT_QUERIES
    pick: bool = DEFAULT_PICK
    requery_every: int | None = None
    requery_max: int = DEFAULT_REQUERY_MAX
    cap: int = DEFAULT_CAP
    budget_tokens: int = DEFAULT_BUDGET_TOKENS
    floor: float | None = DEFAULT_FLOOR


@dataclass(frozen=True)
class Sweep:
    # Set at cutover to the import's time, so that sessions the import
    # already summarized are left alone.
    since: datetime | None = None
    quiet_minutes: int = DEFAULT_QUIET_MINUTES
    every_minutes: int = DEFAULT_SWEEP_EVERY_MINUTES
    cap: int = DEFAULT_SWEEP_CAP


@dataclass(frozen=True)
class Extract:
    skip_tools: tuple[str, ...] = ()
    quiet_minutes: int = DEFAULT_QUIET_MINUTES
    span_chars: int = DEFAULT_SPAN_CHARS
    span_minutes: int = DEFAULT_SPAN_MINUTES


@dataclass(frozen=True)
class Config:
    models: Models = Models()
    never_store: tuple[re.Pattern[str], ...] = ()
    umbrellas: tuple[Umbrella, ...] = ()
    aliases: Mapping[str, str] = field(default_factory=dict[str, str])
    remote: str = "origin"
    recall: Recall = Recall()
    sweep: Sweep = Sweep()
    extract: Extract = Extract()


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
    _known(data, ("never_store", "models", "umbrellas", "aliases", "remote", "recall", "sweep", "extract"), "")
    never_store = _patterns(data.get("never_store", []))
    return Config(
        models=_models(data.get("models", {})),
        never_store=never_store,
        umbrellas=_umbrellas(data.get("umbrellas", {})),
        aliases=_aliases(data.get("aliases", {})),
        remote=_string(data.get("remote", "origin"), "remote"),
        recall=_recall(data.get("recall", {})),
        sweep=_sweep(data.get("sweep", {})),
        extract=_extract(data.get("extract", {})),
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
            raise ConfigError(f"never_store[{i}] matches empty text")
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
        # The name becomes the scope umbrella:<name>.
        if not NAME_RE.fullmatch(normalize(name)):
            raise ConfigError(f"umbrella name {name!r} must be letters, digits, '.', '_' or '-'")
        key = f"umbrellas.{name}"
        table = _table(rules, key)
        _known(table, ("paths", "owners"), f"{key}.")
        paths = tuple(_path(p, f"{key}.paths") for p in _strings(table.get("paths", []), f"{key}.paths"))
        owners = _strings(table.get("owners", []), f"{key}.owners")
        if not paths and not owners:
            raise ConfigError(f"{key} needs paths or owners")
        umbrellas.append(Umbrella(normalize(name), paths, owners))
    return tuple(umbrellas)


def _aliases(value: object) -> dict[str, str]:
    """Folded old scopes, each mapped to the end of its chain, so that one
    lookup reaches the current scope of a project renamed or moved several
    times."""
    aliases: dict[str, str] = {}
    for old, new in _table(value, "aliases").items():
        shown = scrub(old, ())
        old = _alias_scope(old, f"alias {shown!r}")
        new = _alias_scope(_string(new, f"aliases.{shown}"), f"aliases.{shown}")
        if fold(old) in aliases:
            raise ConfigError(f"alias {fold(old)!r} is given twice")
        aliases[fold(old)] = new
    return {old: _alias_target(aliases, old) for old in aliases}


def _alias_scope(text: str, key: str) -> str:
    """A scope as a memory may hold it: one that masking would change is refused."""
    scope = normalize(text)
    if REPO_IDENTITY_RE.fullmatch(scope):
        raise ConfigError(f"{key} must be a full scope: write it as {scrub(REPO_PREFIX + scope, ())}")
    if not ALIAS_RE.fullmatch(scope) or scrub(scope, ()) != scope:
        raise ConfigError(f"{key} must be {DIR_SHAPE if scope.startswith('dir:') else ALIAS_SHAPES}")
    return scope


def _alias_target(aliases: Mapping[str, str], old: str) -> str:
    chain = [old]
    target = aliases[old]
    while (key := fold(target)) in aliases:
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


def _sweep(value: object) -> Sweep:
    table = _table(value, "sweep")
    _known(table, (f.name for f in fields(Sweep)), "sweep.")
    default = Sweep()
    since = table.get("since")
    if since is not None and (not isinstance(since, datetime) or since.tzinfo is None):
        raise ConfigError("sweep.since must be a date and time with an offset, such as 2026-03-01T09:00:00Z")
    counts = {
        key: _positive_int(table.get(key, getattr(default, key)), f"sweep.{key}")
        for key in ("quiet_minutes", "every_minutes", "cap")
    }
    return Sweep(since=since, **counts)


def _extract(value: object) -> Extract:
    table = _table(value, "extract")
    _known(table, (f.name for f in fields(Extract)), "extract.")
    default = Extract()
    counts = {
        key: _positive_int(table.get(key, getattr(default, key)), f"extract.{key}")
        for key in ("quiet_minutes", "span_chars", "span_minutes")
    }
    return Extract(skip_tools=_strings(table.get("skip_tools", []), "extract.skip_tools"), **counts)
