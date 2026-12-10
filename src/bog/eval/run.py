"""A harness run: a private directory holding its manifest, pinned inputs
and results. Directories are 0700 and files 0600, since results quote no
transcript or memory text but name sessions and memories."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import cast

from bog.context import Context
from bog.eval import replay as r
from bog.eval.exposure import Prior, load_priors
from bog.eval.instructions import Loaded
from bog.eval.results import (
    PRIVATE_DIR,
    PRIVATE_FILE,
    Json,
    Malformed,
    integer,
    objects,
    optional_string,
    string,
    strings,
)
from bog.eval.store_adapter import Adapter
from bog.eval.touched import Contexts
from bog.store.files import LAYERS
from bog.store.store import Store

DEFAULT_RUNS = Path.home() / ".bog" / "eval" / "runs"
MANIFEST, JUDGE, QUERIES, PROMPTS, INSTRUCTIONS = (
    "manifest.json",
    "judge.jsonl",
    "queries.jsonl",
    "prompts.jsonl",
    "instructions.json",
)
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
HALF_ALL = "all"


class UsageError(ValueError):
    """Arguments or inputs the run cannot use."""


def name(value: str, what: str) -> str:
    if not NAME_RE.fullmatch(value):
        raise UsageError(f"{what} must be letters, digits, '.', '_' or '-', at most 64: {value!r}")
    return value


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=PRIVATE_DIR)
    path.chmod(PRIVATE_DIR)
    return path


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE)
    try:
        os.fchmod(fd, PRIVATE_FILE)
        os.write(fd, text.encode())
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Sampled:
    """One line of the turns file: a turn of a recorded session, with the
    stratum it was drawn from and the probability it was drawn with."""

    session: str
    path: str
    turn: int
    stratum: str
    probability: float

    @property
    def weight(self) -> float:
        return 1 / self.probability


def _sampled(line: str) -> Sampled:
    record = r.obj(json.loads(line))
    session, path, turn = record.get("session"), record.get("path"), record.get("turn")
    stratum, probability = record.get("stratum"), record.get("probability")
    if not isinstance(session, str) or not session or not isinstance(path, str) or not path:
        raise ValueError("session and path must be non-empty strings")
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        raise ValueError("turn must be an integer of at least 0")
    if stratum not in r.STRATA:
        raise ValueError(f"stratum must be one of {', '.join(r.STRATA)}")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 < probability <= 1:
        raise ValueError("probability must be a number above 0 and at most 1")
    return Sampled(session, path, turn, cast(str, stratum), float(probability))


def load_turns(path: Path) -> list[Sampled]:
    """The turns file: JSON Lines of session, path, turn, stratum and
    probability; each turn once."""
    found: list[Sampled] = []
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                sampled = _sampled(line)
            except ValueError as e:
                raise UsageError(f"{path}, line {number}: {e}") from None
            if (sampled.session, sampled.turn) in seen:
                raise UsageError(f"{path}, line {number}: turn {sampled.turn} of {sampled.session} is listed twice")
            seen.add((sampled.session, sampled.turn))
            found.append(sampled)
    if not found:
        raise UsageError(f"{path}: no turns")
    return found


def load_instructions(path: Path) -> dict[str, Loaded]:
    """Instruction files pinned by session: {session: [{path, text}]}."""
    raw = r.obj(json.loads(path.read_text(encoding="utf-8")))
    pinned: dict[str, Loaded] = {}
    for session, files in raw.items():
        if not isinstance(files, list):
            raise UsageError(f"{path}: {session} is not a list")
        loaded: Loaded = []
        for item in cast(list[object], files):
            entry = r.obj(item)
            file, text = entry.get("path"), entry.get("text")
            if not isinstance(file, str) or not isinstance(text, str):
                raise UsageError(f"{path}: {session} holds an entry without path and text")
            loaded.append((Path(file), text))
        pinned[session] = loaded
    return pinned


def dump_instructions(pinned: dict[str, Loaded]) -> str:
    return json.dumps({s: [{"path": str(p), "text": t} for p, t in files] for s, files in pinned.items()}, indent=1)


@dataclass
class Manifest:
    created: str
    store: str
    source_key: str | None
    priors: str | None
    layers: list[str]
    lag_minutes: int
    hide_tool_prefixes: list[str]
    hide_hook_prefixes: list[str]
    seed: int
    scopes: dict[str, list[str]]  # by session, detected when the run was made
    halves: dict[str, str]  # by session
    turns: list[Sampled]
    # By session, the scopes of each directory it worked in, resolved when
    # the run was made; None in a run made before they were kept.
    touched: dict[str, dict[str, list[str]]] | None = None
    skip_tools: list[str] = field(default_factory=list[str])  # extract.skip_tools when the run was made


def _string_map(raw: Json, key: str) -> dict[str, object]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise Malformed(f"{key} is not an object")
    return cast(dict[str, object], value)


def _strings_list(value: object) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in cast(list[object], value)):
        return None
    return cast(list[str], value)


def _touched(raw: Json) -> dict[str, dict[str, list[str]]] | None:
    if raw.get("touched") is None:
        return None
    touched: dict[str, dict[str, list[str]]] = {}
    for session, dirs in _string_map(raw, "touched").items():
        if not isinstance(dirs, dict):
            raise Malformed(f"touched directories of {session} are not an object")
        found: dict[str, list[str]] = {}
        for d, scopes in cast(dict[str, object], dirs).items():
            listed = _strings_list(scopes)
            if listed is None:
                raise Malformed(f"scopes of {d} in {session} are not strings")
            found[d] = listed
        touched[session] = found
    return touched


def _manifest(raw: Json) -> Manifest:
    scopes: dict[str, list[str]] = {}
    for session, found in _string_map(raw, "scopes").items():
        listed = _strings_list(found)
        if listed is None:
            raise Malformed(f"scopes of {session} are not strings")
        scopes[session] = listed
    halves = {k: v for k, v in _string_map(raw, "halves").items() if isinstance(v, str)}
    turns = [_sampled(json.dumps(t)) for t in objects(raw, "turns") or []]
    return Manifest(
        string(raw, "created"),
        string(raw, "store"),
        optional_string(raw, "source_key"),
        optional_string(raw, "priors"),
        strings(raw, "layers") or [],
        integer(raw, "lag_minutes"),
        strings(raw, "hide_tool_prefixes") or [],
        strings(raw, "hide_hook_prefixes") or [],
        integer(raw, "seed"),
        scopes,
        halves,
        turns,
        _touched(raw),
        strings(raw, "skip_tools") or [],
    )


class Run:
    def __init__(self, directory: Path, manifest: Manifest) -> None:
        self.dir, self.manifest = directory, manifest

    @classmethod
    def create(cls, runs: Path, run_id: str, manifest: Manifest, instructions: dict[str, Loaded] | None) -> Run:
        directory = runs / name(run_id, "run id")
        if directory.exists():
            raise UsageError(f"run {run_id} exists")
        private_dir(runs)
        private_dir(directory)
        write_private(directory / MANIFEST, json.dumps(asdict(manifest), indent=1))
        if instructions is not None:
            write_private(directory / INSTRUCTIONS, dump_instructions(instructions))
        return cls(directory, manifest)

    @classmethod
    def open(cls, runs: Path, run_id: str) -> Run:
        directory = runs / name(run_id, "run id")
        try:
            raw: object = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise UsageError(f"no run {run_id}") from None
        try:
            return cls(directory, _manifest(r.obj(raw)))
        except ValueError as e:
            raise UsageError(f"run {run_id}: its manifest is unreadable: {e}") from None

    def path(self, file: str) -> Path:
        return self.dir / file

    def inject_path(self, variant: str) -> Path:
        return self.dir / f"inject-{name(variant, 'variant')}.jsonl"

    def variants(self) -> list[str]:
        return sorted(p.name.removeprefix("inject-").removesuffix(".jsonl") for p in self.dir.glob("inject-*.jsonl"))

    def hidden(self) -> r.Hidden:
        m = self.manifest
        return r.Hidden(tuple(m.hide_tool_prefixes), tuple(m.hide_hook_prefixes))

    def adapter(self, store: Store) -> Adapter:
        return Adapter(store, tuple(self.manifest.layers), timedelta(minutes=self.manifest.lag_minutes))

    def contexts(self, session: r.Session) -> Contexts:
        """The session's recall context at each position, from the scopes
        the run was made with."""
        m = self.manifest
        own = Context(tuple(m.scopes.get(session.session_id, [])))
        touched = None if m.touched is None else m.touched.get(session.session_id, {})
        return Contexts(own, session.entries, touched, tuple(m.skip_tools))

    def instructions(self) -> dict[str, Loaded] | None:
        path = self.path(INSTRUCTIONS)
        return load_instructions(path) if path.exists() else None

    def priors(self) -> dict[str, list[Prior]]:
        return load_priors(Path(self.manifest.priors)) if self.manifest.priors else {}

    def turns(self, half: str) -> list[Sampled]:
        return [t for t in self.manifest.turns if half == HALF_ALL or self.manifest.halves[t.session] == half]

    def sessions(self, half: str) -> Iterator[tuple[r.Session, list[tuple[Sampled, r.Turn]]]]:
        """The half's sessions in manifest order, each loaded once, with its
        sampled turns in turn order."""
        grouped: dict[str, list[Sampled]] = {}
        for t in self.turns(half):
            grouped.setdefault(t.session, []).append(t)
        for session_id, sampled in grouped.items():
            session = r.load_session(sampled[0].path)
            if session.session_id != session_id:
                raise UsageError(f"{sampled[0].path} holds session {session.session_id}, not {session_id}")
            turns: list[tuple[Sampled, r.Turn]] = []
            for t in sorted(sampled, key=lambda s: s.turn):
                if t.turn >= len(session.turns):
                    raise UsageError(f"session {session_id} has no turn {t.turn}")
                turns.append((t, session.turns[t.turn]))
            yield session, turns


def check_layers(layers: list[str]) -> list[str]:
    unknown = sorted(set(layers) - set(LAYERS))
    if unknown:
        raise UsageError(f"unknown layers: {', '.join(unknown)}")
    return layers
